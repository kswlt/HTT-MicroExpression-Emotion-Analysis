"""Replay one archived pose evidence stream without merging motions or inferring identity."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import zipfile

POSE_KINDS = frozenset((
    "bilateral_wrist_opening_projection", "left_arm_raise_return_candidate",
    "right_arm_raise_return_candidate", "wrist_rise_projection", "wrist_lower_projection",
    "lateral_wrist_sweep_projection", "torso_lateral_lean_candidate",
))


def bounds(row):
    a,b=row.get("start_s"),row.get("end_s")
    if type(a) not in (int,float) or type(b) not in (int,float) or not (
            math.isfinite(a) and math.isfinite(b) and 0<=a<b):
        raise ValueError("invalid event or summary time")
    return a,b


def hand_corroboration(event, hands_by_frame, distance_limit=.2, margin_limit=.15):
    """Independent endpoint-only proximity; no continuous hand or ownership claim."""
    geom=event.get("evidence_geometry",{})
    frames=event.get("source_frames",[])
    if not {"start","peak"}<=set(geom) or len(frames)<2:
        return None
    report={}
    for key,n in zip(("start","peak"),frames):
        g=geom[key]
        if not {"left_shoulder","right_shoulder","left_wrist","right_wrist"}<=set(g):
            return None
        width=math.dist(g["left_shoulder"],g["right_shoulder"])
        hs=hands_by_frame.get(n,[])
        result={"frame_index":n,"hand_detections":len(hs)}
        if len(hs)<2 or width<=0:
            result["status"]="missing_second_detection" if len(hs)==1 else "insufficient"
        else:
            dist=[[math.dist(g[s],h)/width for h in hs] for s in ("left_wrist","right_wrist")]
            ranked=sorted((dist[0][i]+dist[1][j],dist[0][i],dist[1][j])
                          for i,j in itertools.permutations(range(len(hs)),2))
            _,left,right=ranked[0]
            margin=ranked[1][0]-ranked[0][0]
            result.update(status="corroborated" if max(left,right)<=distance_limit and margin>=margin_limit
                          else "ambiguous_or_too_far",
                          distances_shoulder_widths=[round(left,3),round(right,3)],margin=round(margin,3))
        report[key]=result
    checks=sum(v["status"]=="corroborated" for v in report.values())
    return {"status":("both_endpoints","partial_endpoint_support","not_corroborated")[2-checks],
            "scope":"independent hand detections, endpoints only, no ownership or negative-motion inference",
            "endpoints":report}


def replay(events,summaries,start,end,*,kinds=POSE_KINDS,hands=()):
    if not (0<=start<end and math.isfinite(end)):
        raise ValueError("invalid requested interval")
    index={}
    for e in events:
        if e.get("kind") not in kinds: continue
        bounds(e)
        eid=e.get("event_id")
        if not isinstance(eid,str) or not eid or eid in index:
            raise ValueError("missing or duplicate canonical event ID")
        index[eid]=e
    hand_rows=defaultdict(list)
    for row in hands:
        lm=row.get("landmarks")
        n=row.get("frame_index")
        if type(n) is int and lm and len(lm[0])>=2:
            xy=lm[0][:2]
            if all(type(v) in (int,float) and math.isfinite(v) for v in xy):
                hand_rows[n].append(xy)
    results={}
    seen_rows=set()
    for row in summaries:
        row_id=row.get("row_id")
        if not isinstance(row_id,str) or not row_id or row_id in seen_rows:
            raise ValueError("missing or duplicate summary row ID")
        seen_rows.add(row_id)
        a,b=bounds(row)
        if a>=end or b<=start: continue
        local=set()
        for ref in row.get("direct_observations",[]):
            kind=ref.get("label")
            if kind not in kinds: continue
            eid=ref.get("observation_id")
            if not isinstance(eid,str) or eid not in index:
                raise ValueError("unknown canonical pose event ID")
            if eid in local: raise ValueError("duplicate event reference in one summary row")
            local.add(eid)
            e=index[eid]
            ea,eb=bounds(e)
            if (kind!=e.get("kind") or row.get("actor_id")!=e.get("actor_id") or
                row.get("shot_id")!=e.get("shot_id") or row.get("identity_scope")!=e.get("identity_scope")):
                raise ValueError("pose event reference has conflicting actor, shot, kind or namespace")
            if "start_s" in ref and bounds(ref)!=(ea,eb):
                raise ValueError("summary reference does not carry canonical source interval")
            lo,hi=max(start,a,ea),min(end,b,eb)
            if lo>=hi: continue
            if eid not in results:
                item={"event_id":eid,"kind":kind,"actor_id":e.get("actor_id"),
                      "shot_id":e.get("shot_id"),"identity_scope":e.get("identity_scope"),
                      "source_interval_s":[ea,eb],"source_frames":e.get("source_frames",[]),
                      "right_censored":e.get("right_censored"),"children":[]}
                if hands and kind=="bilateral_wrist_opening_projection":
                    item["independent_hand_corroboration"]=hand_corroboration(e,hand_rows)
                results[eid]=item
            results[eid]["children"].append({"summary_row_id":row_id,
                "summary_interval_s":[a,b],"display_interval_s":[lo,hi]})
    out=sorted(results.values(),key=lambda x:(x["source_interval_s"][0],x["event_id"]))
    for row in out:
        row["children"].sort(key=lambda x:(x["display_interval_s"],x["summary_row_id"]))
    return {"window_s":[start,end],"reference_count":sum(len(e["children"]) for e in out),
            "unique_event_count":len(out),"counts_by_kind":dict(Counter(e["kind"] for e in out)),
            "events":out}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--start",type=float,default=57.)
    p.add_argument("--end",type=float,default=63.3)
    p.add_argument("--bilateral-only",action="store_true")
    args=p.parse_args(argv)
    with zipfile.ZipFile(args.archive) as z:
        observed=z.read("reasoning/observations-combined.jsonl")
        summary=z.read("reasoning/reasoning-release.jsonl")
        hands=z.read("motion/hand_observations.jsonl")
        reason=json.loads(z.read("reasoning/reasoning-release.manifest.json"))
        hand_meta=json.loads(z.read("qc/scoped-hands.json"))
        sha=lambda b:hashlib.sha256(b).hexdigest()
        if (reason["observation_sha256"]!=sha(summary) or
            reason["artifact_sha256"]["observations.jsonl"]!=sha(observed) or
            hand_meta["observation_sha256"]!=sha(hands) or
            reason["source_sha256"]!=hand_meta["source_sha256"]):
            raise ValueError("archived summary/event/hand provenance does not match")
        parse=lambda v:[json.loads(l) for l in v.splitlines() if l.strip()]
        r=replay(parse(observed),parse(summary),args.start,args.end,
                 kinds={"bilateral_wrist_opening_projection"} if args.bilateral_only else POSE_KINDS,
                 hands=parse(hands))
        r["source_sha256"]=reason["source_sha256"]
        print(json.dumps(r,ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
