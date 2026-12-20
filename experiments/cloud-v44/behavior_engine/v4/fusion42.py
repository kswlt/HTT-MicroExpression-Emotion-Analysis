"""Build a source-bound V4.2 evidence bundle without relabeling model probabilities."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path
import shutil

from .temporal import temporal_links


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_rows(path, records):
    with path.open("x", encoding="utf8") as f:
        for row in records:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def evidence(events, aus, speech, turns):
    by_id=defaultdict(list)
    for a in aus:
        values=a["intensity_0_to_5"]
        if not all(isinstance(v,(float,int)) and math.isfinite(v) and 0<=v<=5 for v in values.values()):
            raise ValueError("AU output outside intensity scale, no silent clipping in fusion")
        by_id[a["actor_id"],a["shot_id"]].append(a)
    out=[]
    for original in events:
        e=dict(original)
        a,b,peak=(float(e[k]) for k in ("start_s","end_s","peak_s"))
        if not all(map(math.isfinite,(a,b,peak))) or not 0<=a<=peak<=b:
            raise ValueError("invalid source event time")
        e["global_speech_overlap"]=any(x["start_sec"]<b and x["end_sec"]>a for x in speech)
        e["nearby_transcript_ids"]=[i for i,x in enumerate(turns) if x["start_sec"]<b+3 and x["end_sec"]>a-3]
        matches=[x for x in by_id[e["actor_id"],e["shot_id"]] if a<=x["pts_sec"]<=b]
        if matches:
            near=min(matches,key=lambda x:abs(x["pts_sec"]-peak))
            e["au_support"]={"status":"sampled_model_output","source_frames":[x["source_frame"] for x in matches],
                             "peak_sample_frame":near["source_frame"],"peak_sample_pts":near["pts_sec"],
                             "peak_sample_intensity_0_to_5":near["intensity_0_to_5"]}
        else:
            e["au_support"]={"status":"not_observed","source_frames":[]}
        conditions=[]
        if e["kind"] in {"brief_eye_closure","sustained_eye_closure"}:
            conditions.append("Eye closure is not evidence of disgust or inner affect.")
        if e["global_speech_overlap"] and e["kind"] in {"lip_press_candidate","mouth_corner_raise"}:
            conditions.append("Speech audio overlaps; speaker and oral motion source are unassigned.")
        if e.get("identity_scope"):
            conditions.append("Body-only anonymous track; identity has not been reconciled with facial track.")
        e["review_conditions"]=conditions
        e["dynamic_expression"]={"status":"experimental_not_validated_for_display"}
        out.append(e)
    return out


def build(video, analysis, output, *, features=None, pose_path=None):
    from .semantic import semantic_events
    from .pose_actions import bilateral_opening, pose_motion
    video,analysis,output=map(lambda p:Path(p).resolve(),(video,analysis,output))
    source_hash=sha(video)
    base=json.loads((analysis/"manifest.json").read_text())
    source=next(iter(sorted(analysis.glob("*.source.json"))),None)
    if source is None or json.loads(source.read_text())["derived_sha256"]!=source_hash:
        raise ValueError("exact ROI source binding required")
    rows=[]
    if features:
        features=Path(features).resolve()
        m=json.loads(features.with_name("manifest.json").read_text())
        if m["data_version"]["source_sha256"]!=source_hash:
            raise ValueError("feature input not from same ROI")
        rows=read_rows(features)
    poses=[]
    pose_meta=None
    if pose_path:
        pose_path=Path(pose_path).resolve()
        pose_meta=json.loads(pose_path.with_suffix(".manifest.json").read_text())
        if pose_meta["source_sha256"]!=source_hash or pose_meta["observation_sha256"]!=sha(pose_path):
            raise ValueError("pose input hash mismatch")
        poses=read_rows(pose_path)
    speech=read_rows(analysis/"global_speech.jsonl")
    # Keep unresolved speaker assignment unresolved, including in adjacent context.
    turns=[{**t,"speaker_id":t.get("speaker_id") or "unknown"} for t in read_rows(analysis/"audio_turns.jsonl")]
    aus=read_rows(analysis/"face_au.jsonl")
    original=read_rows(analysis/"observations.jsonl")
    # Old measured face observations stay available. Replace old pose proxies only if full-picture pose exists.
    if poses:
        original=[e for e in original if (e.get("kind") not in {"torso_lateral_lean_candidate",
                   "projected_wrist_spread_candidate","forearm_lift_projection","lateral_arm_sweep_projection"})
                   and not e.get("identity_scope")]
    more_face,face_stats=semantic_events(rows,[])
    more_body,body_stats=semantic_events([],poses)
    new_body=pose_motion(poses)+bilateral_opening(poses)+more_body if poses else []
    for e in new_body:
        e["identity_scope"]="whole_picture_pose_within_shot_only"
    from .stillness import scan
    still=scan(video)
    all_events=evidence(original+more_face+new_body,aus,speech,turns)
    events,quarantined=[],[]
    for e in all_events:
        if e["kind"]=="head_yaw_excursion":
            # Absolute yaw is measured orientation, not a change in direction.
            e["kind"]="sustained_head_orientation"
        sensitive = e["kind"] in {"sustained_head_orientation","head_turn_return_candidate","head_pitch_return_candidate"}
        span=max(.01,e["end_s"]-e["start_s"])
        overlap=sum(max(0.,min(e["end_s"],s["end_s"])-max(e["start_s"],s["start_s"])) for s in still)
        covered = overlap/span >= .65 or any(s["start_s"]<=e["peak_s"]<=s["end_s"] for s in still)
        if sensitive and covered:
            quarantined.append({**e,"status":"review_only","reason":"near_static_picture_at_peak"})
        else:
            events.append(e)
    events.sort(key=lambda e:(e["start_s"],e["actor_id"],e["kind"]))
    for i,e in enumerate(events,1):
        e["event_id"]=f"lab42_{i:06d}"
    f_links,f_capped=temporal_links([e for e in events if not e.get("identity_scope")])
    b_links,b_capped=temporal_links([e for e in events if e.get("identity_scope")])
    for l in b_links:l["identity_scope"]="whole_picture_pose_within_shot_only"
    manifest={**base,"schema":"4.2-behavior-lab","source_sha256":source_hash,
              "events":len(events),"links":len(f_links)+len(b_links),"links_capped":f_capped or b_capped,
              "v42_fusion":{"event_counts":dict(Counter(e["kind"] for e in events)),
                  "face_temporal":face_stats,"body_temporal":body_stats,
                  "au_channel":"real sampled intensities, no uncalibrated multiplication or interpolation",
                  "dynamic_expression":"trial only, no accuracy validation",
                  "identity":"face and whole-picture body namespaces are separate",
                  "asr_assignment":"unverified global audio; no invented speakers","near_static_intervals":len(still),"quarantined_head_events":len(quarantined),"cloud_api_used":False}}
    if pose_meta is not None:
        manifest["whole_picture_pose"]=pose_meta
    output.mkdir(parents=True,exist_ok=False)
    for name,data in (("observations.jsonl",events),("face_au.jsonl",aus),("global_speech.jsonl",speech),
                      ("audio_turns.jsonl",turns),("interaction_timing.jsonl",f_links+b_links),
                      ("review_only.jsonl",quarantined),("near_static.jsonl",still)):
        write_rows(output/name,data)
    shutil.copyfile(source,output/("source.source.json"))
    for name in ("hand_tracks.jsonl","paired_projection.jsonl"):
        if (analysis/name).exists() and not poses:
            shutil.copyfile(analysis/name,output/name)
    if poses:
        from .body import paired_projection
        write_rows(output/"paired_projection.jsonl",paired_projection(poses))
    # Only a completed output includes the manifest; existing analyses are never overwritten.
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False))
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser()
    for key in ("video","analysis","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--features",type=Path)
    p.add_argument("--pose",type=Path)
    a=p.parse_args(argv)
    print(json.dumps(build(a.video,a.analysis,a.output,features=a.features,pose_path=a.pose),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
