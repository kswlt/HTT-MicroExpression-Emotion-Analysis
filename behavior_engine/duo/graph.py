"""Stage 2. Every edge is an interval relation. One clock, no speaker attribution by face."""
from itertools import groupby
from pathlib import Path
import sys
import numpy as np
from ..v3.store import read,write,lines,sha,ROOT
from .acquire import PEOPLE,WINDOWS,ROLES
from .join import join
sys.path.insert(0,str(ROOT/"scripts/astra"))
from temporal import lifts,spots

def stats(values):
    x=[v for v in values if v is not None]
    return dict(n=len(x),p10_p50_p90=np.percentile(x,[10,50,90]).round(4).tolist() if x else None)

def runs(series,states,n):
    for state,g in groupby(range(len(series)),key=states.__getitem__):
        ids=list(g)
        if state and len(ids)>=n:yield state,[series[j] for j in ids]

def direction(row,baseline):
    if not row["head"]:return None
    yaw=row["head"]["yaw"]
    iris=row["iris"]
    if abs(yaw)>=20:return "R" if yaw>0 else "L"
    if iris is None or baseline is None:return None
    eye=iris-baseline
    if abs(eye)>.075 and eye*yaw>=0:return "R" if eye>0 else "L"
    return "front"

def relate(a,b):
    if a["window"]!=b["window"] or a["person"]==b["person"]:return None
    overlap=min(a["end"],b["end"])-max(a["start"],b["start"])
    delta=round(b["start"]-a["start"],3)
    if delta<0 or (overlap<0 and b["start"]-a["end"]>1.5):return None
    return dict(first=a["id"],second=b["id"],relation="overlap" if overlap>=0 else "follows",
                onset_delta_s=delta,overlap_s=round(max(0,overlap),3),response_confirmed=False,causal=False)

def graph(video,out):
    out=Path(out)
    s=join(video,out)
    def run(d,version):
        events=[]
        windows={}
        transcripts=list(lines(out/"global_audio/audio/transcript.jsonl"))
        vad=list(lines(out/"global_audio/audio/speech_intervals.jsonl"))
        for w,(lo,hi) in enumerate(WINDOWS):
            def lane(path):
                return [r for r in lines(path) if lo<=r["frame"]<hi]
            def emit(pid,kind,start,peak,end,**e):
                assert lo<=round(start*25)<=round(peak*25)<=round(end*25)<hi
                events.append(dict(id=f"{pid}.{kind}.{round(peak*25)}",window=w,person=pid,kind=kind,
                              start=start,peak=peak,end=end,level="candidate",evidence=e))
            timeline={}
            for pid in PEOPLE:
                root=out/pid
                seq=lane(s.root/"joined"/(pid+".jsonl"))
                assert len(seq)==hi-lo
                pos=lane(root/"posture/body.jsonl")
                f=lane(root/"motion/flow.jsonl")
                au=lane(root/"deep/au.jsonl")
                dd=lane(root/"deep/dynamic.jsonl")
                base={k:stats([r["au"][k] for r in seq if r["au"]]) for k in ("AU06","AU12","AU25")}
                base["yaw"]=stats([r["head"]["yaw"] for r in seq if r["head"]])
                base["iris"]=stats([r["iris"] for r in seq if r["iris"] is not None and abs(r["head"]["yaw"])<10])
                base["smile"]=stats([r["actions"]["smile"] for r in seq if r["valid"]])
                base["shoulder_depth"]=stats([r["body"]["depth_proxy"] for r in seq if r["body"]])
                iris0=base["iris"]["p10_p50_p90"][1] if base["iris"]["n"]>=20 else None
                orient=[direction(r,iris0) for r in seq]
                for k,rs in runs(seq,orient,4):
                    peak=max(rs,key=lambda r:abs(r["head"]["yaw"]))
                    emit(pid,"look_"+k,rs[0]["pts"],peak["pts"],rs[-1]["pts"],
                        yaw=round(peak["head"]["yaw"],1),iris_frames=sum(r["iris"] is not None for r in rs),
                        meaning="screen_direction_only")
                for side,rs in runs(seq,[r["av_candidate"] for r in seq],3):
                    emit(pid,"av_sync",rs[0]["pts"],rs[0]["pts"],rs[-1]["pts"],speaker="unknown")
                for x in lifts(pos,pos):
                    emit(pid,"wrist_"+x["side"],x["start"],x["apex"],x["end"],
                        support=x["hand_support"],elbow=x["elbow_up"],complete=x["complete"])
                for r in pos:
                    if r["scale"] and r["points"].get("left_shoulder"):
                        r["depth"]=r["points"]["left_shoulder"][2]-r["points"]["right_shoulder"][2]
                    else:r["depth"]=None
                q=base["shoulder_depth"]["p10_p50_p90"]
                if q:
                    for state,rs in runs(pos,[None if z["depth"] is None else ("high" if z["depth"]>q[2] else "low" if z["depth"]<q[0] else None) for z in pos],3):
                        peak=max(rs,key=lambda r:abs(r["depth"]-q[1]))
                        emit(pid,"shoulder_depth_"+state,rs[0]["pts"],peak["pts"],rs[-1]["pts"],proxy=peak["depth"])
                series=[dict(x,actions=x["actions"] or {},person_speech="possible_av_sync" if x["av_candidate"] else x["person_speech"]) for x in seq]
                for x in spots(series,[dict(a,ls5=a if a["intensity"] else None) for a in au],f):
                    emit(pid,"short_"+x["key"],x["start"],x["apex"],x["end"],
                         convergence=x["convergent"],confounds=x["confounds"],region_flow=x["contrast"],delta=x["independent_delta"])
                for t in dd:
                    j=t["frame"]-lo
                    span=seq[j:j+16]
                    if t["person_id"]!=pid or len(span)!=16 or span[-1]["frame"]!=t["end_frame"]:raise ValueError("slot")
                    t["consensus"]=None
                    t["raised_corners"]=None
                    if t["missing"]:continue
                    m,n=(max(t[k],key=t[k].get) for k in ["dfer","s2d"])
                    t["consensus"]=m if m==n else "disagree"
                    t["median_au12"]=float(np.median([r["au"]["AU12"] for r in span]))
                    t["raised_corners"]=bool(m==n=="happy" and t["median_au12"]>base["AU12"]["p10_p50_p90"][1]
                        and np.median([r["actions"]["smile"] for r in span])>base["smile"]["p10_p50_p90"][1])
                for state,rs in runs(dd,[t["raised_corners"] for t in dd],1):
                    xs=[r for r in seq if rs[0]["frame"]<=r["frame"]<=rs[-1]["end_frame"] and r["au"]]
                    top=max(xs,key=lambda r:r["au"]["AU12"])
                    emit(pid,"corner_support",xs[0]["pts"],top["pts"],xs[-1]["pts"],slots=len(rs),AU12=top["au"]["AU12"],
                         models=["LibreFace","DFER-CLIP","S2D","MediaPipe"])
                coverage=dict(frames=len(seq),face=sum(r["valid"] for r in seq),AU=base["AU12"]["n"],iris=sum(r["iris"] is not None for r in seq),
                    flow=sum(bool(r["flow"]) for r in seq),pose_n=len(pos),pose=sum(bool(r["scale"]) for r in pos),
                    hands=sum(bool(r["hands"]) for r in pos),dynamic_total=len(dd),dynamic=sum(not t["missing"] for t in dd),
                    disagree=sum(t["consensus"]=="disagree" for t in dd),av_cue=sum(r["av_candidate"] for r in seq))
                timeline[pid]=dict(baseline=base,coverage=coverage,orientation=orient,dynamic=dd)
                print(pid,w,coverage,flush=True)
            right=lane(s.root/"joined/right.jsonl")
            # Upper head texture in screen pixels, no metric contact claim.
            for state,rs in runs(right,[bool(x["texture"] and x["texture"]["dx"]<-s.w*.07 and
                                        x["texture"]["disagreement"]<.15) for x in right],3):
                peak=min(rs,key=lambda r:r["texture"]["dx"])
                emit("right","leftward_texture",rs[0]["pts"],peak["pts"],rs[-1]["pts"],**peak["texture"])
            left,mid=[timeline[p]["orientation"] for p in PEOPLE]
            axis=[dict(pts=i/25) for i in range(lo,hi)]
            for state,rs in runs(axis,[a=="R" and b=="L" for a,b in zip(left,mid)],4):
                emit("pair","facing_candidate",rs[0]["pts"],rs[0]["pts"],rs[-1]["pts"],eye_contact="unknown")
            windows[str(w)]=dict(label="holdout" if not w else "main",frames=[lo,hi],tracks=timeline,
                attention_samples=sum(a is not None and b is not None for a,b in zip(left,mid)),
                both_right=sum(a==b=="R" for a,b in zip(left,mid)))
        events.sort(key=lambda x:(x["start"],x["id"]))
        if len(set(e["id"] for e in events))!=len(events):raise ValueError("duplicate node")
        links=[]
        for i,a in enumerate(events):
            a["audio_ids"]=[r["id"] for r in transcripts if r["start"]<=a["end"] and r["end"]>a["start"]]
            for b in events[i+1:]:
                if b["start"]-a["end"]>1.5:break
                link=relate(a,b)
                if link:links.append(link)
        for x in transcripts:
            x["av_candidates"]=[e["id"] for e in events if e["kind"]=="av_sync" and x["id"] in e["audio_ids"]]
            x["interruption"]="unknown"
        result=dict(version=version,source=s.source,roles={"huang":"黄婷婷","li":"李艺彤","right":"右侧人物"},
            identity="reviewed seats within this fixed shot",units="source seconds, bounds included for sampled events",
            streams={p:"../joined/"+p+".jsonl" for p in ROLES},windows=windows,nodes=events,
            associations=links,asr=transcripts,vad=vad,truth="unlabelled",speaker="unknown")
        write(d/"interaction.json",result)
    s.stage("graph",["joined"],{},["behavior_engine/duo/graph.py","scripts/astra/temporal.py"],run)
    return s
if __name__=="__main__":
    graph(*sys.argv[1:])
