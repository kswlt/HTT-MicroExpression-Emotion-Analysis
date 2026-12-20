"""Frame joins for the dual store. The mixed track never identifies a speaker."""
import numpy as np
from pathlib import Path
from ..v3.store import read,lines,sha,digest,dump,write,ROOT,measured
from ..v3.features import eye_ratio,speaker_cues
from .acquire import store,PEOPLE,ROLES,WINDOWS

def verify(out,s,pid,stages):
    d=Path(out)/pid
    source=read(d/"source.json")
    if source!=dict(s.source,person_id=pid): raise ValueError("wrong track "+pid)
    ids={}
    for stage in stages:
        m=read(d/stage/"manifest.json")
        ins=m["inputs"]
        if (m["version"]!=digest(ins) or ins["source"]!=digest(source)
            or any(ids[k]!=v for k,v in ins["parents"].items())
            or any(sha(ROOT/k)!=v for k,v in ins["code"].items())
            or any(sha(d/stage/k)!=v for k,v in m["outputs"].items())):
            raise ValueError("stale input "+pid+"/"+stage)
        ids[stage]=digest([m["version"],m["outputs"]])
    return ids

def index(path,pid,clock):
    table={}
    for r in lines(path):
        f=r["frame"]
        if r["person_id"]!=pid or f not in clock or f in table or abs(r["pts"]-f/25)>1e-5:
            raise ValueError("ambiguous join "+str(path))
        table[f]=r
    return table

def gaze(p,r):
    # Signed offset within eye corners, image right positive. Not a 3D point of regard.
    if not measured(r) or abs(r["yaw"])>25 or abs(r["pitch"])>25 or eye_ratio(p)<=.16:
        return None
    values=[]
    for a,b,iris in [(33,133,468),(362,263,473)]:
        u=p[b,:2]-p[a,:2]
        if np.linalg.norm(u)<12:return None
        values.append(float((p[iris,:2]-p[a,:2])@u/(u@u)-.5))
    if min(values)<-.5 or max(values)>.5 or abs(values[0]-values[1])>.22:return None
    return round(float(np.mean(values)),4)

def body_data(p):
    if not p or not p["scale"]:return None
    pts=p["points"]
    l,r=pts["left_shoulder"],pts["right_shoulder"]
    arms={}
    for side in ("left","right"):
        w=pts.get(side+"_wrist")
        if w is None:continue
        ear=pts.get(side+"_ear")
        hand=p["hands"].get(side)
        arms[side]=dict(above=round((pts[side+"_shoulder"][1]-w[1])/p["scale"],4),
            wrist=[round(a,2) for a in w[:2]],ear=None if not ear else round(float(np.linalg.norm(np.subtract(ear[:2],w[:2]))/p["scale"]),4),
            hand_error=hand["wrist_error"] if hand else None)
    return dict(source=p["source"],arms=arms,scale=p["scale"],shoulder_slope=round((l[1]-r[1])/p["scale"],3),
        depth_proxy=round(l[2]-r[2],4),lean=p["pose"].get("torso_lean_deg"))

def join(video,out):
    out=Path(out)
    s=store(video,out,"pair")
    deps={p:verify(out,s,p,(["face","context","motion","body","posture","deep"] if p in PEOPLE else ["face","context"])) for p in ROLES}
    deps["global_audio"]=verify(out,s,"global_audio",["audio"])
    def run(d,version):
        clock={i:w for w,(lo,hi) in enumerate(WINDOWS) for i in range(lo,hi)}
        audio=index(out/"global_audio/audio/frames.jsonl","global_audio",clock)
        for pid in ROLES:
            root=out/pid
            def load(k):return index(root/(k+".jsonl"),pid,clock)
            heads=load("context/head")
            if pid=="right":
                dump(d/"right.jsonl",(heads[i] for i in clock))
                continue
            face,flow,au,poses=map(load,["face/observations","motion/flow","deep/au","posture/body"])
            lm=np.load(root/"face/points.npy",mmap_mode="r")
            seq=[]
            for i,w in clock.items():
                f,m,a,h,v=face[i],flow[i],au[i],heads[i],audio[i]
                if any(x["window"]!=w for x in (f,a,h,v)):raise ValueError("cross-window")
                ok=measured(f)
                pts=lm[f["landmark_index"]]
                reg=m.get("regions") if m["usable"] else None
                row=dict(frame=i,pts=f["pts"],window=w,person_id=pid,version=version,valid=ok,
                    state=f["state"],reason=f["reason"],quality=f["quality"],box=f["box"],head=h["head"],head_state=h["state"],
                    texture=h["texture"],iris=gaze(pts,f),eye_ratio=eye_ratio(pts) if ok else None,
                    actions=f["actions"] if ok else None,au=a["intensity"],au_reason=a["reason"],
                    flow={k:z["mean"] for k,z in reg.items()} if reg else None,flow_reason=m["reason"],
                    angular_speed=m.get("angular_speed"),body=body_data(poses.get(i)),body_sample=i in poses,
                    voice=v["global_voice"],rms_db=v["rms_db"],segment=v["segment"],speaker="unknown",person_speech=v["person_speech"])
                if row["au"] and not ok:raise ValueError("bad AU")
                seq.append(row)
            speaker_cues(seq,25)
            for r in seq:
                r["av_candidate"]=r["person_speech"]=="possible_av_sync"
                r["person_speech"]="unknown" if r["voice"] is not False else "no_global_voice"
            dump(d/(pid+".jsonl"),seq)
    s.stage("joined",[],dict(sources=deps),["behavior_engine/duo/join.py","behavior_engine/v3/features.py"],run)
    return s

if __name__=="__main__":
    import sys
    join(*sys.argv[1:])
