"""Independent two-seat check. No reference-person labels or audio attribution."""
import sys,gc
from pathlib import Path
import cv2 as cv
import numpy as np
from .deep import session,forward,ASSETS,align,S2D
from ..v3.store import FeatureStore,measured,read,write,lines,dump,sha
from ..v3.face import extract
from ..v3.body import body
from ..v3.motion import motion
from v4.dynamic44_probe import LABELS

def check(out):
    cv.setNumThreads(1)
    out=Path(out)
    video=out/"holdout_intel.mp4"
    assert sha(video)=="650166430c4bf9ddc470ac17a86d1fcbd6d76c64e60ed73675fdc6b3e3d3af38"
    d=out/"external"
    summary={}
    for j,pid in enumerate(("seat_a","seat_b")):
        s=FeatureStore(d/pid,video,[[216,312],[864,960]],person_id=pid)
        assert s.fps==12
        extract(s,[.5*j,0,.5*j+.5,1],seat=[.5*j,.5*j+.5])
        motion(s)
        body(s)
        def execute(folder,version):
            obs=list(lines(s.root/"face/observations.jsonl"))
            pts=np.load(s.root/"face/points.npy")
            samples={}
            data=[]
            for r,(w,i,img) in zip(obs,s.frames(),strict=True):
                assert r["frame"]==i and r["person_id"]==pid and r["window"]==w
                x=dict(frame=i,pts=r["pts"],window=w,person_id=pid,valid=measured(r),reason=r["reason"],
                       yaw=r.get("yaw"),raw=None,window_scores=None)
                if measured(r) and max(abs(r["yaw"]),abs(r["pitch"]))<=25 and r["quality"]>=.6:
                    c=align(img,pts[r["landmark_index"]],"ls5")
                    if c:samples[i]=c[0]
                data.append(x)
            for kind in ("au","dfer","s2d"):
                path=out/"models"/(kind+".onnx") if kind!="s2d" else ASSETS/"s2d.onnx"
                assert sha(path)==(S2D if kind=="s2d" else read(out/"models"/(kind+".json"))["graph"])
                net=session(path)
                for x in data:
                    i=x["frame"]
                    if i not in samples:continue
                    if kind=="au":
                        x["raw"]=forward(net,samples[i][None])[0].tolist()
                    elif (i-s.windows[x["window"]][0])%5==0 and all(t in samples for t in range(i,i+16)):
                        prob=forward(net,np.stack([samples[t] for t in range(i,i+16)])).reshape(-1)
                        if x["window_scores"] is None:x["window_scores"]={}
                        x["window_scores"][kind]=dict(zip(LABELS,prob.tolist(),strict=True))
                del net
                gc.collect()
            dump(folder/"measurements.jsonl",data)
        s.stage("check",["face","body","motion"],dict(au=sha(out/"models/au.onnx"),dfer=sha(out/"models/dfer.onnx"),s2d=S2D),
                ["behavior_engine/duo/holdout.py","behavior_engine/duo/deep.py","scripts/astra/tracks.py"],execute)
        rows=list(lines(s.root/"check/measurements.jsonl"))
        summary[pid]=dict(frames=len(rows),face=sum(r["valid"] for r in rows),AU=sum(bool(r["raw"]) for r in rows),
            slots=34,valid_slots=sum(bool(r["window_scores"]) for r in rows),
            both_happy=[round(r["pts"],3) for r in rows if r["window_scores"] and all(max(q,key=q.get)=="happy" for q in r["window_scores"].values())],
            pose=sum(bool(x["scale"]) for x in lines(s.root/"body/pose.jsonl")),
            hands=sum(bool(x["hands"]) for x in lines(s.root/"body/hands.jsonl")),
            flow=sum(x["usable"] for x in lines(s.root/"motion/flow.jsonl")))
        print(pid,summary[pid])
    write(d/"summary.json",summary)
    return summary

if __name__=="__main__":
    check(sys.argv[2])
