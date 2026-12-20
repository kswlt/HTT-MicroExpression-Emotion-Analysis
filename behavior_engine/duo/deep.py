"""Stage 1: provenance-bound, serialized ONNX passes on single-seat crops."""
import sys,gc
from pathlib import Path
import numpy as np
import cv2 as cv
import onnxruntime as ort
from .acquire import store,ROLES,PEOPLE
from .models import ASSETS,S2D,align,d
from ..v3.store import lines,dump,read,write,sha,measured,ROOT
from ..v3.face import extract
from v4.au import AU_INTENSITY

def session(path):
    ort.preload_dlls(directory="")
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=2
    net=ort.InferenceSession(str(path),cfg,providers=[("CUDAExecutionProvider",{"use_tf32":"0"}),"CPUExecutionProvider"])
    net.disable_fallback()
    if net.get_providers()[0]!="CUDAExecutionProvider":
        raise RuntimeError("CUDA provider not active")
    return net

def forward(net,x):
    y=net.run(None,{net.get_inputs()[0].name:np.ascontiguousarray(x)})[0]
    if not np.isfinite(y).all():raise ValueError("nonfinite")
    return y

def sources(video,out,pid):
    s=store(video,out,pid)
    roi,seat=ROLES[pid]
    if not (s.root/"face/manifest.json").is_file():raise ValueError("finish face first")
    extract(s,roi,seat=seat)
    return s

def slots(obs):
    for window in sorted({x["window"] for x in obs}):
        ids=[i for i,x in enumerate(obs) if x["window"]==window]
        for j in range(0,len(ids)-15,10):
            yield ids[j:j+16]

def deep(video,out,pid):
    cv.setNumThreads(1)
    s=sources(video,out,pid)
    m=Path(out)/"models"
    paths={"au":m/"au.onnx","dfer":m/"dfer.onnx","s2d":ASSETS/"s2d.onnx"}
    hashes={k:sha(v) for k,v in paths.items()}
    if hashes["s2d"]!=S2D:raise ValueError("unverified S2D graph")
    for k in ("au","dfer"):
        if hashes[k]!=read(m/(k+".json"))["graph"]:raise ValueError("graph changed")
    def execute(folder,version):
        obs=list(lines(s.root/"face/observations.jsonl"))
        lm=np.load(s.root/"face/points.npy",mmap_mode="r")
        path=folder/"patch.tmp"
        patches=np.memmap(path,dtype=np.uint8,mode="w+",shape=(len(obs),224,224,3))
        rows=[]
        for idx,(f,(w,i,img)) in enumerate(zip(obs,s.frames(),strict=True)):
            if f["frame"]!=i or f["person_id"]!=pid or w!=f["window"]:raise ValueError("identity")
            reason="ok"
            if not measured(f):reason=f["reason"][0]
            elif max(abs(f["yaw"]),abs(f["pitch"]))>25:reason="pose"
            elif f["quality"]<.6:reason="quality"
            else:
                c=align(img,lm[idx],"ls5")
                if c is None:reason="registration"
                else:patches[idx]=c[0]
            rows.append(dict(person_id=pid,frame=i,pts=f["pts"],window=w,version=version,
                             reason=reason,raw=None,intensity=None))
        ids=[i for i,r in enumerate(rows) if r["reason"]=="ok"]
        windows=list(slots(rows))
        temporal=[dict(person_id=pid,frame=rows[ix[0]]["frame"],end_frame=rows[ix[-1]]["frame"],
            window=rows[ix[0]]["window"],version=version,missing=[rows[i]["frame"] for i in ix if rows[i]["reason"]!="ok"],
            dfer=None,s2d=None) for ix in windows]
        for model,graph in paths.items():
            net=session(graph)
            if model!="s2d":
                err=float(np.max(abs(forward(net,np.load(m/"reference.npy"))-np.array(read(m/(model+".json"))["expected"]))))
                print(model,"native deviation",err,flush=True)
                if err>1e-4:raise ValueError("parity")
            if model=="au":
                for j in range(0,len(ids),16):
                    batch=ids[j:j+16]
                    for i,y in zip(batch,forward(net,patches[batch]),strict=True):
                        rows[i].update(raw=y.tolist(),intensity=dict(zip([f"AU{k:02d}" for k in AU_INTENSITY],np.clip(y*5,0,5).tolist(),strict=True)))
                dump(folder/"au.jsonl",rows)
            else:
                for ix,t in zip(windows,temporal):
                    if t["missing"]:continue
                    scores=forward(net,patches[ix]).reshape(-1)
                    if min(scores)<0 or abs(sum(scores)-1)>1e-5:raise ValueError("distribution")
                    t[model]=dict(zip(d.LABELS,scores.tolist(),strict=True))
            print(pid,model,len(ids),sum(not t["missing"] for t in temporal),flush=True)
            del net
            gc.collect()
        dump(folder/"dynamic.jsonl",temporal)
        del patches
        path.unlink()
    s.stage("deep",["face"],dict(models=hashes,ort=ort.__version__,tf32=False),
        ["behavior_engine/duo/deep.py","scripts/astra/tracks.py","behavior_engine/duo/models.py"],execute)
    return s

if __name__=="__main__":
    deep(*sys.argv[1:])
