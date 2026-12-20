"""Separate partial geometry from valid face measurements. No AU on profile tracks."""
import sys
import cv2 as cv
import numpy as np
from itertools import groupby
from scipy.spatial.transform import Rotation
from .deep import sources
from .acquire import ROLES
from ..v3.store import dump,lines,ROOT,sha
from texture import track

def info(box):
    l,t,r,b=box
    return dict(x=(l+r)/2,y=(t+b)/2,height=b-t,width=r-l)

def context(video,out,pid):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    cv.setNumThreads(1)
    s=sources(video,out,pid)
    task=ROOT/"models/face_landmarker.task"
    def execute(folder,version):
        obs=list(lines(s.root/"face/observations.jsonl"))
        rows=[]
        opt=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
                num_faces=3,output_facial_transformation_matrixes=True)
        with vision.FaceLandmarker.create_from_options(opt) as det:
            for f,(w,i,img) in zip(obs,s.frames(),strict=True):
                a=dict(frame=i,pts=f["pts"],person_id=pid,window=w,version=version,state="unavailable",head=None,texture=None)
                rows.append(a)
                if f["quality_ok"] or f["reason"]==["large_profile"]:
                    a.update(state="measured" if f["quality_ok"] else "profile_only",
                             head=dict(**info(f["box"]),yaw=f["yaw"],pitch=f["pitch"],roll=f["roll"]))
                    continue
                x=s.w//3 if pid!="huang" else 0
                crop=cv.cvtColor(img[:3*s.h//4,x:],cv.COLOR_BGR2RGB)
                res=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=crop))
                valid=[]
                for marks,m in zip(res.face_landmarks,res.facial_transformation_matrixes,strict=True):
                    lm=np.array([(x+p.x*crop.shape[1],p.y*crop.shape[0]) for p in marks])
                    b=info([*lm.min(0),*lm.max(0)])
                    lo,hi=ROLES[pid][1]
                    if lo*s.w<b["x"]<hi*s.w and min(b["height"],b["width"])>=60:
                        pitch,yaw,roll=Rotation.from_matrix(m[:3,:3]).as_euler("xyz",degrees=True)
                        valid.append(dict(**b,yaw=yaw,pitch=pitch,roll=roll))
                if len(valid)==1:a.update(state="redetected_geometry_only",head=valid[0])
        # Use a separate texture channel around face outages. No replacement of face data.
        for missing,g in groupby(range(len(rows)),lambda i:not rows[i]["head"]):
            ids=list(g)
            if not missing or not 4<=len(ids)<=100: continue
            a,b=ids[0]-1,ids[-1]+1
            if a<0 or b>=len(rows) or rows[a]["window"]!=rows[b]["window"]:continue
            cap=cv.VideoCapture(str(video))
            cap.set(1,rows[a]["frame"])
            imgs=[cv.cvtColor(cap.read()[1],cv.COLOR_BGR2GRAY) for _ in range(a,b+1)]
            cap.release()
            l,r=rows[a]["head"],rows[b]["head"]
            u,v=track(imgs,l,True),track(imgs[::-1],r,True)[::-1]
            for i in ids:
                f,h=u[i-a],v[i-a]
                if not f or not h:continue
                err=float(np.hypot(l["x"]+f["dx"]-r["x"]-h["dx"],l["y"]+f["dy"]-r["y"]-h["dy"])/l["height"])
                rows[i]["texture"]=dict(origin=rows[a]["pts"],dx=f["dx"],dy=f["dy"],support=f["points"],
                                         disagreement=err,review_only=True)
        print(pid,{k:sum(x["state"]==k for x in rows) for k in set(x["state"] for x in rows)},sum(bool(x["texture"]) for x in rows))
        dump(folder/"head.jsonl",rows)
    s.stage("context",["face"],dict(model=sha(task),mp=mp.__version__),["behavior_engine/duo/context.py","scripts/astra/texture.py"],execute)
    return s

if __name__=="__main__":
    context(*sys.argv[1:])
