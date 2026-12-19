"""Sparse visual context from non-target seats. No voice or personal identity assigned."""
from pathlib import Path
import cv2 as cv
import numpy as np
from .store import dump,lines,sha


def peers(store):
    import mediapipe as mp
    step=max(1,round(store.fps/5))
    model=Path(mp.__file__).parent/"modules/face_landmark/face_landmark.tflite"
    def run(d,version):
        target={r["frame"]:r["box"] for r in lines(store.root/"face/observations.jsonl")}
        def generate(det):
            for w,i,img in store.frames(step):
                ctx=[]
                res=det.process(cv.cvtColor(img,cv.COLOR_BGR2RGB))
                for face in res.multi_face_landmarks or []:
                    p=np.array([[v.x*store.w,v.y*store.h] for v in face.landmark])
                    x,y=p.min(0)
                    r,b=p.max(0)
                    if not target[i] or x<=target[i][2] or r-x<40:
                        continue
                    ctx.append(dict(box=[x,y,r,b],nose_offset=float((p[1,0]-(x+r)/2)/(r-x)),
                                    lip_gap=float(np.linalg.norm(p[13]-p[14])/(b-y))))
                yield dict(frame=i,pts=store.pts[i],others=sorted(ctx,key=lambda v:v["box"][0]),version=version)
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=3,min_detection_confidence=.25) as det:
            dump(d/"context.jsonl",generate(det))
    return store.stage("peers",["face"],dict(mp=mp.__version__,model=sha(model),stride=step),
                       ["behavior_engine/v3/peers.py"],run)
