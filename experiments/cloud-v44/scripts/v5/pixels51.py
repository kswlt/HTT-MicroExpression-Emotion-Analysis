"""Optical consistency check only. Trace lip corners relative to centre, from fixed start points."""
from .portrait import config,prepare,measure,out_dir
import cv2 as cv
import numpy as np
import json,os

def tracked(d,ev,cap,det):
    first=ev['eye_start'] or ev['start']
    last=ev['apex']
    cap.set(cv.CAP_PROP_POS_FRAMES,first)
    rows=[]
    for i in range(first,last+1):
        assert d.qok[i] and d.shot[i]==ev['shot']
        ok,frame=cap.read()
        if not ok: raise IOError(i)
        p=d.xyz[i,:,:2]
        x=p[263]-p[33]
        m=np.stack([x,[-x[1],x[0]]])*100/(x@x)
        off=np.array([90,61])-m@((p[33]+p[263])/2)
        g=cv.cvtColor(cv.warpAffine(frame,np.column_stack((m,off)),(180,180)),cv.COLOR_BGR2GRAY)
        haar=bool(len(det.detectMultiScale(g[90:],1.1,12,minSize=(40,18))))
        if i==first:
            start=g
            seeds=(p[[61,291,13,14]]@m.T+off).astype('float32')
        final,st,_=cv.calcOpticalFlowPyrLK(start,g,seeds,None,winSize=(21,21),maxLevel=0)
        back,rev,_=cv.calcOpticalFlowPyrLK(g,start,final,None,winSize=(21,21),maxLevel=0)
        err=float(np.max(np.linalg.norm(back-seeds,axis=1)))
        dy=final[:,1]-seeds[:,1]
        lift=float(dy[2:].mean()-dy[:2].mean()) if st.all() and rev.all() and err<1 else None
        rows.append(dict(frame=i,haar=haar,relative_lift_px=lift,roundtrip_error_px=err))
    return rows

def run():
    c=config();d,b=prepare(c);result=measure(d,b,c)
    det=cv.CascadeClassifier(os.path.relpath(cv.data.haarcascades+"haarcascade_smile.xml"))
    if det.empty(): raise IOError("OpenCV cascade missing")
    cap=cv.VideoCapture(str(d.data_dir/"source.mp4"))
    tests={}
    for x in result["smiles"]:
        rows=tracked(d,x,cap,det);tests[x["id"]]=rows
        print(x["id"],len(rows),sum(y["haar"] for y in rows),rows[-1])
    cap.release()
    (out_dir(c)/"pixels.json").write_text(json.dumps(tests,indent=1,allow_nan=False),encoding="utf8")
if __name__=="__main__":run()
