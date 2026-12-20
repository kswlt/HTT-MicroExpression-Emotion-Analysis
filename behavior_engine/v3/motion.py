"""Face-sized DIS, robust landmark registration, explicit nuisance measurements."""
import cv2 as cv
import numpy as np
from .store import measured, lines, dump

ANCHORS=[10,151,168,6,197,195,5,4,127,356,33,263,133,362,234,454,93,323]
REGIONS={"eye_l":[33,133,159,145],"eye_r":[263,362,386,374],
         "mouth":[61,291,13,14],"brow_l":[70,107,105],"brow_r":[300,336,334]}
ROTATION_RECOVERY_PAIRS=2


def rotation_recovery(record, remaining):
    """Discard short post-turn residual flow until the registered face settles."""
    if record.get("reason")=="fast_rotation":
        return record,ROTATION_RECOVERY_PAIRS
    if record.get("reason")=="no_valid_pair":
        return record,0
    if remaining>0:
        if record.get("usable"):
            record={**record,"usable":False,"reason":"rotation_recovery"}
        return record,remaining-1
    return record,0


def registration(prev,cur):
    m,inliers=cv.estimateAffinePartial2D(cur[ANCHORS],prev[ANCHORS],method=cv.RANSAC,
                                        ransacReprojThreshold=2.0,refineIters=10)
    return m,int(inliers.sum()) if inliers is not None else 0


def residual(dis,a,b):
    flow=dis.calc(a,b,None)
    return flow-np.median(flow.reshape(-1,2),axis=0)


def tile(img,box,lm):
    x,y,r,b=box
    s=128/(1.15*max(r-x,b-y))
    mat=np.array([[s,0,64-s*(x+r)/2],[0,s,64-s*(y+b)/2]],np.float32)
    gray=cv.cvtColor(cv.warpAffine(img,mat,(128,128)),cv.COLOR_BGR2GRAY)
    pts=cv.transform(lm[None,:,:2].copy(),mat)[0]
    return gray,pts


def analyze(dis,prior,current,dt):
    a,p,old=prior
    b,q,new=current
    m,count=registration(p,q)
    speed=max(abs(new[k]-old[k]) for k in ("pitch","yaw","roll"))/dt
    if m is None or count<10:
        return dict(usable=False,reason="registration",inliers=count,angular_speed=speed)
    method="landmark_similarity"
    if speed>100:
        # Large out-of-plane rotation biases 2-D landmark registration.
        region=np.zeros(a.shape,np.uint8)
        cv.fillConvexPoly(region,cv.convexHull(p.astype(np.int32)),1)
        src=cv.goodFeaturesToTrack(a,120,.01,4,mask=region)
        if src is not None:
            dst,status,_=cv.calcOpticalFlowPyrLK(a,b,src,None)
            keep=status.ravel()>0
            if keep.sum()>=12:
                candidate,inliers=cv.estimateAffinePartial2D(dst[keep],src[keep],ransacReprojThreshold=2.)
                if candidate is not None and inliers.sum()>=12 and .75<np.linalg.det(candidate[:,:2])<1.35:
                    m,count,method=candidate,int(inliers.sum()),"LK_similarity"
    aligned=cv.warpAffine(b,m,(128,128),borderMode=cv.BORDER_REFLECT)
    light=float(np.median(aligned.astype(float)-a))
    normalized=np.clip(aligned.astype(float)-light,0,255).astype(np.uint8)
    flow=residual(dis,a,normalized)
    mag=np.linalg.norm(flow,axis=2)
    mask=np.zeros(a.shape,np.uint8)
    cv.fillConvexPoly(mask,cv.convexHull(p.astype(np.int32)),1)
    face=mag[mask>0]
    regions={}
    for name,ids in REGIONS.items():
        x,y,w,h=cv.boundingRect(p[ids])
        roi=flow[max(0,y-5):y+h+5,max(0,x-4):x+w+4]
        if roi.size:
            regions[name]=dict(mean=float(np.linalg.norm(roi,axis=2).mean()),
                               vector=roi.mean(axis=(0,1)).tolist())
    reason="fast_rotation" if speed>100 else "lighting" if abs(light)>18 else None
    return dict(method=method,usable=reason is None,reason=reason,inliers=count,angular_speed=speed,
                lighting=light,mean=float(face.mean()),regions=regions,
                normalized_per_sec=float(face.mean())*1.15/128/dt)


def motion(store):
    def run(d,version):
        points=np.load(store.root/"face/points.npy",mmap_mode="r")
        dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        def generate():
            prev=None
            recovery=0
            for f,(w,i,im) in zip(lines(store.root/"face/observations.jsonl"),store.frames(),strict=True):
                assert f["frame"]==i
                rec=dict(usable=False,reason="no_valid_pair")
                if measured(f):
                    current=(*tile(im,f["box"],points[f["landmark_index"]]),f)
                    if prev and prev[2]["window"]==w:
                        rec=analyze(dis,prev,current,f["pts"]-prev[2]["pts"])
                        rec,recovery=rotation_recovery(rec,recovery)
                    prev=current
                else:
                    prev=None
                    recovery=0
                yield dict(frame=i,pts=f["pts"],person_id=f["person_id"],version=version,**rec)
        dump(d/"flow.jsonl",generate())
    return store.stage("motion",["face"],dict(cv=cv.__version__),["behavior_engine/v3/motion.py"],run)
