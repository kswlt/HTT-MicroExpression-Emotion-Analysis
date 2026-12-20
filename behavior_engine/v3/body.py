"""Measure pose and hands in separate CPU passes; match hands to visible wrists."""
import cv2 as cv
import numpy as np
from ..stage1.pose.pose_backend import compute_pose_features, _MP_POSE_NAMES
from .store import dump, lines, measured, sha


def associate(hands, points, scale, box, previous, t, dt_limit):
    candidates=[]
    for k,hand in enumerate(hands):
        for side in ("left","right"):
            wrist=points.get(side+"_wrist")
            if wrist is None:
                continue
            err=np.linalg.norm(hand[0,:2]-wrist[:2])/scale
            if err<.32:
                candidates.append((err,k,side))
    found={}
    for err,k,side in sorted(candidates):
        if side in found or any(x["index"]==k for x in found.values()):
            continue
        if any(k==j and s!=side and abs(e-err)<.08 for e,j,s in candidates):
            continue
        h=hands[k][:,:2]
        center=h[[0,5,9,13,17]].mean(0)
        speed=None
        interval=None
        if side in previous:
            prior=previous[side]
            dt=t-prior["pts"]
            if 0<dt<=dt_limit:
                speed=round(float(np.linalg.norm(center-prior["center"])/scale/dt),4)
                interval=dict(start=prior["pts"],end=t,seconds=round(dt,4),samples=2)
        x,y,r,b=box
        dist=np.linalg.norm(np.maximum(np.maximum([x,y]-h,h-[r,b]),0),axis=1)
        proximity="unknown"
        if dist.min()==0:
            proximity="overlap"
        elif dist.min()<.25*(b-y):
            proximity="near"
        else:
            proximity="far"
        found[side]=dict(index=k,pts=t,center=center.tolist(),speed=speed,speed_interval=interval,proximity=proximity,
                         wrist_error=round(float(err),4),landmarks=h.tolist())
    return found


def gate_pose_quality(features, minimum_elbow_angle=20.0):
    """Null anatomically implausible 2D elbow collapses, retaining the audit reason."""
    clean = dict(features)
    flags = []
    for side in ("left", "right"):
        key = f"{side}_elbow"
        angle = clean.get(key)
        if angle is not None and float(angle) < minimum_elbow_angle:
            clean[key] = None
            flags.append(f"{key}_implausible_2d_angle")
    return clean, flags


def body(store):
    import mediapipe as mp
    from pathlib import Path
    base=Path(mp.__file__).parent/"modules"
    weights={str(p.relative_to(base)):sha(p) for sub in ("pose_landmark","pose_detection","hand_landmark","palm_detection")
             for p in (base/sub).glob("*.tflite")}
    step=max(1,round(store.fps/5))
    params=dict(mp=mp.__version__,stride=step,weights=weights)
    def run(d,version):
        target={x["frame"]:x for x in lines(store.root/"face/observations.jsonl")}
        def poses(model):
            last=None
            for w,i,im in store.frames(step):
                if w!=last:
                    if last is not None:
                        model.reset()
                    last=w
                f=target[i]
                rec=dict(frame=i,pts=f["pts"],person_id=f["person_id"],version=version,
                         pose={},points={},scale=None,box=None)
                if measured(f):
                    x,y,r,b=f["box"]
                    cx=(x+r)/2
                    span=max(r-x,b-y)
                    left=max(0,int(cx-1.88*span))
                    right=min(store.w,int(cx+1.88*span))
                    top=max(0,int(y-.35*span))
                    bottom=min(store.h,int(b+4*span))
                    rec["box"]=[left,top,right,bottom]
                    res=model.process(cv.cvtColor(im[top:bottom,left:right],cv.COLOR_BGR2RGB))
                    if res.pose_landmarks:
                        pts={}
                        for j,name in _MP_POSE_NAMES.items():
                            p=res.pose_landmarks.landmark[j]
                            if p.visibility>=.6 and 0<=p.x<1 and 0<=p.y<1:
                                pts[name]=[left+p.x*(right-left),top+p.y*(bottom-top),p.z,p.visibility]
                        if {"nose","left_shoulder","right_shoulder"}<=pts.keys() and x<=pts["nose"][0]<=r and y<=pts["nose"][1]<=b:
                            width=float(np.linalg.norm(np.subtract(pts["left_shoulder"][:2],pts["right_shoulder"][:2])))
                            if .65*span<width<2.8*span:
                                feats, pose_flags=gate_pose_quality(compute_pose_features(pts))
                                if not {"left_hip","right_hip"}<=pts.keys():
                                    feats["hands_to_torso_ratio"]=feats["arms_folded_hint"]=None
                                rec.update(points=pts,pose=feats,pose_quality_flags=pose_flags,scale=width)
                yield rec
        with mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=.5,
                                   min_tracking_confidence=.5) as model:
            dump(d/"pose.jsonl",poses(model))
        def hands(model):
            prev={}
            last=None
            for rec,(w,i,im) in zip(lines(d/"pose.jsonl"),store.frames(step),strict=True):
                assert i==rec["frame"]
                if w!=last:
                    prev={}
                    if last is not None:
                        model.reset()
                    last=w
                found={}
                if rec["scale"]:
                    x,y,r,b=rec["box"]
                    res=model.process(cv.cvtColor(im[y:b,x:r],cv.COLOR_BGR2RGB))
                    palms=[np.array([[x+p.x*(r-x),y+p.y*(b-y)] for p in hand.landmark])
                           for hand in res.multi_hand_landmarks or []]
                    found=associate(palms,rec["points"],rec["scale"],target[i]["box"],prev,
                                    rec["pts"],3.0*step/store.fps)
                # Keep only last *observed* hand geometry across detector misses.
                # Speed is computed only when this same anatomical side returns
                # within 3 sample intervals. No hand location is copied forward.
                prev={side:value for side,value in prev.items()
                      if rec["pts"]-value["pts"]<=3.0*step/store.fps}
                prev.update(found)
                yield dict(frame=i,person_id=rec["person_id"],pts=rec["pts"],hands=found,version=version)
        with mp.solutions.hands.Hands(model_complexity=1,max_num_hands=2,min_detection_confidence=.45) as model:
            dump(d/"hands.jsonl",hands(model))
    return store.stage("body",["face"],params,["behavior_engine/v3/body.py","behavior_engine/stage1/pose/pose_backend.py"],run)
