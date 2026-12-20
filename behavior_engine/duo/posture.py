"""Seat-specific static pose recovery. Do not rely on a valid AU to see an arm."""
import sys
import cv2 as cv
import numpy as np
from .acquire import ROLES
from .context import context
from ..v3.body import body,associate,_MP_POSE_NAMES,compute_pose_features,gate_pose_quality
from ..v3.store import dump,lines

def posture(video,out,pid):
    import mediapipe as mp
    s=context(video,out,pid)
    body(s)
    def execute(folder,version):
        heads={r["frame"]:r["head"] for r in lines(s.root/"context/head.jsonl")}
        lo,hi=ROLES[pid][1]
        box={"huang":(44,70,550,720),"li":(431,73,892,720)}[pid]
        def iter_results():
            with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=1) as det,mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=3) as palms:
                for p,h,(w,i,img) in zip(lines(s.root/"body/pose.jsonl"),lines(s.root/"body/hands.jsonl"),s.frames(5),strict=True):
                    assert p["frame"]==h["frame"]==i and p["person_id"]==h["person_id"]==pid
                    row=dict(frame=i,pts=p["pts"],window=w,person_id=pid,version=version,source="missing",points={},pose={},scale=None,hands={})
                    if p["scale"]:
                        row.update(source="tracked",points=p["points"],pose=p["pose"],scale=p["scale"],hands=h["hands"])
                        yield row
                        continue
                    l,t,r,b=box
                    rgb=cv.cvtColor(img[t:b,l:r],cv.COLOR_BGR2RGB)
                    res=det.process(rgb)
                    if res.pose_landmarks:
                        pts={}
                        for j,name in _MP_POSE_NAMES.items():
                            a=res.pose_landmarks.landmark[j]
                            if a.visibility>=.6 and 0<=a.x<1 and 0<=a.y<1:
                                pts[name]=[l+a.x*(r-l),t+a.y*(b-t),a.z,a.visibility]
                        if {"nose","left_shoulder","right_shoulder"}<=pts.keys():
                            left,right=[np.array(pts[k+"_shoulder"][:2]) for k in ("left","right")]
                            size=float(np.linalg.norm(left-right))
                            nose=pts["nose"]
                            head=heads[i]
                            ok=(lo*s.w<nose[0]<hi*s.w and lo*s.w<(left[0]+right[0])/2<hi*s.w and
                                .065*s.w<size<.28*s.w and (not head or abs(nose[0]-head["x"])<head["width"]*.72))
                            if ok:
                                feats,_=gate_pose_quality(compute_pose_features(pts))
                                hres=palms.process(rgb)
                                handpts=[np.array([[l+a.x*(r-l),t+a.y*(b-t)] for a in hand.landmark])
                                         for hand in hres.multi_hand_landmarks or []]
                                found=associate(handpts,pts,size,[0,0,0,0],{},p["pts"],.2)
                                for hand in found.values():hand["proximity"]="unknown"
                                row.update(source="static_pose_only" if not head else "static_head_checked",points=pts,
                                           pose=feats,scale=size,hands=found)
                    yield row
        dump(folder/"body.jsonl",iter_results())
    s.stage("posture",["body","context"],dict(mp=mp.__version__),["behavior_engine/duo/posture.py","behavior_engine/duo/acquire.py"],execute)
    return s

if __name__=="__main__":
    posture(*sys.argv[1:])
