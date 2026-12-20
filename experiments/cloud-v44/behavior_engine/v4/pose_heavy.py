"""Offline full-picture multi-pose; never give a face-only crop to the body model."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from math import dist
import time

import cv2 as cv

JOINTS={"nose":0,"left_ear":7,"right_ear":8,"left_shoulder":11,"right_shoulder":12,
        "left_elbow":13,"right_elbow":14,"left_wrist":15,"right_wrist":16,
        "left_hip":23,"right_hip":24}


def detect(video, model, rows, *, stride=2, num_poses=3):
    import mediapipe as mp
    api=mp.tasks.vision
    options=api.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=api.RunningMode.VIDEO,num_poses=num_poses,min_pose_detection_confidence=.5,
        min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    src={r["frame_index"]:(r["pts_sec"],r["shot_id"]) for r in rows}
    if not src:
        return [],{}
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("failed to open video for whole-picture pose")
    observed=[]
    last_shot=None
    active={}
    next_id=1
    t0=time.monotonic()
    last_ms=-1
    source_count=0
    modelobj=None
    try:
        for i in range(max(src)+1):
            ok,frame=cap.read()
            if not ok:
                raise ValueError("video ended before frame observation indices")
            if i%stride or i not in src:
                continue
            ts,shot=src[i]
            if last_shot!=shot:
                if modelobj is not None:
                    modelobj.close()
                modelobj=api.PoseLandmarker.create_from_options(options)
                active.clear();next_id=1;last_ms=-1;last_shot=shot
            ms=max(last_ms+1,round(ts*1000))
            result=modelobj.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                      data=cv.cvtColor(frame,cv.COLOR_BGR2RGB)),ms)
            last_ms=ms
            source_count+=1
            h,w=frame.shape[:2]
            detections=[]
            for pose in result.pose_landmarks:
                pts={key:(p.x*w,p.y*h,p.z*w,min(float(p.visibility or 0),float(p.presence or 0)))
                     for key,index in JOINTS.items() for p in (pose[index],)}
                a,b=pts["left_shoulder"],pts["right_shoulder"]
                if min(a[3],b[3])<.55 or dist(a[:2],b[:2])<30:
                    continue
                center=((a[0]+b[0])/2,(a[1]+b[1])/2)
                width=dist(a[:2],b[:2])
                if any(dist(center,d[0]) < .28*min(width,d[1]) for d in detections):
                    continue
                detections.append((center,width,pts))
            assigned={}
            used=set()
            for _,di,tid in sorted((dist(d[0],a[0])/min(d[1],a[1]),di,tid)
                    for di,d in enumerate(detections) for tid,a in active.items()
                    if 0<ts-a[2]<=.33 and .62<=d[1]/a[1]<=1.62):
                d=detections[di]
                previous=active[tid]
                if di in assigned or tid in used or dist(d[0],previous[0])>.48*min(d[1],previous[1]):
                    continue
                assigned[di]=tid
                used.add(tid)
            active={tid:a for tid,a in active.items() if ts-a[2]<=.33}
            for di,(center,width,pts) in enumerate(detections):
                tid=assigned.get(di)
                if tid is None:
                    tid=next_id;next_id+=1
                active[tid]=(center,width,ts)
                observed.append({"frame_index":i,"pts_sec":ts,"shot_id":shot,
                                 "person_id":f"body_s{shot:03d}_{tid:03d}","keypoints":pts,
                                 "metadata":{"backend":"mediapipe_pose_landmarker_full_picture",
                                             "identity":"anonymous, within shot only"}})
    finally:
        cap.release()
        if modelobj:
            modelobj.close()
    return observed,{"sampled_video_frames":source_count,"measured_torso_rows":len(observed),
                     "elapsed_s":round(time.monotonic()-t0,3),"stride":stride}


def main(argv=None):
    p=argparse.ArgumentParser()
    for k in ("video","features","model","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--stride",type=int,default=2)
    p.add_argument("--start",type=float)
    p.add_argument("--end",type=float)
    args=p.parse_args(argv)
    if args.stride<1:
        p.error("stride must be positive")
    def sha(path):
        with Path(path).open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    m=json.loads(args.features.with_name("manifest.json").read_text())
    if sha(args.video)!=m["data_version"]["source_sha256"]:
        raise ValueError("source mismatch")
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        raise FileExistsError(args.out)
    rows=[json.loads(l) for l in args.features.read_text().splitlines() if l.strip()]
    rows=[r for r in rows if (args.start is None or r["pts_sec"]>=args.start)
                              and (args.end is None or r["pts_sec"]<=args.end)]
    observed,stats=detect(args.video,args.model,rows,stride=args.stride)
    with args.out.open("x") as f:
        for row in observed:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    with args.out.with_suffix(".manifest.json").open("x") as f:
        json.dump({**stats,"source_sha256":sha(args.video),"weight_sha256":sha(args.model),
                   "observation_sha256":sha(args.out),"start":args.start,"end":args.end},f,indent=2)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
