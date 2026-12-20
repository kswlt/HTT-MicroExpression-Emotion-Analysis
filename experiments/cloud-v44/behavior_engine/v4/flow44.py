"""Head-compensated local image motion on observed face landmarks only."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from collections import defaultdict

from .flow import ANCHORS, estimate_similarity
from .reason44 import digest, numeric


REGIONS={
    "mouth": (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185),
    "left_eye": (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    "right_eye": (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
    "nose_control": (1, 2, 4, 5, 6, 19, 94, 97, 98, 168, 197, 195, 196, 326, 327),
}


def face_motion(prev, curr, l0, l1, *, dis=None):
    """Return raw and compensated local motion in comparable 160px crop coordinates."""
    import cv2 as cv
    import numpy as np
    l0,l1=np.asarray(l0,dtype=np.float32)[:,:2], np.asarray(l1,dtype=np.float32)[:,:2]
    if min(len(l0),len(l1))<=max(max(x) for x in REGIONS.values()):
        return None
    if prev.shape!=curr.shape or not np.isfinite(l0).all() or not np.isfinite(l1).all():
        return None
    center=(l0.max(axis=0)+l0.min(axis=0))/2
    side=float(max(l0.max(axis=0)-l0.min(axis=0))*1.28)
    if side<75: return None
    crop=np.array([[160/side,0,80-center[0]*160/side],
                   [0,160/side,80-center[1]*160/side]],dtype=np.float32)
    p0,p1=(lx*crop[0,0]+crop[:,2] for lx in (l0,l1))
    ids=list(ANCHORS)
    if np.linalg.norm(p0[33]-p0[263])<32:
        return None
    m,valid=estimate_similarity(p0[ids],p1[ids],max_error_px=2.)
    if m is None:
        return None
    raw_shift=np.linalg.norm(p1[ids]-p0[ids],axis=1)
    fit=np.linalg.norm(p1[ids]-(p0[ids]@m[:,:2].T+m[:,2]),axis=1)
    if np.median(raw_shift)>18 or np.median(fit)>1.35:
        return None
    a=cv.warpAffine(prev,crop,(160,160))
    b=cv.warpAffine(curr,crop,(160,160))
    aligned=cv.warpAffine(b,m,(160,160),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
    support=cv.warpAffine(np.full(prev.shape,255,np.uint8),crop,(160,160),flags=cv.INTER_NEAREST)
    support=(support==255)&(cv.warpAffine(support,m,(160,160),flags=cv.WARP_INVERSE_MAP|cv.INTER_NEAREST)==255)
    if np.std(a[40:120,40:120])<8 or np.std(b[40:120,40:120])<8:
        return None
    dis=dis or cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    raw=np.linalg.norm(dis.calc(a,b,None),axis=2)
    aligned_flow=np.linalg.norm(dis.calc(a,aligned,None),axis=2)
    result={}
    for name,idx in REGIONS.items():
        mask=np.zeros((160,160),np.uint8)
        cv.fillConvexPoly(mask,cv.convexHull(np.rint(p0[list(idx)]).astype(np.int32)),1)
        mask=cv.dilate(mask,np.ones((9,9),np.uint8))>0
        gate=mask&support
        if gate.sum()<max(mask.sum()*.95,30): continue
        result[name]={
            "raw_median_px":round(float(np.median(raw[gate])),4),
            "residual_median_px":round(float(np.median(aligned_flow[gate])),4),
            "residual_p90_px":round(float(np.percentile(aligned_flow[gate],90)),4),
            "support_px":int(gate.sum())}
    if "nose_control" not in result:
        return None
    # Residual on relatively rigid reference is diagnostic, not inpainting/subtraction.
    return {"regions":result,"anchor_median_shift_px":round(float(np.median(raw_shift)),4),
            "anchor_median_fit_px":round(float(np.median(fit)),4),
            "trusted_local_residual":result["nose_control"]["residual_median_px"] < 1.5,
            "source":"head_aligned_DIS_resolution160"}


def scan(video, rows, landmarks, start, end):
    import cv2 as cv
    import numpy as np
    by=defaultdict(list)
    for r in rows:
        t=numeric(r.get("pts_sec"))
        if (t is not None and start<=t<=end and r.get("raw_face_valid")==1 and
                r.get("raw_face_occluded")!=1 and (r.get("raw_face_quality_score") or 0)>=.55):
            by[r["frame_index"]].append(r)
    if not by: return []
    cap=cv.VideoCapture(str(video))
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    n1=max(by)
    # Sequential decode avoids keyframe seeking differences in measurement IDs.
    previous={}
    output=[]
    try:
        with np.load(landmarks,allow_pickle=False) as npz:
            keys=set(npz.files)
            for n in range(n1+1):
                if n in by:
                    ok,img=cap.read()
                    if not ok: raise ValueError("media shorter than source feature indices")
                    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
                elif not cap.grab():
                    raise ValueError("media shorter than source feature indices")
                else: continue
                for row in by[n]:
                    actor=row["person_id"]
                    k=f"{actor}__{n}"
                    if k not in keys: continue
                    shot,t=row["shot_id"],row["pts_sec"]
                    current=npz[k]
                    old=previous.get((actor,shot))
                    if old and n-old[0]==1 and 0<t-old[1]<.075:
                        stats=face_motion(old[2],gray,old[3],current,dis=dis)
                        if stats is not None:
                            output.append({"actor_id":actor,"shot_id":shot,"start_s":old[1],"end_s":t,
                                "source_frames":[old[0],n],**stats})
                    previous[(actor,shot)]=(n,t,gray,current)
                previous={k:v for k,v in previous.items() if v[0]>=n-1}
    finally: cap.release()
    return output


def scan_isolated(video, model, start, end):
    """Rerun real MediaPipe landmarks for a window; no name or old track matching."""
    import cv2 as cv
    import mediapipe as mp
    import numpy as np

    metadata=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(video)]))
    pts=[float(r["best_effort_timestamp_time"]) for r in metadata["frames"]]
    if not pts or any(a>=b for a,b in zip(pts,pts[1:])):
        raise ValueError("missing or discontinuous video PTS")
    pts=[t-pts[0] for t in pts]
    wanted=[i for i,t in enumerate(pts) if start<=t<=end]
    if len(wanted)<2:
        return []
    api=mp.tasks.vision
    opts=api.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
      running_mode=api.RunningMode.VIDEO,num_faces=1,min_face_detection_confidence=.65,
      min_face_presence_confidence=.65,min_tracking_confidence=.70)
    cap=cv.VideoCapture(str(video))
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    last=None
    last_scene=None
    track=0
    output=[]
    try:
        with api.FaceLandmarker.create_from_options(opts) as detector:
            for n in range(wanted[-1]+1):
                if n < wanted[0]:
                    if not cap.grab(): raise ValueError("video ended before requested PTS")
                    continue
                ok,img=cap.read()
                if not ok: raise ValueError("video ended inside requested PTS")
                t=pts[n]
                gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
                scene=cv.resize(gray,(64,36),interpolation=cv.INTER_AREA)
                scene_break=last_scene is not None and np.mean(cv.absdiff(scene,last_scene))>32
                last_scene=scene
                landmarks=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                  data=cv.cvtColor(img,cv.COLOR_BGR2RGB)),round(t*1000)).face_landmarks
                if not landmarks:
                    last=None
                    continue
                current=np.array([(v.x*gray.shape[1],v.y*gray.shape[0]) for v in landmarks[0]],np.float32)
                d=np.linalg.norm(current[33]-current[263])
                jump=(last is None or abs(t-last[1])>.075 or
                      np.linalg.norm(current[1]-last[3][1]) > max(20.,d*.25))
                if jump or scene_break:
                    track+=1
                else:
                    obs=face_motion(last[2],gray,last[3],current,dis=dis)
                    if obs is not None:
                        scope=f"isolated_flow_window_{round(start*1000)}"
                        output.append({"actor_id":f"{scope}_{track}","shot_id":None,"identity_scope":scope,
                            "start_s":last[1],"end_s":t,"source_frames":[last[0],n],**obs})
                last=(n,t,gray,current)
    finally: cap.release()
    return output


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--features",type=Path)
    p.add_argument("--landmarks",type=Path)
    p.add_argument("--isolated-model",type=Path,help="use an anonymous local track only")
    p.add_argument("--start",type=float,required=True)
    p.add_argument("--end",type=float,required=True)
    a=p.parse_args(argv)
    import cv2 as cv
    cv.setNumThreads(2)
    source=digest(a.video)
    manifest=a.output.with_suffix(".manifest.json")
    if not 0<=a.start<a.end: p.error("invalid time range")
    if a.output.exists() or manifest.exists(): raise FileExistsError(a.output)
    if a.isolated_model:
        if a.features or a.landmarks: p.error("cannot combine isolated and existing-track input")
        provenance={"mode":"isolated_track_not_reconciled","landmark_model_sha256":digest(a.isolated_model)}
        flow=scan_isolated(a.video,a.isolated_model,a.start,a.end)
    else:
        if not (a.features and a.landmarks): p.error("provide features and landmarks or an isolated model")
        md=a.features.with_name("manifest.json")
        if json.loads(md.read_text())["data_version"]["source_sha256"]!=source:
            raise ValueError("video does not match Stage 1 manifest")
        provenance={"mode":"same_stage1_tracks","features_sha256":digest(a.features),
            "landmarks_sha256":digest(a.landmarks),"feature_manifest_sha256":digest(md)}
        rows=[json.loads(s) for s in a.features.read_text().splitlines()]
        flow=scan(a.video,rows,a.landmarks,a.start,a.end)
    with a.output.open("x") as f:
        for r in flow: f.write(json.dumps(r,allow_nan=False)+"\n")
    with manifest.open("x") as f:
        json.dump({"source_sha256":source,"observation_sha256":digest(a.output),**provenance,
            "rows":len(flow),"start_s":a.start,"end_s":a.end,
            "median_anchor_fit_px":statistics.median(r["anchor_median_fit_px"] for r in flow) if flow else None,
            "semantics":"local optical flow residuals, not facial action, affect or micro-expression classification"},f,indent=2)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
