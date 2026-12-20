"""Spatially anchored single-seat observation; never extend a track by holding values."""
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from ..stage1.face.target_tracker import _action_values
from ..stage1.face.mediapipe_backend import _quality
from .store import ROOT, PID, dump, sha


def extract(store, roi, *, seat=None):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    model=ROOT/"models/face_landmarker.task"
    opts=dict(num_faces=1,min_face_detection_confidence=.15,min_face_presence_confidence=.20,
              output_face_blendshapes=True,output_facial_transformation_matrixes=True)
    box=np.rint(np.array(roi)*[store.w,store.h,store.w,store.h]).astype(int)

    def run(d,version):
        settings=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),**opts)
        total=sum(hi-lo for lo,hi in store.windows)
        points=np.lib.format.open_memmap(d/"points.npy",mode="w+",dtype="float32",shape=(total,478,3))
        points[:]=np.nan

        def generate(detector):
            last=None
            prev=None
            for idx,(window,i,img) in enumerate(store.frames()):
                if prev!=window:
                    last=None
                    prev=window
                row=dict(frame=i,pts=store.pts[i],person_id=store.source["person_id"],window=window,version=version,
                         state="missing",quality_ok=False,quality=None,actions={},box=None,
                         attempts=0,landmark_index=idx,reason=["no_face"])
                crops=[box]
                if last is not None:
                    x,y,r,b=last
                    pad=.35*max(r-x,b-y)
                    crops.append((max(0,int(x-pad)),max(0,int(y-pad)),min(store.w,int(r+pad)),min(store.h,int(b+pad))))
                for attempt,rect in enumerate(crops):
                    x,y,r,b=map(int,rect)
                    crop=cv.resize(img[y:b,x:r],None,fx=1.6,fy=1.6,interpolation=cv.INTER_CUBIC)
                    result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(crop,cv.COLOR_BGR2RGB)))
                    row["attempts"]+=1
                    if not result.face_landmarks:
                        continue
                    lm=np.array([(x+p.x*(r-x),y+p.y*(b-y),p.z*(r-x)) for p in result.face_landmarks[0]],np.float32)
                    if lm.shape!=(478,3) or not np.isfinite(lm).all():
                        row.update(state="invalid",reason=["bad_points"])
                        continue
                    left,top=lm[:,:2].min(0).tolist()
                    right,bottom=lm[:,:2].max(0).tolist()
                    width=right-left
                    size=max(width,bottom-top)
                    center=(left+right)/2
                    if seat and not seat[0]*store.w<center<seat[1]*store.w:
                        row.update(state="invalid",reason=["outside_seat"])
                        continue
                    if not box[0]<center<box[2] or (last and abs(center-(last[0]+last[2])/2)>size*.75):
                        row.update(state="invalid",reason=["identity_uncertain"])
                        continue
                    tile=img[max(0,int(top)):int(bottom),max(0,int(left)):int(right)]
                    if not tile.size or not result.facial_transformation_matrixes:
                        row.update(state="invalid",reason=["geometry"])
                        continue
                    pitch,yaw,roll=Rotation.from_matrix(result.facial_transformation_matrixes[0][:3,:3]).as_euler("xyz",degrees=True).tolist()
                    blur=float(cv.Laplacian(cv.cvtColor(tile,cv.COLOR_BGR2GRAY),cv.CV_64F).var())
                    ok,q,reasons=_quality(yaw,size,blur,{})
                    bs={k.category_name:float(k.score) for k in result.face_blendshapes[0]}
                    if len(bs)!=52 or not .45<width/max(1,bottom-top)<1.5 or not np.isfinite(list(bs.values())).all():
                        ok,q,reasons=False,0.,["geometry_or_coefficients"]
                    points[idx]=lm
                    row.update(state=("redetected" if attempt else "detected") if ok else "invalid",
                               quality_ok=bool(ok),quality=round(q,4),reason=reasons,box=[left,top,right,bottom],
                               roi=[x,y,r,b],raw_bs=bs,actions=_action_values(bs) if ok else {},
                               pitch=pitch,yaw=yaw,roll=roll,blur=blur)
                    if ok:
                        last=row["box"]
                    break
                yield row
                if idx%1000==0:
                    print("face",idx,total,flush=True)
        with vision.FaceLandmarker.create_from_options(settings) as det:
            dump(d/"observations.jsonl",generate(det))
        points.flush()
    return store.stage("face",[],dict(model=sha(model),roi=roi,seat=seat,mp=mp.__version__,cv=cv.__version__,**opts),
                       ["behavior_engine/v3/face.py","behavior_engine/stage1/face/target_tracker.py",
                        "behavior_engine/stage1/face/mediapipe_backend.py"],run)
