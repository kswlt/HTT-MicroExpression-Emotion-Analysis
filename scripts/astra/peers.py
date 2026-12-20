"""Single-shot seat ordering. Withhold both peer assignments on unpaired detections."""
import json
import sys
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation
from tracks import inputs,frames,cv,sha,np

def observe(result,x,w,h):
    faces=[]
    for marks,mat in zip(result.face_landmarks,result.facial_transformation_matrixes,strict=True):
        pts=np.array([(x+p.x*w,p.y*h) for p in marks])
        l,t=pts.min(axis=0)
        r,b=pts.max(axis=0)
        if not (x<l<r<x+w and 0<t<b<h and r-l>=60 and .45<(r-l)/(b-t)<1.5):
            continue
        pitch,yaw,roll=Rotation.from_matrix(mat[:3,:3]).as_euler("xyz",degrees=True)
        faces.append(dict(x=(l+r)/2,y=(t+b)/2,height=b-t,width=r-l,pitch=pitch,yaw=yaw,roll=roll))
    if len(faces)!=2:
        return None
    m,r=sorted(faces,key=lambda a:a["x"])
    if r["x"]-m["x"]<max(r["width"],m["width"]):
        return None
    return dict(mid=m,right=r,sep=(r["x"]-m["x"])*2/(m["height"]+r["height"]))

def main():
    video,root,out,rows,_=inputs()
    task=Path(sys.argv[4])
    print(sha(task),mp.__version__)
    cfg=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
        num_faces=3,output_facial_transformation_matrixes=True)
    cv.setNumThreads(1)
    count=0
    with vision.FaceLandmarker.create_from_options(cfg) as det,(out/"peers.jsonl").open("x") as f:
        for row,img in frames(video,rows):
            h,w=img.shape[:2]
            x=w//3
            crop=cv.cvtColor(img[:3*h//4,x:],cv.COLOR_BGR2RGB)
            res=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=crop))
            pair=observe(res,x,crop.shape[1],crop.shape[0])
            count+=int(pair is not None)
            print(json.dumps(dict(frame=row["frame"],pts=row["pts"],pair=pair),allow_nan=False),file=f)
    print("paired",count,"of",len(rows))

if __name__=="__main__":
    main()
