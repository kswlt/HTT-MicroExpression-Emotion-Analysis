"""Independent YuNet five-point visual crops, only on prior verified Huang frames."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("face_table",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.video.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!="a257db85434baec89de427d61365c748badbb16eb82f0d1dc14aac4400f438d1":
            raise ValueError("Source asset does not match reviewed video")
    base=json.loads(a.face_table.read_text())
    w,h=696,392
    cv2.setNumThreads(2)
    detector=cv2.FaceDetectorYN.create(str(a.weights),"",(w,h),.87,.3,300)
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise ValueError("source decode could not start")
    outputs={}
    try:
        for n in range(len(base)):
            if not cap.grab():
                raise ValueError("source ended before expected frame")
            if not base[str(n)]["subject_verified"]:
                continue
            ok,frame=cap.retrieve()
            if not ok or frame.shape[:2]!=(1080,1920):
                raise ValueError("invalid source decode result")
            roi=frame[24:808,504:1896]
            _,f=detector.detect(cv2.resize(roi,(w,h),interpolation=cv2.INTER_AREA))
            if f is None:
                continue
            faces=[r for r in f if np.isfinite(r).all()
                   and r[2]>=27 and .28*w<=r[0]+r[2]/2<=.69*w and .08*h<=r[1]+r[3]/2<=.55*h]
            if len(faces)!=1:
                continue
            face=faces[0]
            eye=face[4:8].reshape((2,2))
            lip=face[10:14].reshape((2,2))
            eye_dx=abs(float(eye[0,0]-eye[1,0]))
            lip_dx=abs(float(lip[0,0]-lip[1,0]))
            vertical=float(lip[:,1].mean()-eye[:,1].mean())
            if eye_dx<9 or lip_dx<6 or vertical<8 or vertical>face[3]*.75:
                continue
            def crop(points,padx,pady):
                x0,y0=points.min(0)
                x1,y1=points.max(0)
                return [int(max(0,math.floor((x0-padx)*2))),int(max(0,math.floor((y0-pady)*2))),
                        int(min(1392,math.ceil((x1+padx)*2))),int(min(784,math.ceil((y1+pady)*2)))]
            eyes=crop(eye,max(5,.24*eye_dx),max(3,.20*eye_dx))
            mouth=crop(lip,max(4,.24*lip_dx),max(4,.20*lip_dx))
            if eyes[1]>=mouth[1] or min(eyes[2]-eyes[0],mouth[2]-mouth[0])<10:
                continue
            outputs[n]={"source_frame":n,"pts_sec":base[str(n)]["pts_sec"],
                        "eye":eyes,"mouth":mouth,"scope":"independent_yunet_five_point_region_crop",
                        "confidence":round(float(face[-1]),6)}
    finally:
        cap.release()
    a.out.write_text(json.dumps(outputs,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
    print(json.dumps({"measured_crop_frames":len(outputs),"weight_sha256":hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                      "coordinates":"absolute pixel half-open within source ROI 1392x784"}))

if __name__=="__main__":
    main()
