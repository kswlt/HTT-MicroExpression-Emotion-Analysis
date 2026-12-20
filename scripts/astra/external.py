"""Out-of-source test only. No training, calibration or tuning on this clip."""
from pathlib import Path
import sys,json
from tracks import sha,cv,np
from mediapipe.tasks.python import vision
import mediapipe as mp
from scipy.spatial.transform import Rotation

def main():
    out=Path(sys.argv[3])
    video=out/"holdout.mp4"
    if sha(video)!="64070cbf86fd1453fa392976bb51996c17c8627861f5e57510c296d87c89d92d":raise ValueError("external SHA")
    det=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=sys.argv[4]),
        num_faces=2,output_facial_transformation_matrixes=True,output_face_blendshapes=True)
    cap=cv.VideoCapture(str(video))
    track=[]
    assert cap.get(5)==12
    with vision.FaceLandmarker.create_from_options(det) as model,(out/"external.jsonl").open("x") as f:
        for i in range(1615):
            ok,img=cap.read()
            if not ok:raise IOError(i)
            res=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(img,cv.COLOR_BGR2RGB)))
            rec=dict(frame=i,pts=i/12,valid=False)
            pts=np.full((478,3),np.nan)
            if len(res.face_landmarks)==1 and res.facial_transformation_matrixes:
                pts=np.array([(p.x*768,p.y*432,p.z*768) for p in res.face_landmarks[0]])
                pitch,yaw,roll=Rotation.from_matrix(res.facial_transformation_matrixes[0][:3,:3]).as_euler("xyz",degrees=True)
                bs={k.category_name:k.score for k in res.face_blendshapes[0]}
                rec.update(valid=True,yaw=yaw,pitch=pitch,roll=roll,smile=(bs["mouthSmileLeft"]+bs["mouthSmileRight"])/2,jaw=bs["jawOpen"])
            track.append(pts)
            print(json.dumps(rec,allow_nan=False),file=f)
    with (out/"external.npy").open("xb") as f:
        np.save(f,np.stack(track))

if __name__=="__main__":
    main()
