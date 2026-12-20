"""Recover visible lip dynamics, never FACS values. Replicate detection on a mirrored video ROI."""
import json,sys
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision
from tracks import inputs,read,cv,np,frames,sha,save

def aperture(p):
    # Project onto the lip normal. Divide by the vertical nose-to-chin scale, not foreshortened mouth width.
    u=p[291,:2]-p[61,:2]
    v=np.array([-u[1],u[0]])/np.linalg.norm(u)
    h=abs((p[152,:2]-p[1,:2])@v)
    if np.linalg.norm(u)<16 or h<25:return None
    return float(np.median([abs((p[i,:2]-p[j,:2])@v) for i,j in [(13,14),(82,87),(312,317)]])/h)

def main():
    video,root,out,rows,lm=inputs()
    task=Path(sys.argv[4])
    assert sha(task)==json.loads((root/"face/manifest.json").read_text())["inputs"]["params"]["model"]
    au=read(out/"ls5.jsonl")
    roi=json.loads((root/"face/manifest.json").read_text())["inputs"]["params"]["roi"]
    settings=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),num_faces=2)
    values=[]
    with vision.FaceLandmarker.create_from_options(settings) as detector:
        for i,(r,img) in enumerate(frames(video,rows)):
            if au[i]["frame"]!=r["frame"] or au[i]["person_id"]!=r["person_id"]: raise ValueError("identity")
            if au[i]["ls5"] and i%10:continue
            p=lm[i]
            x,y,w,h=np.rint(np.array(roi)*np.tile(img.shape[1::-1],2)).astype(int)
            rec=dict(frame=r["frame"],t=r["pts"],valid_AU=bool(au[i]["ls5"]),original=None,mirror=None,role="visual_geometry_only")
            values.append(rec)
            if not np.isfinite(p).all():continue
            rec["original"]=aperture(p)
            z=np.ascontiguousarray(img[y:h,x:w][:,::-1,::-1])
            res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=z))
            if len(res.face_landmarks)!=1:continue
            q=np.array([(w-1-a.x*(w-x),y+a.y*(h-y)) for a in res.face_landmarks[0]])
            if np.linalg.norm(p[1,:2]-q[1])>.1*np.ptp(p[:,1]):continue
            rec["mirror"]=aperture(q)
    save(out/"aperture.json",values)
    for name,g in [("sampled",lambda r:r["valid_AU"]),("gap",lambda r:not r["valid_AU"]),("long",lambda r:813.04<=r["t"]<=814.24)]:
        group=[r for r in values if g(r)]
        x=np.array([[r["original"],r["mirror"]] for r in group if r["mirror"] is not None and r["original"] is not None])
        print(name,len(group),len(x))
        if len(x)>1:print("agreement",np.corrcoef(x.T)[0,1],"p95",np.percentile(abs(x[:,0]-x[:,1]),95))
    print("aperture",sha(out/"aperture.json"))
if __name__=="__main__":
    main()
