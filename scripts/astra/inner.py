"""Profile stress test. Project only real pixels. No reclassification of missing data."""
import json
from tracks import inputs,read,frames,cv,np,sha
from measure import load,torch

def planar(p):
    xy=p[:,:2]
    source=np.array([xy[[33,133]].mean(0),xy[[362,263]].mean(0),xy[61],xy[291]])
    target=np.array([[38.3,51.7],[73.5,51.5],[41.5,92.4],[70.7,92.2]])*(256/112)-16
    design=np.c_[source,np.ones(4)]
    m=np.linalg.lstsq(design,target,rcond=None)[0].T
    err=float(np.linalg.norm(design@m.T-target,axis=1).max())
    sv=np.linalg.svd(m[:,:2],compute_uv=False)
    if np.linalg.det(m[:,:2])<=0 or sv[0]>1.45*sv[1] or err>27:return None
    return m,err

def main():
    video,root,out,rows,lm=inputs()
    torch.set_num_threads(3)
    cv.setNumThreads(1)
    model=load(out/"weights/libreface")
    for name,vid,track,points in [("program",video,read(root/"face/observations.jsonl"),lm),
                 ("intel",out/"holdout.mp4",read(out/"external.jsonl"),np.load(out/"external.npy",mmap_mode="r"))]:
        with (out/(name+"_inner.jsonl")).open("x") as f:
            for i,(r,img) in enumerate(frames(vid,track)):
                # All side views, deterministic frontal controls and local transition neighbourhoods
                if r.get("yaw") is None or (abs(r["yaw"])<=20 and i%10):continue
                p=points[i]
                if not np.isfinite(p).all():continue
                fit=planar(p)
                if not fit:continue
                m,err=fit
                q=p[:,:2]@m[:,:2].T+m[:,2]
                eye=min(np.linalg.norm(p[a,:2]-p[b,:2]) for a,b in [(33,133),(362,263)])
                if eye<8:continue
                crop=cv.warpAffine(img,m,(224,224),borderMode=cv.BORDER_REPLICATE)[:,:,::-1]
                aug=np.stack([crop,crop[:,::-1],cv.resize(cv.resize(crop,(168,168),interpolation=cv.INTER_AREA),(224,224))])
                x=torch.from_numpy(aug).float()/255
                x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
                with torch.inference_mode():v=model(x.permute(0,3,1,2)).numpy()
                info=dict(t=r["pts"],frame=r["frame"],yaw=r["yaw"],pitch=r["pitch"],min_eye=float(eye),
                    residual=err,m=m.tolist(),raw=v.tolist(),gap=float(np.linalg.norm(q[13]-q[14])),
                    corner=float(q[[13,14],1].mean()-q[[61,291],1].mean()),role="diagnostic_only")
                print(json.dumps(info,allow_nan=False),file=f,flush=True)
        print(name,sha(out/(name+"_inner.jsonl")))

if __name__=="__main__":
    main()
