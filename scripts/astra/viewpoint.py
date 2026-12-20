"""Person-specific registration, not temporal filtering of AU. Diagnostic outputs only."""
import json
from tracks import inputs,read,frames,cv,np,align,sha
from measure import load,torch
from compare import load_au
# Avoid lip/eyelid contours. Leave bridge points 168,6,197 out for validation.
ANCHORS=[33,133,362,263,127,356,234,454,10,151,195,5,98,327,116,345]
def matrix(p,targets):
    x=p[ANCHORS,:2].astype(float)
    x0=x.mean(0)
    y0=targets.mean(0)
    # Fit affine from current visible landmarks, track foreshortening with bounded stretch.
    m=np.linalg.lstsq(x-x0,targets-y0,rcond=None)[0].T
    sv=np.linalg.svd(m,compute_uv=False)
    if np.linalg.det(m)<=0 or sv[1]<=0 or sv[0]>1.45*sv[1]:
        return None
    b=y0-m@x0
    err=float(np.percentile(np.linalg.norm(x@m.T+b-targets,axis=1),90))
    if err>27:return None
    return np.c_[m,b],err

def get_template(video,rows,lm):
    refs=[]
    for r,img in frames(video,rows):
        if r.get("yaw") is None or abs(r["yaw"])>10 or abs(r["pitch"])>18: continue
        p=lm[r["frame"]-rows[0]["frame"]]
        a=align(img,p,"ls5")
        if a is not None:
            m=a[1]
            refs.append(p[ANCHORS,:2]@m[:,:2].T+m[:,2])
        if len(refs)==24:return np.median(refs,axis=0),r["frame"]
    raise ValueError("insufficient calibration")

def run(video,rows,lm,out,model,old,tag):
    template,last=get_template(video,rows,lm)
    print(tag,"calibration ends",last,sha(video))
    batch=[]
    pending=[]
    with (out/(tag+"_profile.jsonl")).open("x") as f:
        def flush():
            if batch:
                x=torch.from_numpy(np.stack([p[0] for p in batch])).float()/255
                x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
                with torch.inference_mode():
                    pred=model(x.permute(0,3,1,2)).numpy()
                if not np.isfinite(pred).all(): raise ValueError("non-finite AU")
                for (_,slot,key),v in zip(batch,pred):slot[key]=v.tolist()
            for r in pending:print(json.dumps(r,allow_nan=False),file=f)
            f.flush()
            pending.clear()
            batch.clear()
        for i,(r,img) in enumerate(frames(video,rows)):
            p=lm[i]
            rec=dict(frame=r["frame"],t=r["pts"],yaw=r.get("yaw"),pitch=r.get("pitch"),calibration=r["frame"]<=last)
            pending.append(rec)
            if not np.isfinite(p).all() or r.get("yaw") is None:continue
            eye=min(np.linalg.norm(p[a,:2]-p[b,:2]) for a,b in [(33,133),(362,263)])
            rec["min_eye_px"]=float(eye)
            fit=matrix(p,template)
            if fit and eye>=8:
                m,rec["residual"]=fit
                rec["m"]=m.tolist()
                rec["bridge"]=(p[[6,168,197],:2]@m[:,:2].T+m[:,2]).mean(0).tolist()
                rgb=cv.cvtColor(cv.warpAffine(img,m,(224,224),borderMode=cv.BORDER_REPLICATE),cv.COLOR_BGR2RGB)
                batch.append((rgb,rec,"new"))
                if abs(r["yaw"])>25 or i%10==0:
                    batch.append((rgb[:,::-1],rec,"mirror"))
            a=align(img,p,"ls5")
            if a:
                m=a[1]
                rec["old_bridge"]=(p[[6,168,197],:2]@m[:,:2].T+m[:,2]).mean(0).tolist()
                z=(old[i].get("ls5") or old[i].get("probe_ls5")) if old else None
                if z:rec["old"]=z["raw"]
                else:batch.append((a[0],rec,"old"))
            if len(batch)>=16:flush()
            if i%250==0:print(tag,i)
        flush()
    print(tag,sha(out/(tag+"_profile.jsonl")))

def main():
    video,root,out,rows,lm=inputs()
    cv.setNumThreads(1)
    torch.set_num_threads(4)
    model=load(out/"weights/libreface")
    track=read(root/"face/observations.jsonl")
    for x,y in zip(rows,track,strict=True):
        assert x["frame"]==y["frame"] and x["person_id"]==y["person_id"]
    run(video,track,lm,out,model,load_au(root,out,rows,"ls5"),"program")
    run(out/"holdout.mp4",read(out/"external.jsonl"),np.load(out/"external.npy",mmap_mode="r"),out,model,None,"intel")

if __name__=="__main__":
    main()
