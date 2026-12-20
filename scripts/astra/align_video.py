"""Interframe tracking against an immutable frontal anchor. Accept no predicted points.
Evaluate translation-only registration independently from AU amplitude.
"""
from tracks import inputs,read,cv,np,frames,align,save

def run(video,rows,lm):
    ref=None
    last=None
    delta=[]
    mask=np.zeros((224,224),np.uint8)
    # Upper nose and lateral cheeks only. Avoid eyes and mouth.
    mask[98:139,48:176]=255
    mask[80:100,102:122]=255
    result=[]
    for i,(r,img) in enumerate(frames(video,rows)):
        if not r.get("valid") or abs(r["yaw"])>25 or abs(r["pitch"])>25:
            last=None
            continue
        p=lm[i]
        c=align(img,p,"ls5")
        if not c:
            last=None
            continue
        rgb,m,_=c
        gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        if ref is None:
            if abs(r["yaw"])>10:continue
            ref=gray
        try:
            score,w=cv.findTransformECC(ref,gray,np.eye(2,3,dtype=np.float32),cv.MOTION_TRANSLATION,
                       (cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,12,.0001),mask,3)
            shift=w[:,2]
        except cv.error:
            score=None
        if score is None or not np.isfinite(score) or np.linalg.norm(shift)>5:
            last=None
            continue
        pos=p[[6,168,197],:2].mean(0)@m[:,:2].T+m[:,2]
        state=np.stack([pos,pos-shift])
        if last is not None:
            delta.append(np.linalg.norm(state-last,axis=1))
        last=state
        result.append([r["frame"],score,*shift.tolist()])
    return dict(n=len(result),pairs=len(delta),p50_p95_p99=np.percentile(delta,[50,95,99],axis=0).tolist()),result

if __name__=="__main__":
    video,root,out,rows,lm=inputs()
    cv.setNumThreads(1)
    summary={}
    for tag,v,r,l in [("program",video,rows,lm),("intel",out/"holdout.mp4",read(out/"external.jsonl"),np.load(out/"external.npy"))]:
        summary[tag],transforms=run(v,r,l)
        print(tag,summary[tag])
        save(out/(tag+"_ecc.json"),transforms)
    save(out/"ecc.json",summary)
