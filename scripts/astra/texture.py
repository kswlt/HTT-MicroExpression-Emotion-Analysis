"""Independent forward/backward texture displacement between two real face anchors.
Never counts as a detected face, AU or distance in 3D. Single fixed camera only.
"""
from itertools import groupby
import sys
from tracks import inputs,frames,cv,np,save,read,sha

def track(imgs,face,upper=None):
    x,y,h,w=[face[k] for k in ("x","y","height","width")]
    mask=np.zeros_like(imgs[0])
    if upper is None:
        upper="--upper" in sys.argv
    dy,rx,ry=(.50,.47,.53) if upper else (.22,.42,.52)
    cv.ellipse(mask,(round(x),round(y-dy*h)),(round(rx*w),round(ry*h)),0,0,360,255,-1)
    pts=cv.goodFeaturesToTrack(imgs[0],100,.015,5,mask=mask)
    if pts is None or len(pts)<8:
        return [None]*len(imgs)
    pts=pts.reshape(-1,2)
    ref=pts.copy()
    data=[]
    for i,img in enumerate(imgs):
        if i:
            q,ok,_=cv.calcOpticalFlowPyrLK(imgs[i-1],img,pts,None)
            b,good,_=cv.calcOpticalFlowPyrLK(img,imgs[i-1],q,None)
            keep=(ok.ravel()==1)&(good.ravel()==1)&(np.linalg.norm(b-pts,axis=1)<1)
            pts,ref=q[keep],ref[keep]
        if len(pts)<8:
            break
        shift=pts-ref
        d=np.median(shift,axis=0)
        mad=float(np.median(np.linalg.norm(shift-d,axis=1)))
        data.append(dict(dx=float(d[0]),dy=float(d[1]),points=len(pts),mad=mad))
    return data+[None]*(len(imgs)-len(data))

def main():
    video,root,out,rows,_=inputs()
    cv.setNumThreads(2)
    peer=read(out/"peers.jsonl")
    for x,y in zip(rows,peer,strict=True):
        if x["frame"]!=y["frame"] or x["pts"]!=y["pts"]:raise ValueError("clock mismatch")
    intervals=[]
    for missing,g in groupby(range(len(rows)),lambda i:not peer[i]["pair"]):
        ids=list(g)
        if missing and 5<=len(ids)<=75 and ids[0]>0 and ids[-1]<len(rows)-1:
            intervals.append((ids[0]-1,ids[-1]+1,"gap"))
    # Same method on fully observed runs, to measure tracking disagreement.
    for a in range(0,len(rows)-50,50):
        if all(p["pair"] for p in peer[a:a+51]):
            intervals.append((a,a+50,"control"))
    all_data=[]
    for a,b,kind in intervals:
        imgs=[cv.cvtColor(img,cv.COLOR_BGR2GRAY) for r,img in frames(video,rows[a:b+1])]
        runs={}
        for seat in ("mid","right"):
            start,end=peer[a]["pair"][seat],peer[b]["pair"][seat]
            fwd=track(imgs,start)
            rev=track(imgs[::-1],end)[::-1]
            result=[]
            for k,(s,t) in enumerate(zip(fwd,rev)):
                row=dict(pts=rows[a+k]["pts"],forward=s,reverse=t)
                if s and t:
                    diff=np.array([start["x"]+s["dx"]-end["x"]-t["dx"],start["y"]+s["dy"]-end["y"]-t["dy"]])
                    row["disagreement"]=float(np.linalg.norm(diff)/start["height"])
                    if kind=="control":
                        gt=peer[a+k]["pair"][seat]
                        row["error"]=float(np.hypot(start["x"]+s["dx"]-gt["x"],start["y"]+s["dy"]-gt["y"])/start["height"])
                result.append(row)
            runs[seat]=result
        all_data.append(dict(start=rows[a]["pts"],end=rows[b]["pts"],kind=kind,**runs))
    for x in all_data:
        if x["kind"]=="gap":
            print(x["start"],x["end"],[(k, min((r["forward"]["dx"] for r in x[k] if r["forward"]),default=None),max((r["disagreement"] for r in x[k] if "disagreement" in r),default=None)) for k in ("mid","right")])
    valid=[r for x in all_data if x["kind"]=="control" for k in ("mid","right") for r in x[k] if "error" in r]
    if valid:
        print("control",len(valid),np.percentile([r["error"] for r in valid],[50,95]),np.percentile([r["disagreement"] for r in valid],[50,95]))
    save(out/("upper.json" if "--upper" in sys.argv else "texture.json"),dict(peers=sha(out/"peers.jsonl"),runs=all_data))

if __name__=="__main__":
    main()
