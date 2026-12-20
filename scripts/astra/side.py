"""Measure pose sensitivity on non-interpolated views. No transfer of thresholds to production."""
from tracks import inputs,read,np,save,sha

def study(group):
    if len(group)<4:return dict(n=len(group))
    v=np.clip(5*np.asarray([s["raw"] for s in group]),0,5)
    def corr(a,b):
        if min(np.std(a),np.std(b))<1e-6:return None
        return round(float(np.corrcoef(a,b)[0,1]),3)
    return dict(n=len(group),AU25_gap_r=corr(v[:,0,10],[x["gap"] for x in group]),
        AU25_abs_yaw_r=corr(v[:,0,10],[abs(x["yaw"]) for x in group]),
        AU12_corner_r=corr(v[:,0,6],[x["corner"] for x in group]),
        AU25_mirror_p95=float(np.percentile(abs(v[:,0,10]-v[:,1,10]),95)),
        AU25_resize_p95=float(np.percentile(abs(v[:,0,10]-v[:,2,10]),95)))

def main():
    _,_,out,_,_=inputs()
    report={}
    for name,of in (("program","source"),("intel","external")):
        data=read(out/(name+"_inner.jsonl"))
        other=read(out/("of3_"+of+".jsonl"))
        result=report[name]={}
        for label,predicate in [("control",lambda r:abs(r["yaw"])<=20),("profile",lambda r:abs(r["yaw"])>25),
                ("maximum_gap",lambda r:813.04<=r["t"]<=814.24)]:
            if label=="maximum_gap" and name!="program":continue
            g=[s for s in data if predicate(s)]
            a=study(g)
            vals=np.asarray([s["raw"] for s in other if predicate(s)])
            a.update(of_n=len(vals),of_all_zero=int((vals[:,0].max(1)==0).sum()),
                     of_pad_max_p95=float(np.percentile(np.max(abs(vals[:,1]-vals[:,0]),axis=1),95)))
            result[label]=a
            print(name,label,a)
        result["inputs"]=[sha(out/p) for p in [name+"_inner.jsonl","of3_"+of+".jsonl"]]
    save(out/"side.json",report)

if __name__=="__main__":
    main()
