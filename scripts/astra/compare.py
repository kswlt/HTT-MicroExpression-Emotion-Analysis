"""Paired tests only. No accuracy estimate without annotations."""
import json
from itertools import groupby
from tracks import inputs,read,sha,save,np,au

def load_au(root,out,rows,stem):
    meta=json.loads((out/(stem+"_meta.json")).read_text())
    data=out/(stem+".jsonl")
    if (meta["features"]!=sha(root/"stage1/features.jsonl") or meta["data"]!=sha(data)
        or meta["model"]!=au.WEIGHT_SHA256 or meta["source"]!=json.loads((root/"source.json").read_text())["sha256"]):
        raise ValueError("stale AU")
    a=read(data)
    for r,x in zip(rows,a,strict=True):
        if any(r[k]!=x[k] for k in ("frame","person_id","version","pts")):
            raise ValueError("misaligned AU")
    return a

def compare(root,out,rows,lm):
    a=load_au(root,out,rows,"au")
    b=load_au(root,out,rows,"ls5")
    names=["legacy","rigid","ls5"]
    modes={k:[x[k] for x in (b if k=="ls5" else a)] for k in names}
    report={}
    for k,track in modes.items():
        gaps=[list(g) for bad,g in groupby(range(len(a)),lambda i:track[i] is None) if bad]
        report[k]=dict(valid=sum(x is not None for x in track),gaps=len(gaps),
            longest=[[a[g[0]]["pts"],a[g[-1]]["pts"],len(g)] for g in sorted(gaps,key=len,reverse=True)[:4]])
    for group in [names,["legacy","ls5"]]:
        good=[i for i in range(1,len(a)) if all(modes[k][j] for k in group for j in (i-1,i))]
        pair=report["+".join(group)]={"pairs":len(good)}
        for k in group:
            def anchors(i):
                m=np.array(modes[k][i]["transform"])
                return lm[rows[i]["landmark_index"],[168,6,197],:2]@m[:,:2].T+m[:,2]
            dist=[np.linalg.norm(anchors(i)-anchors(i-1),axis=1).mean() for i in good]
            values=np.array([list(x["intensity"].values()) if x else [np.nan]*12 for x in modes[k]])
            delta=np.abs(np.diff(values,axis=0)[np.array(good)-1]).mean(axis=1)
            def corr(index,key):
                return round(float(np.corrcoef(values[good,index],[rows[i]["actions"][key] for i in good])[0,1]),4)
            pair[k]=dict(bridge_px_p50_p95_p99=np.percentile(dist,[50,95,99]).round(4).tolist(),
                mean_abs_AU_delta_p50_p95_p99=np.percentile(delta,[50,95,99]).round(4).tolist(),
                AU12_smile_r=corr(6,"smile"),AU25_jaw_r=corr(10,"jaw"),
                AU12_p99=float(np.percentile(values[good,6],99)),AU25_p99=float(np.percentile(values[good,10],99)))
    return report

if __name__=="__main__":
    _,root,out,rows,lm=inputs()
    result=compare(root,out,rows,lm)
    print(result)
    save(out/"paired.json",result)
