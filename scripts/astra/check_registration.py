from tracks import inputs,np,save,read,sha

def report(seq):
    seq=[r for r in seq if not r["calibration"]]
    result={}
    for label,lo,hi in [("frontal",0,25),("profile",25,35),("extreme",35,180)]:
        group=[i for i,r in enumerate(seq) if r["yaw"] is not None and lo<=abs(r["yaw"])<hi]
        pairs=[i for i in group if i and i-1 in group and all("old" in r and "new" in r for r in seq[i-1:i+1])]
        d=result[label]=dict(n=len(group),old=sum("old" in seq[i] for i in group),new=sum("new" in seq[i] for i in group),pairs=len(pairs))
        if not pairs:continue
        for k,key in [("old","old_bridge"),("new","bridge")]:
            delta=[np.linalg.norm(np.subtract(seq[i][key],seq[i-1][key])) for i in pairs]
            v=lambda i:np.clip(5*np.array(seq[i][k]),0,5)
            changes=[abs(v(i)-v(i-1)) for i in pairs]
            d[k+"_summary"]=dict(bridge_p95=float(np.percentile(delta,95)),
                delta_p95=float(np.percentile(np.mean(changes,axis=1),95)),
                AU12_25_p99=np.percentile([v(i)[[6,10]] for i in pairs],99,axis=0).tolist())
    return result

if __name__=="__main__":
    _,_,out,_,_=inputs()
    result={}
    for name in ("program","intel"):
        path=out/(name+"_profile.jsonl")
        result[name]=dict(data=sha(path),**report(read(path)))
        print(name,result[name])
    save(out/"registration.json",result)
