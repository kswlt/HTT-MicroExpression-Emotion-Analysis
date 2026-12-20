from tracks import np,inputs,read,save,sha

def main():
    _,_,out,rows,_=inputs()
    stats=[]
    data=read(out/"dynamic.jsonl")
    for r in data:
        if r["missing"]:
            continue
        rr=[rows[i-rows[0]["frame"]] for i in r["frames"]]
        m=[s for _,s in r["macro"]]
        macro={k:round(float(np.mean([s[k] for s in m])),3) for k in m[0]} if m else {}
        rec=dict(t=r["start"],old=max(macro,key=macro.get) if macro else None,
                 macro_n=len(m),quality=round(min(a["quality"] for a in rr),3),
                 yaw_range=round(float(np.ptp([a["yaw"] for a in rr])),1),
                 voice=sum(bool(a["voice"]) for a in rr))
        for action in ("smile","jaw","blink"):
            rec[action]=round(max(a["actions"][action] for a in rr),3)
        for variant in ("live","frozen","reverse","mouth_fixed"):
            p=r[variant]["scores"]
            rec[variant]=r[variant]["top_class"]
            rec[variant+"_top"]=round(max(p.values()),4)
            rec[variant+"_tv"]=round(sum(abs(p[k]-r["live"]["scores"][k]) for k in p)/2,5)
        stats.append(rec)
        print(*(rec[k] for k in ("t","old","live","live_top","frozen","reverse","frozen_tv","reverse_tv","mouth_fixed_tv")))
    result=dict(data=sha(out/"dynamic.jsonl"),complete=len(stats),windows=stats)
    for v in ("frozen","reverse","mouth_fixed"):
        result[v]=dict(top_changed=sum(a["live"]!=a[v] for a in stats),
                       median_tv=float(np.median([a[v+"_tv"] for a in stats])))
        print(v,result[v])
    save(out/"ablation.json",result)

if __name__=="__main__":
    main()
