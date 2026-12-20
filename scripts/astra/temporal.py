"""Evidence sidecar for Stage2. Preserve every original atom and independent modality."""
from itertools import groupby
from scipy.signal import find_peaks
from tracks import inputs,read,save,np,sha
from compare import load_au

def check(r,s):
    if any(r[k]!=s[k] for k in ("person_id","frame","pts")):
        raise ValueError("track mismatch")

def wrist(p,h,side):
    check(p,h)
    keys=[side+"_"+k for k in ("ear","shoulder","elbow","wrist")]
    if not p["scale"] or p["scale"]<=0 or any(p["points"].get(k,[0]*4)[3]<.6 for k in keys):
        return None
    ear,shoulder,elbow,w=[np.array(p["points"][k][:2]) for k in keys]
    norm=p["scale"]
    hand=h["hands"].get(side)
    return dict(t=p["pts"],frame=p["frame"],above=float((shoulder[1]-w[1])/norm),
                elbow_rel=float((elbow[1]-shoulder[1])/norm),
                ear_d=float(np.linalg.norm(ear-w)/norm),
                hand=hand["wrist_error"] if hand else None)

def lifts(poses,hands):
    result=[]
    for side in ("left","right"):
        seq=[wrist(p,h,side) for p,h in zip(poses,hands,strict=True)]
        for above,idx in groupby(range(len(seq)),lambda i:bool(seq[i] and seq[i]["above"]>0)):
            if not above:
                continue
            idx=list(idx)
            if len(idx)<2:
                continue
            a,b=idx[0],idx[-1]
            run=seq[a:b+1]
            peak=min(run,key=lambda s:s["ear_d"])
            support=[s["t"] for s in run if s["hand"] is not None]
            before=seq[a-1] if a else None
            after=seq[b+1] if b+1<len(seq) else None
            result.append(dict(id=f'{poses[a]["person_id"]}.{side}.lift.{peak["frame"]}',
                side=side,start=run[0]["t"],apex=peak["t"],end=run[-1]["t"],observed=run,
                hand_support=support,previous=before,following=after,
                complete=bool(before and after),elbow_up=round(run[0]["elbow_rel"]-peak["elbow_rel"],3)))
    return result

def spots(rows,au,flow):
    # Search short bilateral closure and mouth-shape peaks without filtering the raw track.
    found=[]
    for x,y,z in zip(rows,au,flow,strict=True):
        check(x,y)
        check(x,z)
    for key,channel in [("blink",None),("smile","AU12"),("jaw","AU25")]:
        raw=np.array([r["actions"].get(key) if r["valid"] else None for r in rows],float)
        x=np.where(np.isfinite(raw),raw,-np.inf)
        # Reuse the baseline detector's high excursions as lower bounds.
        peaks,props=find_peaks(x,prominence={"blink":.38,"smile":.24,"jaw":.075}[key],wlen=25)
        for i,l,r in zip(peaks,props["left_bases"],props["right_bases"]):
            if not np.isfinite(raw[l:r+1]).all():
                continue
            level=max(x[l],x[r])+.5*(x[i]-max(x[l],x[r]))
            a=b=i
            while a>l and x[a-1]>=level: a-=1
            while b<r and x[b+1]>=level: b+=1
            if b-a+1>12: continue
            seg=slice(a-1,b+2)
            region="eye" if key=="blink" else "mouth"
            conf=[]
            if any(v["ls5"] is None for v in au[seg]): conf.append("AU_gap")
            if any(not v["usable"] for v in flow[seg]): conf.append("flow_gap")
            if any((v.get("angular_speed") or 0)>60 for v in flow[seg]): conf.append("head_motion")
            if key!="blink" and any(z["person_speech"]=="possible_av_sync" for z in rows[seg]):
                conf.append("av_cue")
            if key=="blink":
                aperture=[z["eye_ratio"] for z in rows[seg]]
                change=None if None in aperture else min(aperture[0],aperture[-1])-rows[i]["eye_ratio"]
            elif "AU_gap" not in conf:
                intens=[z["ls5"]["intensity"][channel] for z in au[seg]]
                change=intens[i-a+1]-max(intens[0],intens[-1])
            else: change=None
            local=None
            if "flow_gap" not in conf:
                def contrast(v):
                    areas=v["regions"]
                    active=[m["mean"] for k,m in areas.items() if k.startswith(region)]
                    rest=[m["mean"] for k,m in areas.items() if not k.startswith(region)]
                    return float(np.mean(active)-np.median(rest))
                local=max(map(contrast,flow[seg]))
            convergent=bool(not conf and change is not None and change>0 and local is not None and local>0)
            found.append(dict(id=f'{rows[i]["person_id"]}.{key}.{rows[i]["frame"]}',key=key,
                start=rows[a]["pts"],apex=rows[i]["pts"],end=rows[b]["pts"],frames=int(b-a+1),
                contrast=local,independent_delta=change,confounds=conf,convergent=convergent))
    return sorted(found,key=lambda x:x["start"])

def main():
    _,root,out,rows,_=inputs()
    poses,hands=[read(root/("body/"+s+".jsonl")) for s in ("pose","hands")]
    for p,h,r in zip(poses,hands,[r for r in rows if r["body_sample"]],strict=True):
        check(p,r)
        check(h,r)
    if any(q["frame"]-p["frame"]!=5 for p,q in zip(poses,poses[1:])):
        raise ValueError("requires contiguous 5 Hz on a single shot")
    au=load_au(root,out,rows,"ls5")
    arms=lifts(poses,hands)
    peaks=spots(rows,au,read(root/"motion/flow.jsonl"))
    old=read(root/"stage2/atomic_events.jsonl")
    summary={}
    for k in ("blink","jaw","smile"):
        prev=[r for r in old if r["metric"]==k]
        new=[r for r in peaks if r["key"]==k]
        summary[k]=dict(old=len(prev),short=len(new),convergent=sum(r["convergent"] for r in new),
            outside_old=[x["apex"] for x in new if not any(y["onset_sec"]<=x["apex"]<=y["offset_sec"] for y in prev)])
    print(summary,[(x["id"],x["apex"],len(x["hand_support"])) for x in arms])
    save(out/"temporal.json",dict(track=sha(out/"ls5.jsonl"),summary=summary,lifts=arms,spots=peaks))

if __name__=="__main__":
    main()
