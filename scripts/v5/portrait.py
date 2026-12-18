"""Shot-local action evidence. No fitted affect probabilities or FER supervision."""
import json
import numpy as np
from .config import ROOT,load_all,out_dir
from .data import V5Data
from .baseline import build_baseline
from .temporal import detect_actions

def config():
    c=load_all()
    p=c["portrait"]=json.loads((ROOT/"configs/v5/portrait.json").read_text(encoding="utf8"))
    c["analysis"].update(output_dir=p["output"],publish_dir=p["publish"],mix_path=p["output"]+"/mix.wav")
    c["analysis"]["fer_csv"]=p["output"]+"/hse.csv"
    c["rendering"].update(action_mode=p["panel"],preset="fast",video_name="李艺彤_闭眼之后_V54.mp4")
    c["thresholds"]["quality"]["max_abs_yaw"]=p["max_yaw"]
    return c

def prepare(c):
    out_dir(c).mkdir(exist_ok=True,parents=True)
    d=V5Data(c)
    d.valid=d.qok.copy() & np.isfinite(d.xyz).all(axis=(1,2)) & (d.shot>=0)
    for k in "blink ear press browDown smile jaw lipGap squint asym pitch yaw".split():
        d.valid &= np.isfinite(d.a[k])
    d.qok=d.valid.copy()
    b=build_baseline(d,c)
    st=b["states"]["stable_neutral"]
    if st["fallback"] or st["frames_n"]<c["portrait"]["min_samples"]:
        raise ValueError("Not enough clean reference frames")
    for key in ("blink","smile"):
        stats=st["stats"][key]
        spec=c["thresholds"][key]
        spec["onset"]=max(spec["onset"],stats["p90"],stats["median"]+3*stats["scale"])
    return d,b

def curvature(x):
    # Signed lip centre height below mouth-corner line / mouth width, roll invariant.
    v=x[:,291,:2]-x[:,61,:2]
    w=(x[:,13,:2]+x[:,14,:2]-x[:,61,:2]-x[:,291,:2])/2
    return (v[:,0]*w[:,1]-v[:,1]*w[:,0])/np.maximum((v*v).sum(1),1e-6)

def sustained(x,n=3):
    return len(x)>=n and bool(np.any(np.convolve(np.asarray(x,int),np.ones(n),"valid")>=n))

def classify(v,p):
    if not v["curved"] or v["lift"]<0.18:
        return "口型变化",None
    if v["speaking"]:
        return "带笑说话" if v["lift"]>=.30 else "说话口型",None
    if v["open"] and v["lift"]>=p["strong_lift"]:
        return "笑开了",None
    if v["closed_lips"] and v["pressed"] and v["lift"]>=.25:
        if v["decay"]:
            return "笑意收住",None
        if v["continuous"] and v["delayed"] and v["brow"] and v["steady"] and v["rise"]:
            return "复杂笑意","略带苦笑感" if v["question"] else None
        return "抿唇带笑",None
    if v["closed_lips"] and v["lift"]>=.25:
        return "闭唇微笑",None
    return "轻微笑意",None

def measure(d,b,c):
    t=detect_actions(d,b,c)
    p=c["portrait"]; a=d.a; fps=d.fps
    curve=curvature(d.xyz)
    stats=b["states"]["stable_neutral"]["stats"]
    def z(k,x): return (x-stats[k]["median"])/stats[k]["scale"]
    # Require both the eyelid coefficient and small eye aperture.
    blinks=[x for x in t["blinks"] if x["ear_min"] < min(.20,stats["ear"]["median"]*.60)]
    results=[]
    for x in t["smiles"]:
        s,h,e=x["start"],x["apex"],x["end"]
        lo=s
        while lo>0 and s-lo<fps and d.qok[lo-1] and d.shot[lo-1]==d.shot[s]:lo-=1
        hi=e
        while hi+1<d.n and hi-e<.35*fps and d.qok[hi+1] and d.shot[hi+1]==d.shot[e]:hi+=1
        eye=next((u for u in blinks if lo<=u["start"]<=s<=u["end"] and u["shot"]==x["shot"]),None)
        if eye and eye["start"]==lo: eye=None # first visible frame is censored
        lead=(s-eye["start"])/fps if eye else None
        start=eye["start"] if eye else max(lo,s-8)
        span=slice(start,h+1)
        near=slice(max(s,h-2),min(h+3,e+1))
        post=slice(h,hi+1)
        ctx=[u for u in c["analysis"]["known_dialogue"] if u["start"]<=h/fps<=u["end"]]
        q=[u for u in c["analysis"]["known_questions"] if u["start"]<=s/fps<=u["end"]+1 and (not eye or eye["start"]/fps>=u["start"])]
        gap=float(np.median(a["lipGap"][near]))
        curve_peak=float(np.median(curve[near]))
        press=z("press",a["press"][span])
        brow=z("browDown",a["browDown"][span])
        high=press>=p["press_z"]
        before=press[:s-start]
        after=z("press",a["press"][post])
        v=dict(continuous=e-s+1>=6 and (e+1>=d.n or d.shot[e+1]!=x["shot"] or d.qok[e+1]),lift=x["peak"],curved=curve_peak>=p["min_curve"],
            speaking=any(u["speaker"]==c["analysis"]["target"] for u in ctx),
            question=bool(q),closed_lips=gap<p["gap_closed"],open=gap>p["gap_open"],
            delayed=lead is not None and lead>=p["min_lag"],
            pressed=sustained(high) or sustained(after>=p["press_z"]),
            brow=sustained(brow>=p["brow_z"]),
            steady=np.ptp(a["yaw"][span])<10 and np.ptp(a["pitch"][span])<8,
            rise=curve_peak-float(np.median(curve[start:start+min(3,h-start+1)]))>.012,
            decay=sustained((a["smile"][post]<.45*x["peak"]) & (after>=p["press_z"])))
        label,reading=classify(v,p)
        onset=None
        if len(before)>=3:
            hits=np.flatnonzero(np.convolve((before>=p["press_z"]).astype(int),np.ones(3),"valid")==3)
            if len(hits):onset=int(start+hits[0])
        first=slice(start,min(start+6,s))
        last=slice(max(start,s-6),s)
        change=None
        if s-start>=12:
            change=[float(np.median(a["press"][ix])) for ix in (first,last)]
        prior=None
        ask=round(q[-1]["start"]*fps) if q else None
        if eye and ask is not None and 0<=ask<=start-6 and d.qok[ask:start].all() and np.all(d.shot[ask:start]==x["shot"]):
            prior=float(np.median(a["press"][ask:ask+6]))
        # An observed smile pattern alone cannot select a social interpretation.
        replies=[u for u in c["analysis"]["known_dialogue"] if u["speaker"]==c["analysis"]["target"]
                 and u["kind"]=="self_description" and 0<=u["start"]-h/fps<=6]
        readings=[]
        if reading:
            readings.append(dict(label="苦笑感",basis="闭唇上提、先合眼、压唇与眉部变化",level="外观候选"))
            if q and replies and "面露难色" in replies[0]["text"]:
                readings.append(dict(label="尴尬",basis=[q[-1]["id"],replies[0]["id"]],level="语境候选"))
                follow=next((u for u in c["analysis"]["known_dialogue"] if u["speaker"]==c["analysis"]["target"]
                             and 0<=u["start"]-replies[0]["end"]<2 and "不想总是提" in u["text"]),None)
                if follow:readings.append(dict(label="无奈",basis=[replies[0]["id"],follow["id"]],level="语境候选"))
        results.append(dict(readings=readings,press_prior=prior,press_windows=change,id=x["id"],shot=x["shot"],start=s,apex=h,end=e,
            left_limited=s==lo,right_limited=e==hi,eye_start=eye["start"] if eye else None,
            lag_frames=s-eye["start"] if eye else None,press_start=onset,
            gap=gap,curve=curve_peak,press_max=float(np.max(a["press"][post])),
            brow_max=float(np.max(a["browDown"][span])),support={k:bool(y) if k!="lift" else y for k,y in v.items()},
            label=label,reading=reading,context=[u["id"] for u in ctx+q],
            interpretation_source="editorial_candidate" if reading else None,alternative="接话或自然闭唇，无法确定动机" if reading else None))
    return dict(smiles=results,eyes=blinks,thresholds=c["thresholds"])

if __name__=="__main__":
    c=config();d,b=prepare(c);r=measure(d,b,c)
    for x in r["smiles"]: print(x["start"],x["apex"],x["end"],x["label"],x["reading"],x["lag_frames"],x["press_start"],[k for k,v in x["support"].items() if v])
    print([(x["start"],x["end"]) for x in r["eyes"]])
