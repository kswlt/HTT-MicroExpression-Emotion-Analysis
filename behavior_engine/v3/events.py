"""Hysteretic excursions with independent boundaries. No frame holds or identity joins."""
from collections import Counter
from itertools import groupby
import numpy as np
from scipy.signal import find_peaks
from .store import PID, lines, dump, write, check_links

# Minimum excursion, modality, minimum samples. Coefficients are not probabilities.
METRICS={
    "blink":(.38,"face",1),"smile":(.24,"face",2),"press":(.095,"face",2),
    "browDown":(.11,"face",2),"browUp":(.29,"face",3),"jaw":(.075,"face",2),
    "yaw":(10,"head",3),"pitch":(7,"head",3),"roll":(7,"head",3),
    "flow":(.24,"motion",2),"torso_lean_deg":(3.2,"body",2),
    "arm_span_ratio":(.38,"body",2),"hand_speed":(.65,"hand",2),
    "left_proximity":(.8,"hand",2),"right_proximity":(.8,"hand",2),
    "speech_pause":(.8,"audio",1)
}
ABS={"yaw","pitch","roll","arm_span_ratio","torso_lean_deg"}
ZERO={"hand_speed","left_proximity","right_proximity","speech_pause"}
ROUTINE={"blink","jaw","flow","speech_pause"}
PROXIMITY={"left_proximity","right_proximity"}


def event_role(metric,segment=None):
    """Face proximity is contextual geometry, not a person-to-person action label."""
    if segment and metric in {"blink","jaw","smile","press","browUp","browDown","flow"} and any(
            "hand_face_2d_projection" in z.get("reasons",[]) for z in segment):
        return "confounded"
    return "context" if metric in ROUTINE or metric in PROXIMITY else "candidate"


def value(r,k):
    if k.endswith("_proximity"):
        return {"overlap":2,"near":1,"far":0}.get(r["hands"].get(k.split("_")[0]))
    if k=="speech_pause":
        return int(not r["voice"]) if r["voice"] is not None else None
    return r.get(k,r["actions"].get(k,r["pose"].get(k)))


def robust(x):
    a=x[np.isfinite(x)]
    if not len(a):
        return dict(n=0,median=None,mad=None)
    median=float(np.median(a))
    return dict(n=len(a),median=median,mad=float(np.median(abs(a-median))))


def runs(score,high,low):
    """Yield maximal observed intervals with at least one high crossing."""
    i=0
    while i<len(score):
        if not score[i]>=low:
            i+=1
            continue
        j=i
        while j+1<len(score) and score[j+1]>=low:
            j+=1
        if np.max(score[i:j+1])>=high:
            yield i,j
        i=j+1


def detect(rows,fps):
    events=[]
    baselines={}
    for window,group in groupby(rows,key=lambda a:a["window"]):
        seq=list(group)
        for k,(limit,mod,min_count) in METRICS.items():
            xrows=[a for a in seq if a["body_sample"]] if mod in ("body","hand") else seq
            x=np.array([value(a,k) for a in xrows],float)
            if not np.isfinite(x).any():
                continue
            ok=np.array([a["person_speech"]!="possible_av_sync" and
                         (a["rotation"] or 0)<100 for a in xrows])
            clean=x[ok] if np.isfinite(x[ok]).sum()>=20 else x
            stats=robust(clean)
            stats["by_voice"]={str(v):robust(x[[a["voice"] is v for a in xrows]]) for v in (True,False)}
            stats["blocks"]=[]
            base=np.full(len(x),stats["median"])
            stride=round(30*fps) if mod not in ("body","hand") else 150
            for start in range(0,len(x),stride):
                subset=slice(start,start+stride)
                local=robust(x[subset][ok[subset]])
                stats["blocks"].append(dict(first=xrows[start]["frame"],**local))
                if local["n"]>=20:
                    base[subset]+=.5*np.clip(local["median"]-stats["median"],-limit*.6,limit*.6)
            if k in ZERO:
                base[:]=0
            if mod=="face" and k!="browUp":
                base=np.minimum(base,limit*.4)
            baselines[f"{window}.{k}"]=stats
            high=limit if k in ZERO else max(limit,min(3*stats["mad"],1.35*limit))
            signal=x-base
            if k in ABS:
                signal=abs(signal)
            if k=="blink":
                # Do not let a sustained smile join distinct lid closures.
                aperture=np.array([r["eye_ratio"] for r in xrows],float)
                signal[aperture>.16]=0
            for a,b in runs(signal,high,.48*high):
                duration=xrows[b]["pts"]-xrows[a]["pts"]+1/fps
                if b-a+1<min_count or (mod=="audio" and (a==0 or b==len(x)-1 or duration<.28)):
                    continue
                apex=a+int(np.argmax(signal[a:b+1]))
                r=xrows[apex]
                segment=xrows[a:b+1]
                cuts=[]
                if a==0 or not np.isfinite(x[a-1]):
                    cuts.append("left")
                if b==len(x)-1 or not np.isfinite(x[b+1]):
                    cuts.append("right")
                peaks=find_peaks(signal[a:b+1],height=high,prominence=high*.3)[0]
                label=event_role(k,segment)
                if k=="blink" and duration>.5 and abs(r["pitch"])<22 and r["actions"]["smile"]<.3:
                    label="candidate"
                if k=="flow" and any((z["rotation"] or 0)>60 for z in segment):
                    label="confounded"
                if k in ("press","browDown","browUp") and any(abs(z["yaw"] or 0)>25 or
                        (z["rotation"] or 0)>80 or z["actions"].get("blink",0)>.45 for z in segment):
                    label="confounded"
                if k=="press" and r["person_speech"]=="possible_av_sync":
                    label="confounded"
                if k in ("smile","press","browUp","browDown") and (abs(r["yaw"])>27 or abs(r["pitch"])>30):
                    label="confounded"
                person="global_audio" if mod=="audio" else PID
                peers=[z for z in seq[max(0,r["frame"]-seq[0]["frame"]-round(.4*fps)):
                                      r["frame"]-seq[0]["frame"]+round(.4*fps)+1] if z["peers"]]
                atom=dict(id=f"{person}.{k}.{r['frame']}",metric=k,modality=mod,person_id=person,
                          detector="v3.excursion."+k,version=r["version"],window=window,
                          peak=float(x[apex]),excursion=float(signal[apex]),baseline=float(base[apex]),
                          threshold=float(high),samples=b-a+1,complete=not cuts,truncation=cuts,
                          multi_peak=len(peaks)>1,role=label,voice=r["voice"],speaker=r["speaker"],
                          quality=min((z["quality"] for z in segment if z["quality"] is not None),default=None)
                          if mod!="audio" else None,
                          simultaneous_other_face=bool(peers),
                          interaction_cue=bool(k=="yaw" and r["yaw"]>10 and any(
                              other["nose_offset"]<-.1 for z in peers for other in z["peers"])))
                for name,j in (("onset",a),("apex",apex),("offset",b)):
                    atom[name]=xrows[j]["frame"]
                    atom[name+"_sec"]=xrows[j]["pts"]
                events.append(atom)
    events.sort(key=lambda e:(e["onset"],e["id"]))
    check_links(rows,events)
    if len(set(e["id"] for e in events))!=len(events):
        raise ValueError("duplicate event")
    return events,baselines


def cluster(atoms):
    groups=[]
    for (w,pid),items in groupby(sorted(atoms,key=lambda e:(e["window"],e["person_id"],e["onset"])),
                                 key=lambda e:(e["window"],e["person_id"])):
        active=None
        for e in items:
            if not active or e["onset_sec"]-active["end"]>.32 or e["offset_sec"]-active["start"]>5:
                active=dict(window=w,person_id=pid,start=e["onset_sec"],end=e["offset_sec"],
                            atoms=[],version=e["version"])
                groups.append(active)
            active["atoms"].append(e["id"])
            active["end"]=max(active["end"],e["offset_sec"])
    return sorted(groups,key=lambda g:g["start"])


def stage2(store):
    def run(d,version):
        rows=list(lines(store.root/"stage1/features.jsonl"))
        atoms,stats=detect(rows,store.fps)
        groups=cluster(atoms)
        dump(d/"atomic_events.jsonl",atoms)
        dump(d/"clusters.jsonl",groups)
        write(d/"baselines.json",stats)
        write(d/"summary.json",dict(atoms=len(atoms),clusters=len(groups),
              counts=Counter(e["metric"] for e in atoms),roles=Counter(e["role"] for e in atoms)))
    return store.stage("stage2",["stage1"],{},["behavior_engine/v3/events.py"],run)
