"""Join on the original clock once. All consumers read this table."""
import numpy as np
from .store import PID, lines, dump, measured, write


def indexed(store,path):
    result={}
    for row in lines(store.root/path):
        i=row["frame"]
        if i in result or row.get("person_id",PID)!=PID or row["pts"]!=store.pts[i]:
            raise ValueError("ambiguous observation "+path)
        result[i]=row
    return result


def speaker_cues(rows,fps):
    # Never interpret a lip movement alone as speech. Correlation is only a review cue.
    for j,r in enumerate(rows):
        if not r["voice"] or not r["valid"]:
            continue
        near=rows[max(0,j-round(.8*fps)):j+round(.8*fps)+1]
        use=[a for a in near if a["window"]==r["window"] and a["valid"] and a["rms_db"] is not None]
        if len(use)<fps:
            continue
        mouth=np.array([a["actions"]["jaw"] for a in use])
        level=np.array([a["rms_db"] for a in use])
        if mouth.std()>.025 and level.std()>2:
            r["lip_energy_corr"]=round(float(np.corrcoef(mouth,level)[0,1]),3)
            if r["lip_energy_corr"]>=.45:
                r["person_speech"]="possible_av_sync"


def face_quality_gate(face_observation,hand_projection):
    """Keep face validity tied to its own detector; record hand projection separately."""
    valid=measured(face_observation)
    reasons=list(face_observation.get("reason") or [])
    if hand_projection:
        reasons.append("hand_face_2d_projection")
    return valid,reasons


def eye_ratio(lm):
    def distance(a,b):
        return float(np.linalg.norm(lm[a,:2]-lm[b,:2]))
    return .5*(distance(159,145)/max(1,distance(33,133))+
               distance(386,374)/max(1,distance(263,362)))


def features(store):
    def run(d,version):
        pose=indexed(store,"body/pose.jsonl")
        hands=indexed(store,"body/hands.jsonl")
        macro=indexed(store,"macro/predictions.jsonl")
        peers=indexed(store,"peers/context.jsonl")
        lm=np.load(store.root/"face/points.npy",mmap_mode="r")
        rows=[]
        for f,m,a in zip(lines(store.root/"face/observations.jsonl"),lines(store.root/"motion/flow.jsonl"),
                         lines(store.root/"audio/frames.jsonl"),strict=True):
            i=f["frame"]
            if any(x["frame"]!=i or x["person_id"]!=PID or x["pts"]!=store.pts[i] for x in (m,a,f)):
                raise ValueError("invalid identity or clock")
            h=hands.get(i,{}).get("hands",{})
            overlap=any(v["proximity"]=="overlap" for v in h.values())
            valid,reasons=face_quality_gate(f,overlap)
            speed=[v["speed"] for v in h.values() if v["speed"] is not None]
            movement=m["normalized_per_sec"] if valid and m["usable"] else None
            p=pose.get(i,{}).get("pose",{})
            frame=dict(frame=i,pts=f["pts"],person_id=PID,version=version,window=f["window"],
                       landmark_index=f["landmark_index"],state=f["state"],valid=valid,face_valid=valid,
                       reasons=reasons,quality=f["quality"],box=f["box"],
                       actions=f["actions"] if valid else {},yaw=f.get("yaw") if valid else None,
                       pitch=f.get("pitch") if valid else None,roll=f.get("roll") if valid else None,
                       flow=movement,flow_reason=m["reason"],rotation=m.get("angular_speed"),
                       macro=macro[i]["probabilities"] if i in macro and valid else None,
                       body_sample=i in pose,pose=p,
                       pose_quality_flags=pose.get(i,{}).get("pose_quality_flags",[]),
                       hand_speed=max(speed) if speed else None,
                       hands={k:v["proximity"] for k,v in h.items()},peers=peers.get(i,{}).get("others"),
                       voice=a["global_voice"],rms_db=a["rms_db"],speaker=a["speaker"],
                       person_speech=a["person_speech"],segment=a["segment"])
            frame["eye_ratio"]=eye_ratio(lm[f["landmark_index"]]) if valid else None
            rows.append(frame)
        speaker_cues(rows,store.fps)
        dump(d/"features.jsonl",rows)
        write(d/"summary.json",dict(frames=len(rows),measured=sum(r["valid"] for r in rows),
                hand_speed=sum(r["hand_speed"] is not None for r in rows),
                macro=sum(r["macro"] is not None for r in rows),transfer_count=0,
                av_cue=sum(r["person_speech"]=="possible_av_sync" for r in rows)))
    return store.stage("stage1",["face","motion","body","macro","peers","audio"],{},
                       ["behavior_engine/v3/features.py"],run)
