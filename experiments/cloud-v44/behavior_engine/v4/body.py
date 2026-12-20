"""Verify hand ownership against observed pose wrists, then identify projection-space motion."""
from __future__ import annotations
from collections import defaultdict
from math import dist, isfinite


def _pt(points, key, minimum=.65):
    p = points.get(key)
    if p is None or len(p)<4 or not all(isfinite(float(x)) for x in (p[0],p[1],p[3])) or p[3]<minimum:
        return None
    return tuple(p[:2])


def hand_tracks(poses, hands, *, max_dist=.34, min_margin=.14):
    wrists = defaultdict(list)
    for p in poses:
        pid = p["person_id"]
        if pid == "unknown":
            continue
        q=p["keypoints"]
        a,b=_pt(q,"left_shoulder"),_pt(q,"right_shoulder")
        if a is None or b is None or dist(a,b)<24:
            continue
        scale=dist(a,b)
        for side in ("left","right"):
            w,e=_pt(q,f"{side}_wrist"),_pt(q,f"{side}_elbow")
            s=_pt(q,f"{side}_shoulder")
            ear=_pt(q,f"{side}_ear")
            if w is not None and e is not None and s is not None:
                wrists[p["shot_id"],p["frame_index"]].append((pid,side,w,e,s,ear,scale))
    matched=defaultdict(list)
    uncertain=0
    for h in hands:
        pts=h.get("landmarks", [])
        if not pts or len(pts[0])<2 or not all(isfinite(float(x)) for x in pts[0][:2]):
            continue
        if h.get("quality_score",0)<.6:
            continue
        pos=tuple(pts[0][:2])
        options=sorted(((dist(pos,w[2])/w[-1],w) for w in
                        wrists[h["shot_id"],h["frame_index"]]),key=lambda z:z[0])
        if not options or options[0][0]>max_dist or (len(options)>1 and options[1][0]-options[0][0]<min_margin):
            uncertain+=1
            continue
        d,w=options[0]
        pid,side,_,elbow,shoulder,ear,scale=w
        matched[pid,side,h["shot_id"],h["frame_index"]].append(
            {"actor_id":pid,"side":side,"shot_id":h["shot_id"],"frame":h["frame_index"],
             "t":h["pts_sec"],"wrist_px":pos,"elbow_px":elbow,"shoulder_px":shoulder,"ear_px":ear,
             "shoulder_width_px":scale,"assignment_distance":round(d,4),
             "wrist_below_shoulder":round((pos[1]-shoulder[1])/scale,4),
             "ear_distance_projection":round(dist(pos,ear)/scale,4) if ear is not None else None})
    tracks=defaultdict(list)
    for (pid,side,shot,_), obs in matched.items():
        if len(obs)!=1:
            uncertain+=len(obs)
            continue
        tracks[pid,side,shot].append(obs[0])
    for track in tracks.values():
        track.sort(key=lambda f:f["t"])
        previous=None
        for f in track:
            delta=f["t"]-previous["t"] if previous else 0
            if .015 < delta <= .24:
                # Relative to the subject's shoulder, not uncorrected screen motion.
                rel=lambda g: ((g["wrist_px"][0]-g["shoulder_px"][0])/g["shoulder_width_px"],
                               g["wrist_below_shoulder"])
                f["relative_wrist_speed_widths_per_second"]=round(dist(rel(f),rel(previous))/delta,4)
            else:
                f["relative_wrist_speed_widths_per_second"]=None
            previous=f
    return tracks,uncertain


def approach_events(tracks):
    out=[]
    for (_,_,_), obs in tracks.items():
        start=None
        prev=None
        for f in obs:
            if prev is not None and not 0 < f["t"]-prev["t"] <= .24:
                start=None
            prev=f
            if f["wrist_below_shoulder"]>=.24:
                start=f
            elif (start and .08 <= f["t"]-start["t"] <= 1.7 and
                  f["ear_distance_projection"] is not None and f["ear_distance_projection"]<=.44 and
                  start["wrist_below_shoulder"]-f["wrist_below_shoulder"]>=.36):
                out.append({"actor_id":f["actor_id"],"shot_id":f["shot_id"],
                            "kind":"hand_approach_head_projection","start_s":start["t"],"peak_s":f["t"],"end_s":f["t"],
                            "observed_duration_s":round(f["t"]-start["t"],6),
                            "source_frames":[start["frame"],f["frame"],f["frame"]],
                            "peak_observation":f["ear_distance_projection"],
                            "status":"observable_candidate","right_censored":True,
                            "person_speech_states":["unknown"], "side":f["side"],
                            "source_fields":["pose_wrist_verified_hand_wrist","pose_ear","pose_shoulders"],
                            "uncertainty":"2D projection only: no head, hair, skin contact, or intention inferred."})
                start=None
    return out


def paired_projection(poses):
    """Same-frame distances between distinct, confidently observed torso tracks."""
    from itertools import combinations
    groups=defaultdict(dict)
    for p in poses:
        if p["person_id"]=="unknown":
            continue
        pts=p["keypoints"]
        a,b=_pt(pts,"left_shoulder"),_pt(pts,"right_shoulder")
        if a is None or b is None or dist(a,b)<24:
            continue
        center=((a[0]+b[0])/2,(a[1]+b[1])/2)
        groups[p["shot_id"],p["frame_index"]][p["person_id"]]=(center,dist(a,b),p["pts_sec"])
    out=[]
    for (shot,frame),members in sorted(groups.items()):
        for (a,(pa,wa,t)),(b,(pb,wb,u)) in combinations(sorted(members.items()),2):
            sep=dist(pa,pb)/((wa+wb)/2)
            # Very strongly overlapping detectors can be duplicate tracks.
            if abs(t-u)>.001 or sep<.65:
                continue
            out.append({"participant_ids":[a,b],"shot_id":shot,"source_frame":frame,"pts_sec":t,
                        "shoulder_center_distance_in_mean_shoulder_widths":round(sep,4),
                        "status":"observed_screen_projection",
                        "uncertainty":"Not physical distance or verified identity; no contact or intention claim."})
    return out
