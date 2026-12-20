"""Shoulder-referenced motion from visible pose landmarks, not hand-detector availability."""
from __future__ import annotations

from collections import defaultdict
from math import dist
from statistics import median

from .body import _pt


def pose_motion(poses, max_gap_s=.23):
    by=defaultdict(list)
    for p in poses:
        pid=p["person_id"]
        if pid=="unknown":
            continue
        q=p["keypoints"]
        left,right=_pt(q,"left_shoulder",.70),_pt(q,"right_shoulder",.70)
        if left is None or right is None or dist(left,right)<30:
            continue
        width=dist(left,right)
        center=((left[0]+right[0])*.5,(left[1]+right[1])*.5)
        for side in ("left","right"):
            shoulder=_pt(q,f"{side}_shoulder",.70)
            elbow=_pt(q,f"{side}_elbow",.70)
            wrist=_pt(q,f"{side}_wrist",.80)
            if wrist is None or shoulder is None:
                continue
            scale=width
            if dist(shoulder,wrist)>2.9*scale:
                continue
            if elbow is not None and not .10*scale <= min(dist(shoulder,elbow),dist(elbow,wrist)) <= 2.15*scale:
                elbow=None
            by[(pid,p["shot_id"],side)].append({
                "frame":p["frame_index"],"t":float(p["pts_sec"]),
                "width":width,"x":(wrist[0]-center[0])/scale,"y":(wrist[1]-center[1])/scale,
                "visible_points_px":{"shoulder":shoulder,"elbow":elbow,"wrist":wrist},
            })
    events=[]
    for (actor,shot,side), points in by.items():
        points.sort(key=lambda x:x["t"])
        spans=[]
        start=0
        for j in range(1,len(points)):
            if not 0<points[j]["t"]-points[j-1]["t"]<=max_gap_s:
                spans.append(points[start:j]); start=j
        spans.append(points[start:])
        for span in spans:
            for j,r in enumerate(span):
                win=span[max(j-1,0):min(j+2,len(span))]
                r["fx"]=median(v["x"] for v in win)
                r["fy"]=median(v["y"] for v in win)
            for axis, direction, peak_threshold, duration_max, kind in (
                    ("fy",-1,.39,1.2,"wrist_rise_projection"),
                    ("fy",1,.38,1.2,"wrist_lower_projection"),
                    ("fx",0,.40,1.1,"lateral_wrist_sweep_projection")):
                i=0
                while i<len(span)-2:
                    a=span[i]
                    j=i+1
                    while j<len(span) and span[j]["t"]-a["t"]<.19:
                        j+=1
                    end=i
                    best=0.
                    best_sign=0
                    while j<len(span) and span[j]["t"]-a["t"]<=duration_max:
                        b=span[j]; delta=b[axis]-a[axis]
                        v=(delta*direction if direction else abs(delta))
                        if v>best:
                            end=j;best=v;best_sign=1 if delta>=0 else -1
                        j+=1
                    if best < peak_threshold or end<i+2:
                        i+=1
                        continue
                    b=span[end]; peak_dt=b["t"]-a["t"]
                    trend = sum(1 for x,y in zip(span[i:end],span[i+1:end+1])
                                if (y[axis]-x[axis])*best_sign>=-.05)
                    segment=span[i:end+1]
                    widths=[v["width"] for v in segment]
                    if trend/(end-i)<.67 or best/peak_dt<.43 or max(widths)/min(widths)>1.4:
                        i+=1
                        continue
                    # Exclude large normalized pose jumps unsupported by adjacent wrist shape.
                    if max(dist(span[k]["visible_points_px"]["wrist"],span[k+1]["visible_points_px"]["wrist"])
                           for k in range(i,end)) > 0.34*max(1,dist(a["visible_points_px"]["shoulder"],b["visible_points_px"]["wrist"]))+45:
                        i+=1
                        continue
                    events.append({"actor_id":actor,"shot_id":shot,"side":side,"kind":kind,
                                   "start_s":a["t"],"peak_s":b["t"],"end_s":b["t"],
                                   "observed_duration_s":round(peak_dt,6),
                                   "source_frames":[a["frame"],b["frame"],b["frame"]],
                                   "peak_observation":round(best,4),"status":"observable_candidate",
                                   "evidence_geometry":{"start":a["visible_points_px"],"peak":b["visible_points_px"]},
                                   "source_fields":["pose_shoulders","pose_wrist"],
                                   "right_censored":True,
                                   "uncertainty":"2D motion excursion, not a contact, named gesture or complete movement cycle."})
                    i=end
    return events


def bilateral_opening(poses, max_gap_s=.23):
    """Concurrent same-track, opposite outward motions in the visible image plane."""
    by=defaultdict(list)
    for row in poses:
        actor=row["person_id"]
        q=row["keypoints"]
        if actor=="unknown":
            continue
        points=[_pt(q,name,threshold) for name,threshold in (
            ("left_shoulder",.75),("right_shoulder",.75),
            ("left_wrist",.82),("right_wrist",.82))]
        if any(p is None for p in points):
            continue
        ls,rs,lw,rw=points
        width=dist(ls,rs)
        if width<30 or max(dist(ls,lw),dist(rs,rw))>2.8*width:
            continue
        ux,uy=(ls[0]-rs[0])/width,(ls[1]-rs[1])/width
        cx,cy=(ls[0]+rs[0])*.5,(ls[1]+rs[1])*.5
        coord=lambda p:((p[0]-cx)*ux+(p[1]-cy)*uy)/width
        by[(actor,row["shot_id"])].append((row["pts_sec"],row["frame_index"],width,(ux,uy),
                 coord(lw),-coord(rw),{"left_wrist":lw,"right_wrist":rw,"left_shoulder":ls,"right_shoulder":rs}))
    out=[]
    for (actor,shot), series in by.items():
        series.sort()
        i=0
        while i<len(series)-2:
            a=series[i]
            best=None
            for j in range(i+1,len(series)):
                b=series[j]
                dt=b[0]-a[0]
                if dt>.65 or not 0<b[0]-series[j-1][0]<=max_gap_s:
                    break
                if dt<.18 or j<i+2:
                    continue
                segment=series[i:j+1]
                widths=[r[2] for r in segment]
                if max(widths)/min(widths)>1.22 or min(a[3][0]*r[3][0]+a[3][1]*r[3][1] for r in segment)<.94:
                    break
                dl,dr=b[4]-a[4],b[5]-a[5]
                if min(dl,dr)<.14 or dl+dr<.40 or min(b[4],b[5])<.28:
                    continue
                if any(sum(y[k]-x[k]>=-.035 for x,y in zip(segment,segment[1:]))/(j-i)<.67 for k in (4,5)):
                    continue
                if best is None or dl+dr>best[0]:
                    best=(dl+dr,j,dl,dr)
            if best is None:
                i+=1
                continue
            spread,j,dl,dr=best
            b=series[j]
            out.append({"actor_id":actor,"shot_id":shot,"kind":"bilateral_wrist_opening_projection",
                        "start_s":a[0],"peak_s":b[0],"end_s":b[0],
                        "observed_duration_s":round(b[0]-a[0],6),
                        "source_frames":[a[1],b[1],b[1]],
                        "peak_observation":round(spread,4),"status":"observable_candidate",
                        "outward_displacement_shoulder_widths":{"left":round(dl,4),"right":round(dr,4)},
                        "evidence_geometry":{"start":a[6],"peak":b[6]},
                        "source_fields":["pose_shoulders","both_pose_wrists"],
                        "right_censored":True,
                        "uncertainty":"Image-plane wrist separation only; no contact, hand shape, motive or unseen continuation."})
            i=j
    return out
