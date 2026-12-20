"""Code-rendered V4.4 report; the display does not reinterpret detector scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

THEME = {"bg":"#F2EDF9","paper":"#FFFFFF","purple":"#8253CE","light":"#C5A5F5",
         "ink":"#30234C","muted":"#64577D","rule":"#E6DDF1","motion":"#75B9B8",
         "green":"#206562","tint":"#F8F4FC","navy":"#261A3F"}
AU_NAMES = {"AU01":"内眉上扬", "AU04":"眉部下压", "AU06":"脸颊抬升",
            "AU12":"嘴角上扬", "AU25":"嘴唇分开", "AU26":"下颌下降"}
EVENT_NAMES = {
    "brief_eye_closure":"短时合眼", "sustained_eye_closure":"持续合眼",
    "mouth_corner_raise":"嘴角上扬", "lip_press_candidate":"压唇候选",
    "head_yaw_excursion":"头部偏转", "torso_lateral_lean_candidate":"躯干侧倾候选",
    "projected_wrist_spread_candidate":"双腕投影展开",
    "bilateral_wrist_opening_projection":"双手向两侧分开（画面）",
    "hand_approach_head_projection":"手部投影靠近头部",
    "wrist_rise_projection":"腕部投影上移", "wrist_lower_projection":"腕部投影下移",
    "lateral_wrist_sweep_projection":"腕部投影横移",
    "sustained_head_orientation":"头部朝向偏离",
    "head_pitch_return_candidate":"头部俯仰后回位",
    "head_turn_return_candidate":"头部转向后回位",
    "head_pitch_return":"头部俯仰后回位",
    "head_turn_return":"头部转向后回位",
    "left_arm_raise_return_candidate":"左臂抬起后回落",
    "right_arm_raise_return_candidate":"右臂抬起后回落",
    "forearm_raise_return":"前臂抬起后回落",
    "nod_like":"俯仰往返候选",
    "forearm_lift_projection":"前臂投影抬起",
    "lateral_arm_sweep_projection":"手臂投影横移",
}
BODY = {k for k in EVENT_NAMES if "wrist" in k or "torso" in k or "hand" in k or "arm" in k}
LAYOUT = {
    "landscape": {"size":(1280,720),"encode":(1920,1080),"video":(227,51,1056,514)},
    "portrait": {"size":(720,1280),"encode":(1080,1920),"video":(0,0,720,405)},
}
FONT_DIR = Path("/usr/share/fonts/opentype/noto")


@lru_cache(maxsize=48)
def font(size: int, bold: bool=False, font_override: str|None=None):
    p = Path(font_override) if font_override else FONT_DIR / (
        "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")
    return ImageFont.truetype(str(p), size=size, index=2 if not font_override else 0)


@lru_cache(maxsize=2048)
def text_tile(msg,size,color,bold,maxw,font_override):
    f=font(size,bold,font_override)
    if maxw is not None and f.getlength(msg)>maxw:
        while msg and f.getlength(msg+"…")>maxw:
            msg=msg[:-1]
        msg=msg+"…" if msg else ""
    length=f.getlength(msg)
    right=math.ceil(max(length,f.getbbox(msg,anchor="lt")[2])) if msg else 1
    tile=Image.new("RGBA",(max(1,right+1),size*2))
    if msg:
        ImageDraw.Draw(tile).text((0,0),msg,font=f,fill=color,anchor="lt")
    return tile,length


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda:file.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()


def bind_video(video, root, manifest, record=None):
    digest=sha(video)
    expected=set()
    data=manifest.get("data_version") or {}
    if data.get("source_sha256"):
        expected.add(data["source_sha256"])
    if manifest.get("source_sha256"):
        expected.add(manifest["source_sha256"])
    for f in root.glob("*.source.json"):
        if load(f).get("derived_sha256"):
            expected.add(load(f)["derived_sha256"])
    if digest in expected:
        return digest,"exact_source_sha256"
    if record:
        m=load(record)
        if (m.get("source_sha256")==digest and m.get("reference_source_sha256") in expected
                and manifest.get("input_sha256") and m.get("analysis_input_sha256")==manifest.get("input_sha256")
                and m.get("clock_alignment")):
            return digest, "externally_verified_clock_alignment"
    raise ValueError("Video does not match analysis source; supply exact input or a verified clock-alignment record")


def trusted_rows(path, source_sha256, analysis_root=None):
    if not path:
        return []
    m=load(path.with_suffix(".manifest.json"))
    if m.get("source_sha256")!=source_sha256 or m.get("observation_sha256")!=sha(path):
        raise ValueError(f"Observation source/digest mismatch: {path.name}")
    if analysis_root is not None and m.get("source_manifest_sha256"):
        if sha(analysis_root/"manifest.json")!=m["source_manifest_sha256"]:
            raise ValueError(f"Reasoning refers to another analysis bundle: {path.name}")
        for name, expected in (m.get("artifact_sha256") or {}).items():
            if Path(name).name!=name or not (analysis_root/name).is_file() or sha(analysis_root/name)!=expected:
                raise ValueError(f"Reasoning analysis artifact mismatch: {path.name}")
    return rows(path)


class TimeIndex:
    def __init__(self, data, time_field):
        self.data=sorted((r for r in data if number(r.get(time_field))),key=lambda r:r[time_field])
        self.times=[r[time_field] for r in self.data]

    def window(self,t0,t1):
        return self.data[bisect_left(self.times,t0):bisect_right(self.times,t1)]


def number(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x)


def valid_value(x,lo,hi):
    return number(x) and lo<=x<=hi


def active(items,t,a,b):
    return [e for e in items if valid_value(e.get(a),0,math.inf)
            and valid_value(e.get(b),0,math.inf) and e[a]<=t<=e[b]]


def tc(t, decimal=True):
    cs=int(round(t*100))
    return f"{cs//6000:02}:{(cs//100)%60:02}" + (f".{cs%100:02}" if decimal else "")


def stage_regions(features,source_digest):
    """Use valid measured MediaPipe points, never a fixed crop or interpolated face."""
    if not features:
        return [], []
    import numpy as np
    m=load(features.with_name("manifest.json"))
    if (m.get("data_version") or {}).get("source_sha256")!=source_digest:
        raise ValueError("Stage feature source mismatch")
    points_out=[]
    shots=load(features.with_name("shots.json"))
    with np.load(features.with_name("face_landmarks.npz"),allow_pickle=False) as points:
        keys=set(points.files)
        for r in rows(features):
            key=f"{r.get('person_id')}__{r.get('frame_index')}"
            if (key not in keys or r.get("raw_face_valid")!=1 or r.get("raw_face_occluded")==1
                    or (r.get("raw_face_quality_score") or 0)<.6
                    or r.get("observation_status","detected") not in ("detected","reacquired")):
                continue
            lm=points[key]
            if lm.ndim!=2 or lm.shape[0]<468 or lm.shape[1]<2 or not np.isfinite(lm[:,:2]).all():
                continue
            def crop(indices,fx,fy):
                xy=lm[indices,:2]
                lo,hi=xy.min(0),xy.max(0)
                delta=hi-lo
                if delta[0]<5 or delta[1]<2:
                    return None
                x,y=delta*(fx,fy)
                return [float(lo[0]-x),float(lo[1]-y),float(hi[0]+x),float(hi[1]+y)]
            eye=crop([33,133,159,145,362,263,386,374],.13,.48)
            mouth=crop([61,291,0,17,13,14],.24,.44)
            def ratio(top,bottom,left,right):
                width=float(np.linalg.norm(lm[left,:2]-lm[right,:2]))
                if width<6:
                    return None
                return float(np.linalg.norm(lm[top,:2]-lm[bottom,:2]))/width
            eyes=[v for v in (ratio(159,145,33,133),ratio(386,374,362,263)) if v is not None]
            mouth_ratio=ratio(13,14,61,291)
            if eye or mouth:
                points_out.append({"actor_id":r["person_id"],"pts_sec":r["pts_sec"],"shot_id":r["shot_id"],
                                   "frame_index":r["frame_index"],"eyes_xyxy":eye,"mouth_xyxy":mouth,
                                   "eye_ratio":sum(eyes)/len(eyes) if eyes else None,
                                   "mouth_ratio":mouth_ratio})
    return points_out,shots


def stage_hand_regions(features):
    """MediaPipe hand crop is independent; a nearby body wrist is only a crop preference."""
    found=[]
    if not features:
        return TimeIndex(found,"pts_sec")
    for r in rows(features.with_name("hand_observations.jsonl")):
        pts=r.get("landmarks")
        if (not valid_value(r.get("quality_score"),.60,1) or not isinstance(pts,list)
                or len(pts)!=21 or any(not isinstance(x,list) or len(x)<2 or
                not all(number(d) for d in x[:2]) for x in pts)):
            continue
        lo=[min(x[i] for x in pts) for i in (0,1)]
        hi=[max(x[i] for x in pts) for i in (0,1)]
        w,h=hi[0]-lo[0],hi[1]-lo[1]
        if min(w,h)<9:
            continue
        pad=max(5,min(28,.18*max(w,h)))
        found.append({"pts_sec":r.get("pts_sec"),"shot_id":r.get("shot_id"),"wrist_xy":pts[0][:2],
                      "hand_xyxy":[lo[0]-pad,lo[1]-pad,hi[0]+pad,hi[1]+pad],
                      "quality":r["quality_score"]})
    return TimeIndex(found,"pts_sec")


class Analysis:
    def __init__(self,root,source_digest,pose=None,expression=None,regions=None,actions=None,stage_features=None,reasoning=None,audio=None):
        self.root=root
        self.manifest=load(root/"manifest.json")
        self.events=rows(root/"observations.jsonl")
        self.static=rows(root/"near_static.jsonl")
        self.au=TimeIndex([r for r in rows(root/"face_au.jsonl") if isinstance(r.get("intensity_0_to_5"),dict)], "pts_sec")
        self.turns=rows(root/"audio_turns.jsonl")
        self.vad=rows(root/"global_speech.jsonl")
        self.vad_measured=(root/"global_speech.jsonl").is_file()
        self.pose=TimeIndex(trusted_rows(pose,source_digest),"pts_sec")
        region_rows,shots=stage_regions(stage_features,source_digest)
        self.regions=TimeIndex(trusted_rows(regions,source_digest)+region_rows,"pts_sec")
        self.hand_regions=stage_hand_regions(stage_features)
        self.shots=TimeIndex([{"start":r["time_range"]["start_sec"],"end":r["time_range"]["end_sec"],
                               "shot_id":r["shot_id"]} for r in shots],"start")
        self.exp=[r for r in trusted_rows(expression,source_digest)
                  if isinstance(r.get("scores"),dict) and r["scores"]
                  and all(isinstance(k,str) and valid_value(v,0,1) for k,v in r["scores"].items())]
        self.actions=trusted_rows(actions,source_digest)
        self.reasoning=trusted_rows(reasoning,source_digest,analysis_root=root)
        self.audio_level=audio if audio is not None else TimeIndex([],"pts_sec")
        self.wrist=wrist_signals(self.pose.data)
        # Visually hold one sampling period, not an arbitrary fixed number of frames.
        # Preserve actual numeric peaks and let absent samples go missing.
        from statistics import median
        cadence=[]
        prior={}
        for r in self.au.data:
            key=r.get("actor_id"),r.get("shot_id")
            t=r["pts_sec"]
            last=prior.get(key)
            if last is not None and .007<=t-last<=.45:
                cadence.append(t-last)
            prior[key]=t
        step=median(cadence) if len(cadence)>=4 else None
        # A same-rate missing frame must not inherit the previous sample.
        self.au_gap=min(.34,max(.009,step*.86)) if step is not None else .34
        self.au_trace_gap=min(.34,max(.012,step*1.33)) if step is not None else .34
        self.aliases={}
        for actor in sorted({r["actor_id"] for r in self.au.data+self.events+self.exp+self.actions+self.regions.data if r.get("actor_id")}
                            | {r["person_id"] for r in self.pose.data}):
            if actor.startswith("body_s"):
                self.aliases[actor]="身 "+actor.rsplit("_",1)[1]
            elif "_mp" in actor:
                self.aliases[actor]="面 "+actor.rsplit("_mp",1)[1]
            elif "_t" in actor:
                self.aliases[actor]="轨 "+actor.rsplit("_t",1)[1]
            else:
                self.aliases[actor]=actor

    def view(self,t):
        local_shot=self.shots.window(t-1200,t+.001)
        shot_row=local_shot[-1] if local_shot and t<=local_shot[-1]["end"] else None
        shot=shot_row["shot_id"] if shot_row else None
        shot_start=shot_row["start"] if shot_row else 0.
        def same(r):
            return shot is None or r.get("shot_id")==shot
        def body_scope(r):
            return bool(r.get("identity_scope")=="whole_picture_pose_within_shot_only"
                        or str(r.get("actor_id","")).startswith("body_s"))
        def same_event(e):
            # A source-bound independent pose pass has a separate shot namespace.
            return e.get("start_s",-math.inf)>=shot_start-.006 if body_scope(e) else same(e)
        now=[e for e in active(self.events,t,"start_s","end_s") if same_event(e)]
        prev=[e for e in self.events if number(e.get("end_s")) and 0<=t-e["end_s"]<=2.0 and same_event(e)]
        # Freeze visual focus within a scene where possible. Never reuse stale bars or a different track.
        fresh=self.au.window(t-self.au_gap,t+.003)
        last_by_actor={r["actor_id"]:r for r in fresh if same(r)}
        active_shots={e.get("shot_id") for e in now if not body_scope(e)}
        if len(active_shots)==1:
            last_by_actor={k:r for k,r in last_by_actor.items() if r.get("shot_id") in active_shots}
        chosen=next((e["actor_id"] for e in now if e.get("actor_id") in last_by_actor),
                    None)
        if chosen is None and last_by_actor:
            actor_counts=defaultdict(int)
            for row in self.au.window(t-3,t+.003):
                actor_counts[row["actor_id"]]+=1
            chosen=min(last_by_actor,key=lambda k:(-actor_counts[k],k))
        same_expr=[e for e in active(self.exp,t,"start_s","end_s") if same(e) and isinstance(e.get("scores"),dict)]
        # Local crop is a live image patch, unlike the history trace; never
        # crop today's frame with yesterday's fast-moving landmark coordinates.
        regions=[r for r in self.regions.window(t-.015,t+.003) if same(r)]
        if chosen is None:
            chosen=next((e.get("actor_id") for e in same_expr),None)
        if chosen is None and regions:
            chosen=regions[-1]["actor_id"]
        sample=last_by_actor.get(chosen)
        traces=[r for r in self.au.window(t-5,t+.003) if r.get("actor_id")==chosen
                and sample and r.get("shot_id")==sample.get("shot_id")]
        expr=[e for e in same_expr if e.get("actor_id")==chosen
              and (not sample or e.get("shot_id")==sample.get("shot_id"))]
        # Multi-person models must preserve separate IDs. No inferred cross-channel identity.
        unique_poses={}
        for pose in self.pose.window(max(shot_start-.001,t-.100),t+.003):
            if pose.get("person_id")!="unknown":
                unique_poses[pose["person_id"]]=pose
        primary_region=next((r for r in reversed(regions) if r.get("actor_id")==chosen),None)
        # An AU track can lag behind a valid same-shot MediaPipe crop. Display the
        # latter as separate evidence, never as proof of the selected actor's AU.
        alternate_region=(min(regions,key=lambda r:(abs(t-r["pts_sec"]),str(r["actor_id"])),default=None)
                          if primary_region is None else None)
        region=primary_region or alternate_region
        primary=region or next((r for r in reversed(self.regions.window(t-.20,t+.003))
                                if same(r) and r.get("actor_id")==chosen),None)
        local_face=[r for r in self.regions.window(t-5,t+.003) if primary and same(r)
                    and r.get("actor_id")==primary.get("actor_id") and r.get("shot_id")==primary.get("shot_id")]
        wrist_current=self.wrist.window(max(shot_start-.001,t-.110),t+.003)
        body_actor=next((e.get("actor_id") for e in now if e.get("kind") in BODY),None)
        hand=min(wrist_current,key=lambda r:(r["actor_id"]!=body_actor,abs(t-r["pts_sec"]),
                                           -(r.get("wrist_speed") or 0)),default=None)
        hand_found=[r for r in self.hand_regions.window(t-.012,t+.003) if same(r)]
        # A stage hand landmark row is in the face stage's shot namespace; do
        # not compare it to a whole-picture pose shot number.
        independent=min(hand_found,key=lambda r:(math.dist(r["wrist_xy"],hand["wrist_xy"]) if hand else 0,
                                                  abs(t-r["pts_sec"]),-r["quality"]),default=None)
        wrist=[r for r in self.wrist.window(max(shot_start-.001,t-5),t+.003) if hand and
               all(r[k]==hand[k] for k in ("actor_id","side","shot_id"))]
        reasoning=[r for r in active(self.reasoning,t,"start_s","end_s")
                   if r.get("shot_id") is None or same_event(r)]
        def priority(r):
            # The display may favor a specific observable bilateral episode, but
            # its whole-picture pose identity stays separate from the AU subject.
            return not any(isinstance(e,dict) and e.get("label")=="bilateral_wrist_opening_projection"
                           and valid_value(e.get("start_s"),0,t) and valid_value(e.get("end_s"),t,math.inf)
                           for e in r.get("direct_observations",[]))
        dominant=min(reasoning,key=lambda r:(not bool(r.get("summary_zh")),
                                             priority(r),r.get("actor_id")!=chosen,
                                             not bool(r.get("direct_observations")),
                                             r["end_s"]-r["start_s"]),default=None)
        evt=min(now,key=lambda e: (e.get("kind") not in BODY,abs((e.get("peak_s") or 0)-t)),default=None)
        recent=max(prev,key=lambda e:e["end_s"],default=None)
        return {"events":now,"event":evt or recent,"event_live":evt is not None,"t":t,"sample":sample,
                "still":bool(active(self.static,t,"start_s","end_s")),
                "traces":traces,"turn":next(iter(active(self.turns,t,"start_sec","end_sec")),None),
                "vad":bool(active(self.vad,t,"start_sec","end_sec")) if self.vad_measured else None,
                "pose":list(unique_poses.values()),"exp":expr[0] if expr else None,"region":region,
                "region_is_alternate":alternate_region is not None,"actions":active(self.actions,t,"start_s","end_s"),
                "local_face":local_face,"wrist":wrist,"hand":hand,"independent_hand":independent,"au_gap":self.au_trace_gap,"reasoning":dominant,
                "audio_level":self.audio_level.window(t-5,t+.003)}


def blend(a,b,f):
    return tuple(round(x+(y-x)*f) for x,y in zip(bytes.fromhex(a[1:]),bytes.fromhex(b[1:])))


@lru_cache(maxsize=12)
def strip(w,h,a,b):
    grad=Image.new("RGB",(w,1))
    grad.putdata([blend(a,b,x/max(1,w-1)) for x in range(w)])
    return grad.resize((w,h))


def joint(r,k,minimum=.72):
    p=(r.get("keypoints") or {}).get(k)
    return p[:2] if isinstance(p,(tuple,list)) and len(p)>=4 and all(number(n) for n in (p[0],p[1],p[3])) and p[3]>=minimum else None


def audio_level(video, start, stop):
    """Measured once from the source audio; silence is a value, unavailable audio is not."""
    import numpy as np
    start=max(0,start-5.25)
    rate=8000
    try:
        pcm=subprocess.run(["ffmpeg","-v","error","-nostdin","-ss",str(start),"-i",str(video),
                            "-t",str(stop-start),"-map","0:a:0","-ac","1","-ar",str(rate),
                            "-f","f32le","pipe:"],check=True,capture_output=True,timeout=120).stdout
    except subprocess.CalledProcessError:
        return TimeIndex([],"pts_sec")
    values=np.frombuffer(pcm,dtype="<f4")
    step=400
    return TimeIndex([{"pts_sec":start+(i+step/2)/rate,
                       "db":max(-60.0,20*math.log10(max(.001,float(np.sqrt(np.mean(values[i:i+step]**2))))))}
                      for i in range(0,len(values)-step+1,step)],"pts_sec")


def wrist_signals(poses):
    """Projected wrist points and observed speeds in shoulder widths/s, split on gaps."""
    by=defaultdict(list)
    for pose in poses:
        p=pose.get("person_id")
        l,r=joint(pose,"left_shoulder"),joint(pose,"right_shoulder")
        if not p or p=="unknown" or not l or not r:
            continue
        width=math.dist(l,r)
        if width<30:
            continue
        for side,shoulder in (("left",l),("right",r)):
            w=joint(pose,side+"_wrist",.8)
            if w is None or math.dist(w,shoulder)>2.9*width:
                continue
            x,y=w
            by[(p,pose["shot_id"],side)].append((pose["pts_sec"],x,y,shoulder,width))
    data=[]
    for (actor,shot,side),seq in by.items():
        prev=None
        for t,x,y,shoulder,width in sorted(seq,key=lambda z:z[0]):
            rel=((x-shoulder[0])/width,(y-shoulder[1])/width)
            dt=t-prev[0] if prev else 0
            vel=math.dist(rel,prev[1])/dt if .018<=dt<=.18 and .67<=width/prev[2]<=1.5 else None
            radius=max(12,min(68,width*.21))
            data.append({"actor_id":actor,"shot_id":shot,"pts_sec":t,"side":side,"wrist_speed":vel,
                         "wrist_xy":[x,y],"hand_xyxy":[x-radius,y-radius,x+radius,y+radius]})
            prev=t,rel,width
    return TimeIndex(data,"pts_sec")


class Canvas:
    def __init__(self,form,analysis,duration,source_size,font_override=None,heading="多模态行为观察"):
        self.form,self.layout=form,LAYOUT[form]
        self.data,self.duration,self.original=analysis,duration,source_size
        self.font_override,self.heading=font_override,heading
        self.base=Image.new("RGB",self.layout["size"],THEME["bg"])
        d=ImageDraw.Draw(self.base)
        w,h=self.layout["size"]
        d.ellipse((w-520,-260,w+170,195),fill="#ECE3F7")
        d.ellipse((-370,h-260,345,h+230),fill="#EDE4F9")
        if form=="landscape":
            d.rounded_rectangle((22,15,45,38),radius=8,fill=THEME["purple"])
            d.line((29,27,33,23,37,31,41,25),fill="#FFFFFF",width=2)
            self.img=self.base
            self.text(54,18,heading,16,bold=True)
            self.text(w-171,19,"行为观察  /  档案复核",12,color="muted")

    def text(self,x,y,value,size=14,color="ink",bold=False,maxw=None):
        tile,length=text_tile(str(value),size,THEME.get(color,color),bold,maxw,self.font_override)
        self.img.paste(tile,(x,y),tile)
        return length

    def paragraph(self,x,y,value,size,width,color="ink",lines=2,bold=False,leading=None):
        f=font(size,bold,self.font_override)
        value=" ".join(str(value).split())
        ln=leading or size+6
        rendered=0
        while value and rendered<lines:
            end=len(value)
            if f.getlength(value)>width:
                lo,hi=1,end
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if f.getlength(value[:mid])<=width:
                        lo=mid
                    else:
                        hi=mid-1
                end=lo
            line,value=value[:end],value[end:].lstrip()
            self.text(x,y+rendered*ln,line+("…" if value and rendered==lines-1 else ""),
                      size,color,bold,maxw=width)
            rendered+=1
        return rendered

    def card(self,box,tag=None,dark=False):
        x,y,w,h=box
        self.d.rounded_rectangle((x+1,y+3,x+w+1,y+h+3),radius=14,fill="#E8DFF4")
        self.d.rounded_rectangle((x,y,x+w,y+h),radius=14,fill=THEME["navy"] if dark else THEME["paper"],
                                 outline="#56357B" if dark else THEME["rule"])
        if tag:
            self.text(x+14,y+12,tag,16,color="#F0E4FD" if dark else "ink",bold=True,maxw=w-28)

    def pill(self,x,y,label,fill="tint",ink="purple",height=23,size=11):
        width=math.ceil(font(size,True,self.font_override).getlength(label))+16
        self.d.rounded_rectangle((x,y,x+width,y+height),radius=8,fill=THEME.get(fill,fill))
        self.text(x+8,y+6,label,size,color=ink,bold=True)
        return width

    def video(self,frame,state):
        a,b,c,d=self.layout["video"]
        self.d.rectangle((a,b,c,d),fill="#221A32")
        fitted=ImageOps.contain(frame,(c-a,d-b),Image.Resampling.LANCZOS)
        off=(a+(c-a-fitted.width)//2,b+(d-b-fitted.height)//2)
        self.img.paste(fitted,off)
        # Move this away from the baked source timer at the top-left.
        self.pill(a+11,d-30,"片段 "+tc(state["t"]),fill="navy",ink="white",height=25,size=13)
        if state["still"]:
            self.pill(a+115,d-30,"画面近静止",fill="navy",ink="white",height=25,size=13)

    def bar(self,x,y,w,h,f):
        self.d.rounded_rectangle((x,y,x+w,y+h),radius=2,fill=THEME["rule"])
        if f is not None and round(w*f)>0:
            self.img.paste(strip(w,h,THEME["light"],THEME["purple"]).crop((0,0,round(w*f),h)),(x,y))

    def scores(self,box,state,portrait=False):
        x,y,w,h=box
        self.card(box)
        sample=state["sample"]
        ex=state["exp"]
        vals=(sample or {}).get("intensity_0_to_5",{})
        if portrait and not self.data.exp:
            self.text(x+15,y+11,"面部动作 AU",20,bold=True)
            self.pill(x+w-193,y+10,"动态表情 · 未通过验证",ink="muted",height=25,size=13)
            self.text(x+15,y+39,"LibreFace 强度 0–5" if sample else "当前无有效 AU 样本",13,color="muted")
            ww=(w-46)//2
            for i,(code,label) in enumerate(AU_NAMES.items()):
                self.gauge(x+15+(i%2)*(ww+16),y+65+(i//2)*29,ww,code+" "+label,vals.get(code),5,size=17)
        elif portrait:
            left=int(w*.43)
            self.text(x+14,y+11,"动态表情",19,bold=True)
            self.text(x+left+12,y+11,"面部动作 AU",19,bold=True)
            self.text(x+w-45,y+13,"0–5",11,color="muted")
            self.d.line((x+left,y+13,x+left,y+h-14),fill=THEME["rule"])
            if ex:
                self.draw_expression(x+14,y+36,left-28,ex,5)
            else:
                self.pill(x+14,y+36,"无可发布的推理窗口",ink="muted")
                self.paragraph(x+14,y+67,"不以单帧或未验证分类填补。",13,left-28,"muted",2)
            labels=list(AU_NAMES.items())
            for i,(code,label) in enumerate(labels):
                yy=y+40+i*20
                self.gauge(x+left+12,yy,w-left-26,code+" "+label,vals.get(code),5,size=13)
        else:
            self.text(x+14,y+11,"面部动作 AU",16,bold=True)
            self.text(x+w-47,y+14,"0–5",11,color="muted")
            if not sample:
                self.pill(x+14,y+36,"本时刻未观测",ink="muted")
            for i,(code,label) in enumerate(AU_NAMES.items()):
                self.gauge(x+14,y+65+i*24,w-28,code+" "+label,vals.get(code),5)
            line=y+217
            self.d.line((x+14,line,x+w-14,line),fill=THEME["rule"])
            self.text(x+14,line+10,"动态表情",16,bold=True)
            if ex:
                self.draw_expression(x+14,line+38,w-28,ex,5)
            else:
                self.pill(x+14,line+38,"无可发布的推理窗口",ink="muted")
                self.paragraph(x+14,line+69,"不以单帧或未验证分类填补。",12,w-28,"muted",2)

    def gauge(self,x,y,w,title,value,scale,size=12):
        good=valid_value(value,0,scale)
        self.text(x,y,title,size,maxw=w-48)
        value_text=(f"{value:.2f}" if scale==5 else f"{value:.0%}") if good else "—"
        self.text(x+w-45,y,value_text,size,color="purple" if good else "muted")
        self.bar(x,y+size+3,w,3,value/scale if good else None)

    def draw_expression(self,x,y,w,ex,n):
        zh={"happy":"高兴","neutral":"中性","sad":"悲伤","anger":"愤怒","angry":"愤怒",
            "surprise":"惊讶","fear":"恐惧","disgust":"厌恶","happiness":"高兴"}
        scores=sorted(((v,k) for k,v in ex["scores"].items() if valid_value(v,0,1)),reverse=True)[:n]
        for i,(v,k) in enumerate(scores):
            self.gauge(x,y+i*23,w,zh.get(k.lower(),k),v,1.0)

    def summary(self,box,state):
        x,y,w,h=box
        self.card(box,dark=True)
        verdict=state["reasoning"]
        name="综合观察"
        self.text(x+15,y+11,name,17,color="#DECBF6",bold=True)
        if verdict:
            direct=[r for r in verdict.get("direct_observations",[]) if isinstance(r,dict)]
            model=[r for r in verdict.get("model_observations",[]) if isinstance(r,dict)]
            scope="全局音轨" if verdict.get("actor_id") is None else "分源证据" if len({r.get("source") for r in direct+model})>1 else "画面观测"
            self.pill(x+w-104,y+9,scope,fill="#503A69",ink="#F4E9FF",height=22,size=12)
            self.paragraph(x+15,y+36,verdict.get("summary_zh",""),23,w-30,"#FFFFFF",2,bold=True)
        else:
            self.text(x+15,y+43,"当前没有可复核的综合观察",22,color="white",bold=True,maxw=w-30)
            self.text(x+15,y+76,"下方保留独立的画面与音轨证据。",14,color="#DECBF6",maxw=w-30)
        if verdict and h>=112:
            timed=[r for r in direct if number(r.get("start_s")) and number(r.get("end_s"))]
            picked=min(timed,key=lambda r:abs(state["t"]-(r["start_s"]+r["end_s"])/2),default=None)
            if picked:
                self.text(x+15,y+h-24,"可回看片段  "+tc(picked["start_s"])+" 至 "+tc(picked["end_s"]),13,color="#DECBF6",maxw=w-30)
            detail=next((r.get("text") for r in direct if r.get("text") and r["text"] not in verdict["summary_zh"]),None)
            if detail and h>=150:
                self.paragraph(x+15,y+97,"独立证据  "+detail,14,w-30,"#DECBF6",2)

    def plot(self,box,points,t,lo,hi,color,gap,pin=True):
        x,y,w,h=box
        for f in (0,.5,1):
            yy=y+h*(1-f)
            self.d.line((x,yy,x+w,yy),fill=THEME["rule"])
        prev=None
        if pin and not points:
            self.text(x+3,y+3,"暂无连续观测",10,color="muted",maxw=w-6)
        for ti,value in points:
            if not number(value):
                prev=None
                continue
            px=x+w*max(0,min(1,1-(t-ti)/5))
            py=y+h*(1-max(0,min(1,(value-lo)/(hi-lo))))
            if prev and 0<ti-prev[0]<=gap:
                self.d.line((prev[1],prev[2],px,py),fill=THEME.get(color,color),width=2)
            elif ti<=t:
                self.d.point((round(px),round(py)),fill=THEME.get(color,color))
            prev=(ti,px,py)

    def crop(self,frame,rect,box):
        x,y,w,h=box
        self.d.rounded_rectangle((x,y,x+w,y+h),radius=7,fill=THEME["tint"])
        if isinstance(rect,(list,tuple)) and len(rect)==4 and all(number(v) for v in rect):
            ow,oh=self.original
            fw,fh=frame.size
            l,t,r,b=rect
            l,t=max(0,int(l*fw/ow)),max(0,int(t*fh/oh))
            r,b=min(fw,int(r*fw/ow)),min(fh,int(b*fh/oh))
            if r-l>=4 and b-t>=4:
                p=ImageOps.contain(frame.crop((l,t,r,b)),(w,h),Image.Resampling.LANCZOS)
                self.img.paste(p,(x+(w-p.width)//2,y+(h-p.height)//2))
                return
        self.text(x+8,y+h//2-6,"未观测",11,color="muted")

    def evidence(self,box,state,frame,wide=False):
        x,y,w,h=box
        self.card(box,"局部证据")
        t=state["t"]
        region=state["region"] or {}
        detected=state["independent_hand"]
        wrist_live=state["hand"] if state["hand"] and abs(t-state["hand"]["pts_sec"])<=.012 else None
        hand=detected or wrist_live or {}
        face=state["local_face"]
        wrist=state["wrist"]
        values=[
            ("眼部","同镜头睑裂" if state["region_is_alternate"] else "睑裂比例",region.get("eyes_xyxy"),[(r["pts_sec"],r.get("eye_ratio")) for r in face],0,.50,"purple",.105),
            ("嘴部","同镜头唇形" if state["region_is_alternate"] else "唇部开合",region.get("mouth_xyxy"),[(r["pts_sec"],r.get("mouth_ratio")) for r in face],0,.65,"#B37CA5",.105),
            ("手部" if detected else "腕部","独立特写 · 腕速" if detected else "腕速 · 肩宽/秒",hand.get("hand_xyxy"),[(r["pts_sec"],r.get("wrist_speed")) for r in wrist],0,5,"green",.18),
        ]
        for i,(title,note,rect,series,lo,hi,color,gap) in enumerate(values):
            if wide:
                xx,yy,ww,hh=x+12,y+40+i*107,w-24,102
            else:
                ww=(w-46)//3
                xx,yy,hh=x+14+i*(ww+9),y+40,h-53
            self.text(xx,yy,title,15,bold=True)
            self.text(xx+38,yy+2,note,11,color="muted",maxw=ww-38)
            self.crop(frame,rect,(xx,yy+18,ww,hh-48))
            self.plot((xx+1,yy+hh-22,ww-2,17),series,t,lo,hi,color,gap)

    def trends(self,box,state,portrait):
        x,y,w,h=box
        self.card(box,"近 5 秒趋势")
        if w>=320:
            self.text(x+w-133,y+14,"原始观测 · 分轨显示",10,color="muted")
        t=state["t"]
        au=[(r["pts_sec"],r["intensity_0_to_5"].get("AU25")) for r in state["traces"]]
        arm=[(r["pts_sec"],r.get("wrist_speed")) for r in state["wrist"]]
        snd=[(r["pts_sec"],r["db"]) for r in state["audio_level"]]
        for i,(label,values,lo,hi,color,gap) in enumerate((
            ("面部 · AU25",au,0,5,"purple",state["au_gap"]),
            ("肢体 · 腕速",arm,0,5,"green",.18),
            ("音轨 · dBFS",snd,-60,0,"#AA668C",.12))):
            yy=y+40+i*23
            self.text(x+14,yy,label,12,color="muted")
            self.plot((x+106,yy-2,w-120,16),values,t,lo,hi,color,gap)

    def context(self,box,state):
        x,y,w,h=box
        self.card(box)
        self.text(x+14,y+9,"语境与证据",16,bold=True)
        verdict=state["reasoning"] or {}
        turn=state["turn"]
        if turn and turn.get("text"):
            self.text(x+14,y+31,"音轨转录（未复核）  "+str(turn["text"]),14,color="muted",maxw=w-28)
        else:
            note="音轨有语音 · 未确定说话人" if state["vad"] else "当前没有可显示的对话转录"
            self.text(x+14,y+31,note,12,color="muted",maxw=w-28)
        if h>=65:
            extra=next((s for s in verdict.get("uncertainty",[]) if isinstance(s,str)),"")
            if extra:
                self.text(x+14,y+49,extra,11,color="muted",maxw=w-28)
            elif state["event"] and state["event_live"]:
                e=state["event"]
                self.text(x+14,y+49,"可回看  "+tc(e["start_s"])+" 至 "+tc(e["end_s"]),11,color="muted",maxw=w-28)

    def actions_card(self,box,state):
        x,y,w,h=box
        self.card(box,"肢体线索")
        body=[e for e in state["events"] if e.get("kind") in BODY]
        if body:
            e=min(body,key=lambda e:abs(state["t"]-(e.get("peak_s") or e["start_s"])))
            self.text(x+14,y+39,EVENT_NAMES.get(e["kind"],"姿态动作候选"),15,color="green",bold=True,maxw=w-28)
            self.text(x+14,y+62,tc(e["start_s"])+" 至 "+tc(e["end_s"]),12,color="muted",maxw=w-28)
        else:
            self.text(x+14,y+40,"当前无动作候选",13,color="muted",maxw=w-28)

    def timeline(self,box,state):
        x,y,w,h=box
        self.card(box,"本段时间轴")
        t=state["t"]
        start=max(0,t-7)
        end=min(self.duration,max(start+14,t+7))
        if end<=start:
            return
        left,right=x+43,x+w-14
        tx=lambda a:left+int((right-left)*(a-start)/(end-start))
        for i,(label,stream,ks,ke,color) in enumerate((
            ("面",[e for e in self.data.events if e["kind"] not in BODY],"start_s","end_s","light"),
            ("身",[e for e in self.data.events if e["kind"] in BODY],"start_s","end_s","motion"),
            ("声",self.data.vad,"start_sec","end_sec","#AA668C"))):
            yy=y+43+i*15
            self.text(x+15,yy-6,label,11,color="muted")
            self.d.line((left,yy,right,yy),fill=THEME["rule"],width=2)
            for e in stream:
                s,f=max(start,e[ks]),min(end,e[ke])
                if s<=f:
                    self.d.rounded_rectangle((tx(s),yy-2,max(tx(s)+1,tx(f)),yy+2),radius=2,fill=THEME.get(color,color))
        if start<=t<=end:
            self.d.line((tx(t),y+34,tx(t),y+77),fill=THEME["ink"],width=1)
        self.text(left,y+85,tc(start,False),10,color="muted")
        self.text(right-32,y+85,tc(end,False),10,color="muted")

    def render(self,frame,t):
        state=self.data.view(t)
        self.img=self.base.copy()
        self.d=ImageDraw.Draw(self.img)
        self.video(frame,state)
        if self.form=="portrait":
            # Information below the video stays clear of right controls and bottom captions.
            self.summary((22,418,610,115),state)
            self.scores((22,544,610,171),state,portrait=True)
            self.evidence((22,726,610,176),state,frame)
            self.trends((22,913,610,114),state,portrait=True)
            self.context((22,1038,610,72),state)
        else:
            have_dfer=bool(self.data.exp)
            self.scores((18,51,197,432 if have_dfer else 330),state)
            self.evidence((1068,51,194,367),state,frame,wide=True)
            self.actions_card((1068,429,194,84),state)
            self.trends((18,493 if have_dfer else 393,197,121),state,portrait=False)
            self.summary((227,526,553,173),state)
            self.timeline((792,526,470,113),state)
            self.context((792,649,470,58),state)
        return self.img


def probe(video):
    p=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(video)]))
    v=next(s for s in p["streams"] if s["codec_type"]=="video")
    rate=Fraction(v["r_frame_rate"])
    if not 1<=rate<=120:
        raise ValueError(f"Unusable source rate: {rate}")
    # Decimal ffprobe duration is often rounded up by a fraction of one tick.
    # Prefer stream ticks so ceil(duration * fps) cannot request a phantom final frame.
    ticks,tick_rate=v.get("duration_ts"),v.get("time_base")
    duration=(int(ticks)*Fraction(tick_rate) if ticks not in (None,"N/A") and tick_rate not in (None,"N/A")
              else Fraction(v.get("duration",p["format"]["duration"])))
    return (v["width"],v["height"]),rate,duration


def render(args):
    manifest=load(args.analysis/"manifest.json")
    digest,alignment=bind_video(args.video,args.analysis,manifest,args.aligned_source_record)
    orig,rate,duration=probe(args.video)
    first=math.ceil(args.start*rate)
    stop=min(math.ceil(duration*rate),math.ceil(args.end*rate) if args.end is not None else math.ceil(duration*rate))
    if first<0 or first>=stop:
        raise ValueError("Invalid or empty video time range")
    st=float(first/rate)
    poster=first+(stop-first)//2
    if args.poster_time is not None:
        if not number(args.poster_time) or not st<=args.poster_time<float(stop/rate):
            raise ValueError("Poster time is outside the rendered archive excerpt")
        poster=min(stop-1,max(first,round(args.poster_time*rate)))
    obs=Analysis(args.analysis,digest,args.pose,args.expression,args.features,args.actions,args.stage_features,
                 args.reasoning,audio_level(args.video,st,float(stop/rate)))
    args.out.mkdir(parents=True,exist_ok=False)
    decoder_size=(768,round(768*orig[1]/orig[0]))
    if not 32<=decoder_size[1]<=2304:
        raise ValueError("Unsupported display aspect")
    enc={}
    pdec=None
    actual=0
    try:
        layouts={f:Canvas(f,obs,float(duration),orig,args.font,args.heading) for f in dict.fromkeys(args.formats)}
        for form,c in layouts.items():
            display="x".join(map(str,c.layout["size"]))
            tw,th=c.layout["encode"]
            enc[form]=subprocess.Popen([
                "ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n",
                "-f","rawvideo","-pix_fmt","rgb24","-s",display,"-framerate",str(rate),"-i","pipe:",
                "-an", "-frames:v",str(stop-first),
                "-vf",f"scale={tw}:{th}:flags=bicubic,setsar=1","-c:v","libx264","-preset","veryfast",
                "-crf","20","-threads","2","-filter_threads","1","-pix_fmt","yuv420p",
                str(args.out/f".{form}_silent.mp4")],stdin=subprocess.PIPE)
        dw,dh=decoder_size
        pdec=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-threads","2","-filter_threads","1",
                               "-i",str(args.video),"-map","0:v:0","-vf",
                               f"setpts=PTS-STARTPTS,fps={rate}:start_time=0:round=near,trim=start_frame={first}:end_frame={stop},setpts=PTS-STARTPTS,scale={dw}:{dh}:flags=bicubic,setsar=1",
                               "-an","-frames:v",str(stop-first),"-vsync","0","-f","rawvideo","-pix_fmt","rgb24","-threads","1","pipe:"],stdout=subprocess.PIPE)
        for i in range(first,stop):
            raw=pdec.stdout.read(dw*dh*3)
            if not raw:
                break
            if len(raw)!=dw*dh*3:
                raise RuntimeError("Received incomplete decoded frame")
            frame=Image.frombytes("RGB",(dw,dh),raw)
            t=float(i/rate)
            for form,c in layouts.items():
                result=c.render(frame,t)
                if i==poster:
                    result.resize(c.layout["encode"],Image.Resampling.BICUBIC).save(args.out/f"{form}.jpg",quality=93)
                enc[form].stdin.write(result.tobytes())
            actual+=1
        pdec.stdout.close()
        decode_status=pdec.wait(timeout=15)
        if not actual or decode_status!=0 or actual!=stop-first:
            raise RuntimeError(f"Unexpected number of decoded frames: {actual} of {stop-first}")
        for proc in enc.values():
            proc.stdin.close()
        if any(proc.wait(timeout=60)!=0 for proc in enc.values()):
            raise RuntimeError("FFmpeg encode failed")
        for form in enc:
            silent=args.out/f".{form}_silent.mp4"
            subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n",
                            "-i",str(silent),"-ss",f"{st:.9f}","-i",str(args.video),
                            "-map","0:v:0","-map","1:a:0?","-t",f"{float((stop-first)/rate):.9f}",
                            "-c:v","copy","-c:a","aac","-b:a","128k","-movflags","+faststart",
                            str(args.out/f"{form}.mp4")],check=True,timeout=300)
            silent.unlink()
    finally:
        for proc in [pdec,*enc.values()]:
            if proc is None:
                continue
            for stream in (proc.stdin,proc.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except (OSError,ValueError):
                        pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
    record={"style":"V4.4 evidence documentary","source_sha256":digest,"source_alignment":alignment,
            "rate":str(rate),"start_source_s":st,"end_source_s":float(stop/rate),"frame_count":actual,
            "poster_source_s":float(poster/rate),
            "channels":{"au_rows":len(obs.au.data),"events":len(obs.events),"pose_rows":len(obs.pose.data),
                        "expression_intervals":len(obs.exp),"regions":len(obs.regions.data),"action_intervals":len(obs.actions),
                        "vad_observed":obs.vad_measured,"asr_turns":len(obs.turns),
                        "reasoning_intervals":len(obs.reasoning),"audio_rms_windows":len(obs.audio_level.data),
                        "wrist_samples":len(obs.wrist.data),"hand_crops":len(obs.hand_regions.data),"au_display_hold_s":obs.au_gap},
            "display_limits":["Tracks are anonymous and not joined across face/body without evidence",
                              "Time follows the input clip's playback clock, not original program clock",
                              "No value is imputed across an AU sampling gap"],
            "formats":{f:{"video":[*LAYOUT[f]["encode"]],"sha256":sha(args.out/f"{f}.mp4")} for f in layouts}}
    (args.out/"render_manifest.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return record


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","analysis","out"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("pose","expression","features","actions","aligned-source-record","stage-features","reasoning"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--start",type=float,default=0)
    p.add_argument("--end",type=float)
    p.add_argument("--poster-time",type=float,help="Source-clock time for the static preview (defaults to midpoint)")
    p.add_argument("--formats",nargs="+",choices=LAYOUT,default=["landscape","portrait"])
    p.add_argument("--font",help="Optional Chinese-capable TrueType/OpenType font file")
    p.add_argument("--heading",default="行为证据复核")
    args=p.parse_args(argv)
    render(args)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
