"""Lavender, source-clock renderer for a single contiguous export."""
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import subprocess
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .store import PID,lines,check_links,write
from .review import LABELS

INK="#302943"
MUTED="#766E89"
VIOLET="#7155B4"
TEAL="#177E7A"
PINK="#B44177"
LIGHT="#F6F4FC"
WHITE="#FFFFFF"
TRACKS=[("smile","嘴角上扬"),("blink","眼睑闭合"),("jaw","下颌张开"),
        ("press","双唇压紧"),("browUp","眉部上移"),("browDown","眉部下移")]
ORDER=["left_proximity","right_proximity","hand_speed","smile","yaw","pitch","roll",
       "arm_span_ratio","torso_lean_deg","press","browUp","browDown","blink"]


def clock(t):
    cs=round(t*100)
    return f"{cs//6000:02}:{cs//100%60:02}.{cs%100:02}"


@lru_cache(None)
def font(size,bold):
    name="Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc",size)


@lru_cache(2500)
def tile(text,size,fg,bold,bg):
    f=font(size,bold)
    a,b,c,d=f.getbbox(text)
    im=Image.new("RGB",(max(1,c-a+2),d-b+2),bg)
    ImageDraw.Draw(im).text((1-a,1-b),text,fill=fg,font=f)
    return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)


def put(frame,text,x,y,size=24,fg=INK,bold=False,bg=WHITE,right=False,limit=0):
    t=tile(text,size,fg,bold,bg)
    h,w=t.shape[:2]
    if limit and w>limit:
        h=round(h*limit/w)
        w=limit
        t=cv.resize(t,(w,h),interpolation=cv.INTER_AREA)
    if right:
        x-=w
    y-=h//2
    frame[y:y+h,x:x+w]=t


def background():
    canvas=Image.new("RGB",(1920,1080),LIGHT)
    draw=ImageDraw.Draw(canvas)
    for bounds in [(20,18,488,1062),(510,818,1902,1062)]:
        draw.rounded_rectangle(bounds,24,WHITE)
    draw.rounded_rectangle((20,18,488,164),24,VIOLET)
    draw.rectangle((20,131,488,164),VIOLET)
    for y in (265,695,929):
        draw.line((48,y,460,y),"#E8E3F3",2)
    draw.line((1545,842,1545,1038),"#E8E3F3",2)
    out=cv.cvtColor(np.asarray(canvas),cv.COLOR_RGB2BGR)
    put(out,"行为观察",47,65,40,WHITE,True,VIOLET)
    put(out,"V3.0",452,64,26,"#EADFFF",True,VIOLET,True)
    put(out,"左侧人物   /   原片时码",49,122,22,"#F1EBFF",False,VIOLET)
    put(out,"面部动作",48,217,28,INK,True)
    put(out,"动作系数",48,300,20,MUTED)
    put(out,"过去 3 秒",252,300,20,MUTED)
    put(out,"当前",455,300,20,MUTED,right=True)
    for j,(_,name) in enumerate(TRACKS):
        put(out,name,48,348+j*57,23)
    put(out,"身体与手部",48,735,27,INK,True)
    for j,name in enumerate(("躯干侧倾","双腕间距","手部速度","肘角（左/右）")):
        put(out,name,48,788+49*j,23)
    put(out,"观测说明",48,965,20,VIOLET,True)
    put(out,"动作系数范围 0–1，非情绪概率",48,1001,20,MUTED)
    put(out,"身体数据按标注时刻采样",48,1034,20,MUTED)
    put(out,"自动转录",544,856,22,VIOLET,True)
    put(out,"眼部",1569,882,19,MUTED)
    put(out,"嘴部",1569,992,19,MUTED)
    return out


def choose(events,frame):
    valid=[e for e in events if e["person_id"]==PID and
           (e["role"]=="candidate" or e["metric"].endswith("_proximity")) and
           e["metric"] in ORDER and e["onset"]<=frame<=e["offset"] and
           e["offset_sec"]-e["onset_sec"]>=.24]
    return min(valid,key=lambda e:ORDER.index(e["metric"]),default=None)


def event_display(e):
    """Short, observable UI wording; proximity is geometry, not contact."""
    if e["metric"].endswith("_proximity"):
        side="左手" if e["metric"].startswith("left_") else "右手"
        return "动作观察",f"{side}靠近本人脸部投影 · 二维不证明接触"
    return "动作候选",LABELS[e["metric"]]


def crop(im,points,ids,width):
    cx,cy=np.mean(points[ids,:2],axis=0)
    height=width*92/254
    return cv.resize(cv.getRectSubPix(im,(round(width),round(height)),(float(cx),float(cy))),
                     (254,92),interpolation=cv.INTER_CUBIC)


def caption(seg,t):
    """Split long lines at word boundaries, retaining source text for short segments."""
    words=seg["words"]
    if len(seg["text"])<=24 or not words:
        return seg["text"],any(w["prob"]<.6 for w in words)
    parts=[[]]
    for j,w in enumerate(words):
        if sum(len(x["text"]) for x in parts[-1])>=16 and len(words)-j>3:
            parts.append([])
        parts[-1].append(w)
    part=next((p for p in reversed(parts) if p[0]["start"]<=t),parts[0])
    return "".join(w["text"] for w in part),any(w["prob"]<.6 for w in part)


class Screen:
    def __init__(self,store):
        self.store=store
        self.base=background()
        self.rows={r["frame"]:r for r in lines(store.root/"stage1/features.jsonl")}
        self.events=list(lines(store.root/"stage2/atomic_events.jsonl"))
        check_links(list(self.rows.values()),self.events)
        self.text=list(lines(store.root/"audio/transcript.jsonl"))
        self.points=np.load(store.root/"face/points.npy",mmap_mode="r")
        self.at={}
        for e in self.events:
            for i in range(e["onset"],e["offset"]+1):
                self.at.setdefault(i,[]).append(e)
        self.shown={}
        chosen=[(i,choose(self.at.get(i,[]),i) if r["valid"] else None) for i,r in self.rows.items()]
        for event,group in groupby(chosen,key=lambda pair:pair[1]):
            run=list(group)
            if event and len(run)>=round(.28*store.fps):
                self.shown.update(run)
        self.samples={}
        last=None
        for i,r in self.rows.items():
            if r["body_sample"] or not r["valid"]:
                last=r
            self.samples[i]=last

    def draw(self,i,im):
        out=self.base.copy()
        f=self.rows[i]
        t=f["pts"]
        out[18:801,510:1902]=cv.resize(im,(1392,783))
        cv.rectangle(out,(530,38),(745,86),(63,46,43),-1)
        cv.putText(out,clock(t),(549,72),cv.FONT_HERSHEY_DUPLEX,.91,(255,255,255),2,cv.LINE_AA)
        good=f["valid"]
        status=("有效观测·手部投影待核" if good and "hand_face_2d_projection" in f["reasons"]
                else "有效观测" if good else "侧脸不可用" if "large_profile" in f["reasons"]
                else "观测不可用")
        put(out,status,457,217,22,TEAL if good else PINK,True,right=True)
        count=round(self.store.fps*3)
        hist=[self.rows.get(j) for j in range(i-count+1,i+1)]
        for j,(key,_) in enumerate(TRACKS):
            y=348+j*57
            cv.line(out,(167,y+16),(367,y+16),(242,239,245),1)
            prev=None
            for a,row in enumerate(hist):
                val=row["actions"].get(key) if row and row["window"]==f["window"] else None
                if val is None:
                    prev=None
                    continue
                pt=(167+round(a*200/(count-1)),y+15-round(33*val))
                if prev is not None:
                    cv.line(out,prev,pt,(180,85,114),2,cv.LINE_AA)
                prev=pt
            if prev:
                cv.circle(out,prev,3,(129,74,191),-1,cv.LINE_AA)
            val=f["actions"].get(key)
            cv.putText(out,f"{val:.2f}" if val is not None else " -- ",(390,y+8),0,.76,(71,47,53),2,cv.LINE_AA)
        sample=self.samples[i]
        put(out,clock(sample["pts"])+" 采样" if sample["body_sample"] and sample["valid"] else "不可用",456,734,19,TEAL,right=True)
        p=sample["pose"] if sample["valid"] else {}
        left,right=p.get("left_elbow"),p.get("right_elbow")
        elbows="左 "+("不可用" if left is None else f"{left:.0f}°")+" / 右 "+("不可用" if right is None else f"{right:.0f}°")
        for j,(v,fmt) in enumerate([(p.get("torso_lean_deg"),"{:+.1f}°"),
                                   (p.get("arm_span_ratio"),"{:.2f} 肩宽"),
                                   (sample["hand_speed"] if sample["valid"] else None,"{:.2f} 肩宽/秒"),
                                   (elbows,"{}")]):
            put(out,fmt.format(v) if v is not None else "不可用",456,788+49*j,22,TEAL if v is not None else MUTED,right=True)
        seg=self.text[f["segment"]] if f["segment"] is not None else None
        if seg:
            put(out,"全局转录  ·  说话人未确认  ·  非黄婷婷个人发言标注",685,856,19,MUTED)
            text,uncertain=caption(seg,t)
            if uncertain:
                put(out,"部分字词待核",1514,856,19,PINK,right=True)
            put(out,text,543,914,34,INK,True,limit=970)
        else:
            put(out,"此时段无转录",543,914,28,MUTED)
        cv.line(out,(543,957),(1514,957),(242,234,231),2)
        e=self.shown.get(i)
        if e:
            name=LABELS[e["metric"]]
            if "proximity" in e["metric"]:
                name+=" · 二维不代表接触"
            put(out,"动作观察" if "proximity" in e["metric"] else "动作候选",544,1006,23,PINK,True)
            put(out,name,682,1006,29,INK,True,limit=470)
            put(out,clock(e["onset_sec"])+" – "+clock(e["offset_sec"]),1512,1006,21,MUTED,right=True)
        else:
            put(out,"左侧人物",544,1006,23,TEAL,True)
            put(out,"当前无重点动作候选" if good else "观测不足，暂停动作提示",682,1006,24,MUTED)
        if good:
            pts=self.points[f["landmark_index"]]
            width=f["box"][2]-f["box"][0]
            for y,ids,scale in [(836,[33,133,362,263],.97),(946,[61,291,13,14],.77)]:
                out[y:y+92,1624:1878]=crop(im,pts,ids,width*scale)
        else:
            for y in (882,992):
                put(out,"不可用",1714,y,22,MUTED)
        return out


def render(store,lo,hi,dest,encoder="h264_nvenc"):
    sec=lo/store.fps
    duration=(hi-lo)/store.fps
    screen=Screen(store)
    video=cv.VideoCapture(str(store.video))
    video.set(cv.CAP_PROP_POS_FRAMES,lo)
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","yuv420p","-s","1920x1080",
         "-r",str(store.fps),"-i","pipe:0","-ss",str(sec),"-t",str(duration),"-i",str(store.video),
         "-map","0:v","-map","1:a:0","-c:a","aac","-b:a","192k","-c:v",encoder]
    cmd+=(["-preset","p4","-rc","vbr","-cq","17","-b:v","0"] if encoder=="h264_nvenc"
          else ["-crf","17","-preset","veryfast"])
    cmd+=["-movflags","+faststart",str(dest)]
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(lo,hi):
                ok,im=video.read()
                if not ok:
                    raise IOError(i)
                out=screen.draw(i,im)
                proc.stdin.write(memoryview(cv.cvtColor(out,cv.COLOR_BGR2YUV_I420)))
                if (i-lo)%500==0:
                    print("render",i,hi,flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
    finally:
        video.release()


def stage4(store,encoder):
    def run(d,version):
        outputs=[]
        for index,(lo,hi) in enumerate(store.windows):
            name="V3.mp4" if len(store.windows)==1 else f"V3_window_{index:02d}.mp4"
            render(store,lo,hi,d/name,encoder)
            outputs.append(dict(file=name,first=lo,exclusive_end=hi,
                                source_start=lo/store.fps,duration=(hi-lo)/store.fps))
        write(d/"timeline.json",dict(windows=outputs,version=version,
              parents=dict(store.ids),encoder=encoder,audio_source=str(store.video)))
    return store.stage("stage4",["stage1","stage2","stage3"],dict(encoder=encoder),
                       ["behavior_engine/v3/render.py"],run)
