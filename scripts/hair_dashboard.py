"""Render only the reviewed 13:20 excerpt from the archived V3 feature table."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
from scripts import render_v2_ui as ui
from behavior_engine.v3.render import Screen, TRACKS, put, clock, TEAL, PINK, VIOLET, MUTED

ROOT = Path("outputs/SNH48_v3_1305")
# Source frames, inclusive. Observations only, separate from detector values.
NOTES = [
    (20000, "双臂自然下垂，长发搭在肩前", "转向右侧，双手拿着细线"),
    (20090, "头朝前，手还在腰旁", "低头看手边，屈肘摆弄细线"),
    (20106, "左肘弯起，前臂从腰间抬向耳旁", "头仍低着，两手在胸前靠拢"),
    (20136, "左肘向外，手把发束拨向肩后", "仍在摆弄线，未见明显缩肩"),
    (20150, "发梢靠近对方肩线，不能确认碰到", "仍低头，双手靠在身前"),
    (20167, "左臂落下，随后侧头看向中间", "抬头朝前，无法判断是否与发梢有关"),
    (20210, "再次屈肘，手从耳边顺着发束下移", "前臂放低，双手靠近腰间"),
    (20270, "发束回到肩前，手仍在理发", "头转向右侧，肩膀仍大致朝前"),
    (20290, "两次顺发都像整理头发，无法判断是否吃醋", "侧头朝右，未见明确转向黄婷婷"),
]


def meter(out, y, value, scale, fmt, color, track, x=136, width=208, missing="缺测"):
    cv.rectangle(out,(x,y-3),(x+width,y+4),ui._bgr(track),-1)
    if value is None:
        put(out,missing,361,y,18,MUTED)
        return
    length = round(width*min(1,abs(value)/scale))
    if length:
        cv.rectangle(out,(x,y-3),(x+length-1,y+4),ui._bgr(color),-1)
    cv.putText(out,fmt.format(value),(360,y+7),0,.61,ui._bgr(ui.INK),2,cv.LINE_AA)


def draw(screen, base, i, raw, plan):
    out = screen.draw(i,raw)
    old = out[:,:506].copy()
    out[:,:506] = base
    r = screen.rows[i]
    s = screen.samples[i]
    valid = r["valid"] and s["valid"] and s["body_sample"] and 0 <= i-s["frame"] < 5
    p = s["pose"] if valid else {}
    title = next(a[1] for a in reversed(plan["scenes"]) if a[0]<=i)
    out[29:199,42:478] = ui._bgr(ui.PURPLE)
    bg = "#694DB7"
    put(out,"左侧  /  黄婷婷     ·     "+clock(r["pts"]),53,56,23,"white",True,bg)
    put(out,title,51,111,43,"white",True,bg)
    put(out,"面部观测有效" if r["valid"] else "面部低质 · 不可用",53,170,20,"white",False,bg)
    put(out,"躯干侧倾 "+(f'{p["torso_lean_deg"]:+.1f}°' if p.get("torso_lean_deg") is not None else "缺测"),277,170,20,"white",False,bg)
    keys = [k for k,_ in TRACKS]
    put(out,"过去 3 秒",250,220,16,MUTED)
    for j,(key,_) in enumerate(ui.ACTION_ROWS):
        y = 253+j*34
        meter(out,y,r["actions"].get(key),1,"{:.2f}",ui.PURPLE,ui.TRACK,width=106 if key in keys else 208)
        if key in keys:
            cy = 348+keys.index(key)*57
            out[y-14:y+15,248:348] = cv.resize(old[cy-21:cy+19,165:371],(100,29),interpolation=cv.INTER_AREA)
    stamp = clock(s["pts"])+" 采样" if valid else "观测不可用"
    put(out,stamp,228,530,16,TEAL)
    values = [None,p.get("shoulder_raise"),p.get("head_turn_deg"),p.get("arm_span_ratio"),
              s["hand_speed"] if valid else None,None]
    for j,(v,scale,fmt) in enumerate(zip(values,[25,1.2,40,2.5,15,1],["","{:+.2f}","{:+.1f}","{:.2f}","{:.2f}",""])):
        meter(out,563+32*j,v,scale,fmt,ui.BODY_COLOR,ui.TEAL_TRACK,
              missing="不可用" if j==0 else "无法确认" if j==5 else "缺测")
    macro = (s["macro"] if valid else None) or {}
    put(out,stamp if macro else "本次缺测",233,755,16,PINK)
    for j,(key,_) in enumerate(ui.MACRO_ROWS):
        meter(out,789+32*j,macro.get(key),1,"{:.1%}",ui.PINK,ui.TRACK_PINK,108,232)
    out[1004:1068,28:485] = 255
    put(out,"可见表情模型估计 · 未校准，不代表内心情绪",34,1022,18,MUTED)
    put(out,"头肩为投影指标 · 腕距和手速以肩宽为单位",34,1050,17,MUTED)
    out[831:1047,530:1536] = 255
    seg = screen.text[r["segment"]] if r["segment"] is not None else None
    put(out,"转录待核 · 未分人",543,858,21,VIOLET,True)
    put(out,("人名待核" if seg["text"] == "冯云冬" else seg["text"]) if seg else "此处无转录",739,858,25,MUTED,limit=775)
    cv.line(out,(543,895),(1515,895),(242,234,231),2)
    t,a,b = next((row for row in reversed(NOTES) if row[0]<=i), NOTES[0])
    for y,name,line,color in [(937,"黄婷婷",a,VIOLET),(1010,"李艺彤",b,TEAL)]:
        put(out,name,543,y,30,color,True)
        put(out,line,665,y,32,bold=True,limit=850)
    return out


def main(renderer=draw, start=None, rate="8M"):
    ap = argparse.ArgumentParser()
    ap.add_argument("video",type=Path)
    ap.add_argument("dest",type=Path)
    opt = ap.parse_args()
    plan = json.loads(Path("docs/mobile31.json").read_text())
    with opt.video.open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda:src.read(1048576),b""):
            digest.update(chunk)
    if digest.hexdigest()!=plan["sha256"]:
        raise ValueError("source mismatch")
    screen = Screen(SimpleNamespace(root=ROOT,fps=25))
    lo,hi = start or plan["scenes"][0][0],plan["end"]
    base = ui._make_base_canvas()[:,:506]
    cap = cv.VideoCapture(str(opt.video))
    cap.set(1,lo)
    cmd = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","yuv420p","-s","1920x1080",
           "-r","25","-i","-","-ss",str(lo/25),"-t",str((hi-lo)/25),"-i",str(opt.video),
           "-map","0:v","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf","16",
           "-maxrate",rate,"-bufsize",rate,"-c:a","aac","-b:a","192k","-movflags","+faststart",str(opt.dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(lo,hi):
            ok,raw = cap.read()
            if not ok or screen.rows[i]["pts"]!=i/25:
                raise ValueError(i)
            frame = renderer(screen,base,i,raw,plan)
            proc.stdin.write(memoryview(cv.cvtColor(frame,cv.COLOR_BGR2YUV_I420)))
    cap.release()
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
