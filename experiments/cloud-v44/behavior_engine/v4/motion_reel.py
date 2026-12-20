"""Review visible upper-body motion with per-frame pose overlays and source audio."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess

import cv2 as cv
from .pose_actions import pose_motion

NAMES={"wrist_rise_projection":"腕部上移","wrist_lower_projection":"腕部下移",
       "lateral_wrist_sweep_projection":"腕部横向移动"}
LEFT={"left":"左臂","right":"右臂"}
COLORS=[(119,221,211),(205,178,243),(125,203,255)]


def _file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _caption(draw, at, value, font, color):
    draw.text(at,value,font=font,fill=color)


def render_reel(source, rows, out, start, end, *, font_path):
    from PIL import Image,ImageDraw,ImageFont
    from .body import _pt
    out=Path(out).absolute()
    source=Path(source).resolve()
    out.mkdir(parents=True,exist_ok=False)
    cap=cv.VideoCapture(str(source))
    fps=cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened() or not 1<=fps<=120 or not 0<=start<end:
        cap.release()
        raise ValueError("invalid source or time interval")
    first,last=round(start*fps),round(end*fps)
    ts0=first/fps
    pose_by_frame=defaultdict(list)
    for r in rows:
        n=r["frame_index"]
        # This focused renderer only accepts CFR source. Evidence belongs to the archive clock.
        if abs(r["pts_sec"]-n/fps)>.012:
            cap.release()
            raise ValueError("pose/media frame time mismatch; only CFR archive outputs supported")
        pose_by_frame[n].append(r)
    events=[e for e in pose_motion(rows) if e["end_s"]>=start and e["start_s"]<=end]
    if not events:
        cap.release()
        raise ValueError("no validated movement candidates to visualize; do not render an empty proof clip")
    with (out/"motion_events.json").open("x") as f:
        json.dump(events,f,ensure_ascii=False,indent=2)
    # Write exactly the focus frames then map the same source AAC interval in ffmpeg.
    proc=subprocess.Popen(["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo",
                           "-pixel_format","bgr24","-video_size","1280x720","-framerate",str(fps),"-i","-",
                           "-ss",f"{ts0:.9f}","-i",str(source),"-map","0:v:0","-map","1:a:0?",
                           "-t",f"{(last-first)/fps:.9f}","-c:v","libx264","-preset","veryfast",
                           "-threads","3","-pix_fmt","yuv420p","-crf","20","-c:a","aac","-b:a","112k",
                           "-movflags","+faststart",str(out/"motion-proof.mp4")],stdin=subprocess.PIPE)
    large=ImageFont.truetype(str(font_path),30)
    med=ImageFont.truetype(str(font_path),22)
    small=ImageFont.truetype(str(font_path),17)
    actual=0
    highlighted=0
    visible=0
    try:
        for n in range(last):
            ok,src=cap.read()
            if not ok:
                raise ValueError("source ended before requested segment")
            if n<first:
                continue
            t=n/fps; h,w=src.shape[:2]
            scale=min(948/w,548/h)
            new_w,new_h=round(w*scale),round(h*scale)
            x0,y0=20+(948-new_w)//2,62+(548-new_h)//2
            canvas=Image.new("RGB",(1280,720),"#fbf7ff")
            canvas.paste(Image.fromarray(cv.cvtColor(cv.resize(src,(new_w,new_h)),cv.COLOR_BGR2RGB)),(x0,y0))
            d=ImageDraw.Draw(canvas)
            _caption(d,(21,14),"V4.1｜肢体动作证据",large,"#392743")
            _caption(d,(973,21),f"归档时码 {t:06.2f}s",med,"#392743")
            _caption(d,(990,75),"实测姿态",large,"#392743")
            current=[e for e in events if e["start_s"]<=t<=e["end_s"]]
            current_ids={(e["actor_id"],e["side"]) for e in current}
            pose_here=pose_by_frame.get(n,[])
            if pose_here:
                visible+=1
            def uv(p):
                return x0+p[0]*scale,y0+p[1]*scale
            for j,pose in enumerate(pose_here):
                q=pose["keypoints"]
                color=COLORS[j%len(COLORS)]
                for side in ("left","right"):
                    pts=[_pt(q,f"{side}_{k}",.8 if k=="wrist" else .7) for k in ("shoulder","elbow","wrist")]
                    active=(pose["person_id"],side) in current_ids
                    for a,b in zip(pts,pts[1:]):
                        if a is None or b is None:
                            continue
                        p,q2=uv(a),uv(b)
                        d.line((*p,*q2),fill="#222030",width=8 if active else 4)
                        d.line((*p,*q2),fill=color if active else "#cbc2d0",width=5 if active else 2)
                    if active and pts[2]:
                        x,y=uv(pts[2]);d.ellipse((x-7,y-7,x+7,y+7),fill=color,outline="#241e2c",width=2)
            if current:
                highlighted+=1
            for j,e in enumerate(current[:3]):
                y=138+j*111
                d.rounded_rectangle((983,y,1255,y+98),radius=12,fill="#ede2f5")
                _caption(d,(998,y+9),LEFT[e["side"]]+" · "+NAMES[e["kind"]],med,"#392743")
                _caption(d,(998,y+42),f'{e["start_s"]:.2f}–{e["end_s"]:.2f} 秒',small,"#392743")
                _caption(d,(998,y+66),f'位移约 {e["peak_observation"]:.2f} 肩宽',small,"#392743")
            if not current:
                _caption(d,(990,148),"此时未触发动作候选",small,"#66566f")
            _caption(d,(990,505),"亮色：当前候选",small,"#392743")
            _caption(d,(990,532),"灰色：其他已测关节",small,"#392743")
            _caption(d,(990,559),"未采样帧不补画",small,"#392743")
            _caption(d,(21,633),"可见时标记肩、肘、腕，位移按肩宽归一化。仅说明画面内运动，不证明接触或意图。",med,"#392743")
            _caption(d,(21,669),"素材：仓库 V5 归档主画面；时码不等于节目原片时间。",small,"#66566f")
            import numpy as np
            proc.stdin.write(cv.cvtColor(np.asarray(canvas),cv.COLOR_RGB2BGR).tobytes())
            actual+=1
    finally:
        cap.release()
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("FFmpeg did not finish focused proof render")
    if not highlighted or actual!=last-first:
        raise RuntimeError("motion highlight or frame span invalid")
    with (out/"review-manifest.json").open("x") as f:
        json.dump({"source_sha256":_file_sha(source),"frame_count":actual,"duration_s":actual/fps,
                   "archive_start_s":ts0,"measured_pose_frames":visible,"highlighted_frames":highlighted,
                   "candidate_count":len(events)},f,indent=2,ensure_ascii=False)


def main(argv=None):
    p=argparse.ArgumentParser()
    for k in ("video","poses","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--start",type=float,required=True)
    p.add_argument("--end",type=float,required=True)
    p.add_argument("--font",type=Path,default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    a=p.parse_args(argv)
    m=json.loads(a.poses.with_suffix(".manifest.json").read_text())
    if _file_sha(a.video)!=m["source_sha256"] or _file_sha(a.poses)!=m["observation_sha256"]:
        raise ValueError("video/pose provenance mismatch")
    rows=[json.loads(l) for l in a.poses.read_text().splitlines() if l.strip()]
    render_reel(a.video,rows,a.out,a.start,a.end,font_path=a.font)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
