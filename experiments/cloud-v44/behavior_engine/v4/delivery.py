"""V4 offline delivery: link evidence to source frames and render a 16:9 preview."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
import subprocess

LABELS = {
    "brief_eye_closure": "短时闭眼", "sustained_eye_closure": "持续闭眼",
    "mouth_corner_raise": "嘴角上扬", "lip_press_candidate": "压唇候选",
    "head_yaw_excursion": "头部偏转", "torso_lateral_lean_candidate": "躯干侧倾",
    "projected_wrist_spread_candidate": "双腕投影间距增大",
    "hand_approach_head_projection": "手靠近头部（投影）",
    "wrist_rise_projection": "腕部上移",
    "wrist_lower_projection": "腕部下移",
    "lateral_wrist_sweep_projection": "腕部横向移动",
}
GROUPS = (("面部几何", tuple(list(LABELS)[:4])), ("头部 / 肢体", tuple(list(LABELS)[4:])))
ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Head,Noto Sans CJK SC,26,&H00445136,&H00445136,&H00FFFFFF,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Body,Noto Sans CJK SC,18,&H003D3150,&H003D3150,&H00FFFFFF,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _stamp(t):
    cs = max(0, round(100 * t))
    return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"


def _ass_escape(text):
    return str(text).translate(str.maketrans({"\\": "＼", "{": "｛", "}": "｝", "\n": " ", "\r": " "}))


def _ass_line(start, end, x, y, text, style="Body", layer=0):
    return f"Dialogue: {layer},{_stamp(start)},{_stamp(end)},{style},,0,0,0,,{{\\pos({x},{y})}}{_ass_escape(text)}\n"


def _ass_bar(start, end, y, frac, color):
    w = max(1, round(277 * frac))
    return (f"Dialogue: 0,{_stamp(start)},{_stamp(end)},Body,,0,0,0,,"
            f"{{\\pos(974,{y})\\1c&H{color}&\\p1}}m 0 0 l {w} 0 {w} 5 0 5{{\\p0}}\n")


def _rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _proof_frames(video, evidence, out):
    numbers = sorted({n for e in evidence for n in e["source_frames"]})
    if not numbers:
        return {}
    import cv2 as cv
    (out / "frames").mkdir()
    targets = set(numbers)
    paths = {}
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError("failed to open source for frame review")
    try:
        for n in range(numbers[-1]+1):
            ok, frame = cap.read()
            if not ok:
                break
            if n not in targets:
                continue
            h,w=frame.shape[:2]
            dst=out / "frames" / f"frame_{n:08d}.jpg"
            thumb=cv.resize(frame,(384,max(2,round(h*384/w))),interpolation=cv.INTER_AREA)
            if not cv.imwrite(str(dst),thumb,[int(cv.IMWRITE_JPEG_QUALITY),90]):
                raise OSError("evidence frame write failed")
            paths[n]=str(dst.relative_to(out))
    finally:
        cap.release()
    if set(paths)!=targets:
        raise ValueError("source evidence frame count mismatch")
    return paths


def build_review(video, out, *, already_rendered=False, render=True):
    """Read required existing V4 files and generate additional artifacts without overwrite."""
    video, out = Path(video).resolve(), Path(out).resolve()
    media = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,start_time",
        "-of", "json", str(video)], text=True))
    duration = float(media["format"]["duration"])
    videos = [s for s in media["streams"] if s["codec_type"] == "video"]
    if not videos or not math.isfinite(duration) or duration <= 0:
        raise ValueError("input is not a finite video")
    if abs(float(videos[0].get("start_time") or 0)) > .005:
        raise ValueError("preview currently requires video PTS near zero; normalize input separately")
    events = _rows(out / "observations.jsonl")
    if any(not 0 <= e["start_s"] <= e["end_s"] <= duration + .05 for e in events):
        raise ValueError("event timestamp lies outside this video")
    transcript_path = out / "audio_turns.jsonl"
    transcript = _rows(transcript_path) if transcript_path.exists() else []
    clips = events[:48]
    evidence = _proof_frames(video, clips, out)
    au_path = out / "face_au.jsonl"
    au = _rows(au_path) if au_path.exists() else []
    if render:
        _video(video, out, duration, events, transcript, au, already_rendered)
    _html(out, clips, evidence, transcript, already_rendered, render, au)
    return {"duration_s": duration, "evidence_frames": len(evidence),
            "review_events_displayed": len(clips), "video_rendered": render,
            "audio_segments": len(transcript), "source_already_rendered": already_rendered}


def _video(video, out, dur, events, transcript, au, archive):
    if (out / "review_16x9.mp4").exists():
        raise FileExistsError(out / "review_16x9.mp4")
    lines = [ASS_HEADER, _ass_line(0, dur, 28, 15, "V4｜可见行为证据", "Head"),
             _ass_line(0, dur, 375, 24, "旧成片输入・旧覆盖层不是 V4 输出" if archive else "原片输入・非心理状态推断"),
             _ass_line(0, dur, 963, 67, "当前候选", "Head"),
             _ass_line(0, dur, 962, 520, "AU 强度 · 试验", "Head"),
             _ass_line(0, dur, 962, 550, "只显示实测时刻" if au else "当前无 AU 样本"),
             _ass_line(0, dur, 962, 630, "动态表情未验证"),
             _ass_line(0, dur, 30, 687, "仅限可核对的动作及时间关系。无候选不等于没有动作。")]
    for gi, (label, ks) in enumerate(GROUPS):
        y = 104 + gi * 167
        lines.append(_ass_line(0, dur, 962, y, label))
        for i, k in enumerate(ks):
            yy = y + 27 + i * 27
            lines += [_ass_line(0, dur, 974, yy, LABELS[k]), _ass_bar(0, dur, yy + 20, 1, "E8DBE4")]
    # Piecewise intervals: deterministic no-overlap event chips. Different persons remain separate.
    bounds = sorted({0., dur, *(min(dur, e[k]) for e in events for k in ("start_s", "end_s"))})
    for a, b in zip(bounds, bounds[1:]):
        if b-a < .009:
            continue
        mid = (a+b)/2
        active = [e for e in events if e["start_s"] <= mid < e["end_s"]]
        for gi, (_, ks) in enumerate(GROUPS):
            for i, k in enumerate(ks):
                current = [e for e in active if e["kind"] == k]
                if current:
                    # Presence bar, not measured confidence and not an emotion score.
                    lines.append(_ass_bar(a, b, 104 + gi * 167 + 27 + i * 27 + 20, 1,
                                          "AE68A6" if gi == 0 else "78A16A"))
        label = "；".join(f"{e['actor_id']} {LABELS[e['kind']]}" for e in active[:2]) or "当前没有通过筛选的动作候选"
        lines.append(_ass_line(a, b, 30, 606, ("候选： " + label)[:72]))
    same_moment = {}
    for row in au:
        same_moment.setdefault(row["pts_sec"], []).append(row)
    times = sorted(same_moment)
    for i, t in enumerate(times):
        end = min(dur, t+.22, times[i+1] if i+1 < len(times) else dur)
        if end-t < .01:
            continue
        if len(same_moment[t]) != 1:
            lines.append(_ass_line(t,end,962,576,"多人 AU 数据请看复核页"))
            continue
        row = same_moment[t][0]
        values = row["intensity_0_to_5"]
        lines.append(_ass_line(t,end,962,571,row["actor_id"]))
        for j, k in enumerate(("AU04", "AU06", "AU12")):
            lines.append(_ass_line(t,end,962+90*j,597,f"{k} {values[k]:.1f}"))
    for seg in transcript:
        a, b = max(0., float(seg["start_sec"])), min(dur, float(seg["end_sec"]))
        if b > a:
            lines.append(_ass_line(a, b, 30, 646, "转录待核：" + str(seg["text"])[:45]))
    (out / "review.ass").write_text("".join(lines), encoding="utf-8")
    vf = ("scale=920:518:force_original_aspect_ratio=decrease:force_divisible_by=2,"
          "pad=1280:720:(960-iw)/2:59+(518-ih)/2:color=0xFAF6FC,ass=review.ass")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(video),
                    "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf,
                    "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "23", "-maxrate", "1200k",
                    "-bufsize", "2400k", "-fps_mode", "passthrough", "-c:a", "aac", "-b:a", "96k",
                    "-movflags", "+faststart", "review_16x9.mp4"], check=True, cwd=out)


def _html(out, clips, evidence, transcript, archive, rendered, au):
    esc = html.escape
    note = "已带旧标注的归档成片；旧叠层不是新版输出，仅作工程验证。" if archive else "时间先后不能证明因果。"
    media = '<video id="v" controls preload="metadata" src="review_16x9.mp4"></video>' if rendered else ""
    rows = []
    for e in clips:
        t = e["start_s"]
        paths = [(role, evidence.get(n)) for role, n in zip(("起点", "峰值", "末帧"), e["source_frames"])]
        imgs = " ".join(f'<a href="{esc(p)}">{role}</a>' for role, p in paths if p)
        link = f'<button data-t="{t:.3f}">{t:.2f}s</button>' if rendered else f"{t:.2f}s"
        rows.append(f"<tr><td>{link}</td><td>{esc(e['actor_id'])}</td><td>{LABELS[e['kind']]}</td><td>{imgs}</td></tr>")
    turns = "".join(f"<li>{float(s['start_sec']):.2f}s　{esc(s['text'])}（说话人未确认）</li>" for s in transcript)
    au_section = ('<h2>AU 强度（实验通道）</h2><p>强度 0–5，不是概率；原始样本见 '
                  '<a href="face_au.jsonl">逐帧 AU 数据</a>。</p>') if au else ''
    doc = ('<!doctype html><meta charset="UTF-8"><meta name="viewport" content="width=device-width">'
           '<title>V4 行为证据复核</title><style>body{max-width:900px;margin:2rem auto;padding:1rem;'
           'font:17px system-ui;color:#302040;background:#faf5ff}video{width:100%;border-radius:12px}'
           'td,th{padding:.5rem}table{border-collapse:collapse}tr{border-bottom:1px solid #dccbe7}'
           'a{color:#583689}</style><h1>V4｜行为证据复核</h1><p>' + esc(note) + '</p>' + media +
           '<h2>动作候选 · 前 48 条</h2><table><tr><th>时码</th><th>轨迹</th><th>可见变化</th><th>证据帧</th></tr>' +
           "".join(rows) + '</table><h2>离线对白</h2><ul>' + turns + '</ul>' + au_section +
           '<script>document.querySelectorAll("button[data-t]").forEach(b=>b.onclick=()=>'
           '{const v=document.querySelector("video");v.currentTime=Number(b.dataset.t);});</script>')
    (out / "review.html").write_text(doc, encoding="utf-8")
