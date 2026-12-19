#!/usr/bin/env python3
"""Render a 1920x1080 analysis-UI video from Behavior Engine V2 outputs.

Usage:
  python scripts/render_v2_ui.py --video-name "<stem>" [--start 0] [--end 30] --out path.mp4
  python scripts/render_v2_ui.py --video-name "<stem>" --out path.mp4  # full length
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

W, H = 1920, 1080
LEFT_W = 500
VID_X, VID_Y, VID_W, VID_H = 520, 25, 1360, 765
BOTTOM_Y = 795
FPS_DEFAULT = 25.0
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

COL_BG = (20, 18, 27)  # RGB
COL_PANEL = (30, 26, 41)
COL_INK = (238, 233, 248)
COL_MUTED = (170, 158, 192)
COL_ACCENT = (143, 124, 255)
COL_PINK = (255, 122, 168)
COL_WARN = (255, 184, 107)
COL_OK = (101, 214, 166)
COL_BAD = (255, 107, 138)
COL_CYAN = (101, 214, 230)

MACRO_LABELS = [("anger", "愤怒"), ("disgust", "厌恶"), ("fear", "恐惧"),
                ("happiness", "喜悦"), ("neutral", "中性"), ("sadness", "悲伤"),
                ("surprise", "惊讶")]
ACTION_KEYS = ["browDown", "browUp", "smile", "press", "blink", "squint", "jaw"]
ACTION_LABELS = [("browDown", "眉部下压"), ("browUp", "抬眉"), ("smile", "嘴角上扬"),
                 ("press", "双唇压紧"), ("blink", "闭眼"), ("squint", "眼周收紧"),
                 ("jaw", "下颌张开")]

EVENT_TYPE_ZH = {
    "face_browDown": "眉部下压", "face_browUp": "抬眉", "face_smile": "嘴角上扬",
    "face_press": "双唇压紧", "face_blink": "闭眼候选", "face_squint": "眼周收紧",
    "face_jaw": "下颌张开", "face_frown": "嘴角下压", "face_stretch": "唇部拉伸",
    "flow_flow_motion_mean": "局部光流均值", "flow_flow_motion_max": "局部光流峰值",
    "flow_flow_motion_symmetry_abs": "光流对称性变化",
    "head_yaw": "头部偏航", "head_pitch": "头部俯仰", "head_roll": "头部侧倾",
    "gesture_face_touch": "手部接触面部", "gesture_motion_speed": "手势速度变化",
    "speech_pause": "语音停顿", "audio_rms_db": "音量变化", "audio_f0_hz": "音高变化",
    "interaction_co_occurrence": "多人共现", "interaction_response_candidate": "回应候选",
}
STATUS_ZH = {
    "confirmed": "确认", "probable": "较可能", "uncertain": "不确定",
    "artifact": "伪影", "rejected": "拒绝",
}
LABEL_ZH = {
    "single_channel_candidate": "单通道候选",
    "uncertain_multi_channel_conflict": "多通道冲突",
    "speech_mouth_interference": "说话口型干扰",
    "head_motion_interference": "头部运动干扰",
    "probable_multi_channel_event": "多通道一致",
    "likely_artifact_low_quality": "低质量伪影候选",
}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REG
    if not Path(path).is_file():
        path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    return ImageFont.truetype(path, size=size)


def _rgb(c: tuple[int, int, int]) -> tuple[int, int, int]:
    return c


def _bgr(c: tuple[int, int, int]) -> tuple[int, int, int]:
    return (c[2], c[1], c[0])


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _avg(row: dict[str, Any], keys: list[str]) -> float | None:
    vals = [_num(row.get(k)) for k in keys]
    vals = [v for v in vals if v is not None]
    return float(sum(vals) / len(vals)) if vals else None


def _fmt_time(sec: float, with_ms: bool = False) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    if with_ms:
        return f"{int(sec // 3600):02d}:{m % 60:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if draw.textlength(cur + ch, font=font) <= max_w:
            cur += ch
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines or [""]


def _make_base_canvas() -> np.ndarray:
    im = Image.new("RGB", (W, H), COL_BG)
    d = ImageDraw.Draw(im)
    # Left panel.
    d.rounded_rectangle((0, 0, LEFT_W - 12, H - 1), radius=0, fill=COL_PANEL)
    d.rectangle((LEFT_W - 12, 0, W, H), fill=COL_BG)
    # Bottom panel.
    d.rounded_rectangle((VID_X, BOTTOM_Y, W - 20, H - 8), radius=14, fill=COL_PANEL, outline=(54, 45, 77), width=1)
    f_bold = _font(20, True)
    f_small = _font(15)
    f_tiny = _font(13)
    # Static left labels.
    y = 96
    d.text((24, y), "宏表情外观 · HSEmotion B2", font=f_bold, fill=COL_INK)
    d.text((24, y + 25), "窗口级七类外观参考，非微表情标签", font=f_tiny, fill=COL_MUTED)
    macro_y = 152
    for i, (key, label) in enumerate(MACRO_LABELS):
        yy = macro_y + i * 31
        d.text((24, yy), label, font=f_small, fill=COL_INK)
    y = 386
    d.text((24, y), "面部动作系数 ×100", font=f_bold, fill=COL_INK)
    d.text((24, y + 25), "MediaPipe Blendshape 代理，不等价 FACS / 情绪概率", font=f_tiny, fill=COL_MUTED)
    action_y = 442
    for i, (key, label) in enumerate(ACTION_LABELS):
        yy = action_y + i * 31
        d.text((24, yy), label, font=f_small, fill=COL_INK)
    # Crops labels.
    d.text((24, 666), "眼周 / 口唇局部", font=f_bold, fill=COL_INK)
    d.text((24, 838), "动作 / 声音趋势（近 10 秒）", font=f_bold, fill=COL_INK)
    d.text((30, 864), "抬眉 / 嘴角", font=f_tiny, fill=COL_MUTED)
    d.text((30, 965), "光流均值 / 音量", font=f_tiny, fill=COL_MUTED)
    # Bottom panel static.
    d.text((VID_X + 18, BOTTOM_Y + 10), "当前候选事件 / 证据", font=f_bold, fill=COL_INK)
    d.text((VID_X + 940, BOTTOM_Y + 10), "OAO 证据特写（Onset / Apex / Offset）", font=f_tiny, fill=COL_MUTED)
    d.text((VID_X + 18, H - 30), "算法候选与视觉代理，不构成情绪/心理结论；原声保留，未启用 ASR 转录，原话从略",
           font=f_tiny, fill=COL_MUTED)
    # Placeholder text when no active cluster.
    ph_lines = [
        "当前时间窗暂无候选事件簇",
        "逐帧显示焦点人脸的动作系数、HSEmotion 外观参考、局部光流与音量趋势",
        "事件标记见下方时间轴；点击报告 HTML 可查看 L0–L3 证据与人工标注",
    ]
    py = BOTTOM_Y + 52
    for i, line in enumerate(ph_lines):
        d.text((VID_X + 22, py + i * 34), line, font=_font(21 if i == 0 else 17, i == 0),
               fill=COL_WARN if i == 0 else COL_MUTED)
    arr = np.asarray(im)
    return cv.cvtColor(arr, cv.COLOR_RGB2BGR)


def _render_event_card(cluster: dict[str, Any], assessment: dict[str, Any] | None,
                       atomic: dict[str, dict[str, Any]], pack: dict[str, Any] | None) -> np.ndarray:
    w, h = 900, 174
    im = Image.new("RGB", (w, h), COL_PANEL)
    d = ImageDraw.Draw(im)
    tr = cluster.get("time_range") or {}
    ts0, ts1 = float(tr.get("start_sec", 0.0)), float(tr.get("end_sec", 0.0))
    idx_list = cluster.get("atomic_event_ids") or []
    evs = [atomic[i] for i in idx_list if i in atomic]
    types = []
    for e in evs:
        zh = EVENT_TYPE_ZH.get(e.get("event_type"), e.get("event_type", "事件"))
        if zh not in types:
            types.append(zh)
    status = (assessment or {}).get("status", "unassessed")
    label = (assessment or {}).get("label", "")
    label_zh = LABEL_ZH.get(label, label)
    status_col = COL_OK if status in ("confirmed", "probable") else (COL_BAD if status in ("artifact", "rejected") else COL_WARN)
    title = (f"{cluster.get('cluster_id')} · {_fmt_time(ts0)}–{_fmt_time(ts1)} · "
             f"{STATUS_ZH.get(status, status)} / {label_zh} · 分数 {cluster.get('score')}")
    d.text((16, 10), title, font=_font(20, True), fill=status_col)
    persons = [p for p in (cluster.get("person_ids") or []) if p]
    person_text = "、".join(p.replace("p_s000_", "") for p in persons) if persons else "全局音轨 / 未知人物"
    mismatch = "是" if cluster.get("mismatch_flag") else "否"
    macro = cluster.get("metadata", {}).get("macro_context_hsemotion") or {}
    top_map = dict(MACRO_LABELS)
    macro_text = "无"
    if macro.get("top1"):
        macro_text = f"{top_map.get(macro['top1'], macro['top1'])} {float(macro.get('top1_prob') or 0)*100:.1f}%"
    lines = [
        f"触发通道：{' / '.join(types[:8]) if types else '无'}",
        f"HSEmotion 窗口基调：{macro_text}（仅外观参考） · 宏微反差：{mismatch} · 焦点人物：{person_text}",
    ]
    y = 42
    for line in lines:
        for sub in _wrap(d, line, _font(17), w - 32):
            d.text((16, y), sub, font=_font(17), fill=COL_INK)
            y += 25
    if y < h - 22:
        d.text((16, h - 24), "算法候选，不是情绪结论；需结合原声/语境人工复核", font=_font(14), fill=COL_MUTED)
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def _load_macro_probs(row: dict[str, Any]) -> list[float] | None:
    vals = []
    any_ok = False
    for key, _ in MACRO_LABELS:
        v = _num(row.get(f"raw_macro_{key}_prob"))
        if v is None:
            vals.append(float("nan"))
        else:
            any_ok = True
            vals.append(v)
    return vals if any_ok else None


def _load_compact_data(v2_root: Path, n_frames: int) -> dict[str, Any]:
    s1 = v2_root / "stage1"
    meta = json.loads((s1 / "video_meta.json").read_text(encoding="utf-8"))
    fps = float(meta.get("fps_nominal") or FPS_DEFAULT)
    pts = np.zeros(n_frames, dtype=float)
    frames_meta = meta.get("frames") or []
    if frames_meta:
        for i, f in enumerate(frames_meta):
            if i >= n_frames:
                break
            pts[i] = float(f.get("pts_sec", i / fps))
    else:
        pts = np.arange(n_frames, dtype=float) / fps
    focus_bbox = np.full((n_frames, 4), np.nan, dtype=float)
    focus_pid = [""] * n_frames
    boxes: list[list[tuple[str, tuple[float, float, float, float], float | None]]] = [[] for _ in range(n_frames)]
    actions = np.full((n_frames, len(ACTION_KEYS)), np.nan, dtype=float)
    macro = np.full((n_frames, len(MACRO_LABELS)), np.nan, dtype=float)
    quality = np.full(n_frames, np.nan, dtype=float)
    rms = np.full(n_frames, np.nan, dtype=float)
    flow = np.full(n_frames, np.nan, dtype=float)
    speech = np.full(n_frames, -1, dtype=int)
    focus_score = np.zeros(n_frames, dtype=float)
    last_macro_pid: dict[str, list[float]] = {}
    last_macro_global: list[float] | None = None
    fp = s1 / ("frame_features.jsonl" if (s1 / "frame_features.jsonl").is_file() else "frame_features.parquet")
    if fp.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows_iter = pq.read_table(fp).to_pylist()
    else:
        def gen():
            with fp.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        rows_iter = gen()
    for row in rows_iter:
        fi = int(row.get("frame_index", -1))
        if fi < 0 or fi >= n_frames:
            continue
        pid = str(row.get("person_id", "unknown"))
        q = _num(row.get("raw_face_quality_score"))
        fv = row.get("raw_face_valid")
        box = None
        if all(_num(row.get(k)) is not None for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1")):
            box = (float(row["bbox_x0"]), float(row["bbox_y0"]), float(row["bbox_x1"]), float(row["bbox_y1"]))
            if fv in (1, True, 1.0):
                boxes[fi].append((pid, box, q))
        mp = _load_macro_probs(row)
        if mp is not None:
            last_macro_pid[pid] = mp
            last_macro_global = mp
        r = _num(row.get("raw_rms_db"))
        if r is not None:
            rms[fi] = r
        fl = _num(row.get("raw_flow_motion_mean"))
        sm = row.get("raw_speech_mask_global")
        if sm in (1, True, 1.0):
            speech[fi] = 1
        elif sm in (0, False, 0.0):
            speech[fi] = 0
        if not (fv in (1, True, 1.0)) or box is None:
            continue
        face_px = _num(row.get("raw_face_px")) or max(box[2] - box[0], box[3] - box[1], 1.0)
        score = (q if q is not None else 0.5) * face_px
        if score > focus_score[fi]:
            focus_score[fi] = score
            focus_bbox[fi] = box
            focus_pid[fi] = pid
            quality[fi] = q if q is not None else np.nan
            if fl is not None:
                flow[fi] = fl
            actions[fi] = [
                _avg(row, ["raw_bs_browDownLeft", "raw_bs_browDownRight"]) or np.nan,
                _avg(row, ["raw_bs_browInnerUp", "raw_bs_browOuterUpLeft", "raw_bs_browOuterUpRight"]) or np.nan,
                _avg(row, ["raw_bs_mouthSmileLeft", "raw_bs_mouthSmileRight"]) or np.nan,
                _avg(row, ["raw_bs_mouthPressLeft", "raw_bs_mouthPressRight"]) or np.nan,
                _avg(row, ["raw_bs_eyeBlinkLeft", "raw_bs_eyeBlinkRight"]) or np.nan,
                _avg(row, ["raw_bs_eyeSquintLeft", "raw_bs_eyeSquintRight"]) or np.nan,
                _num(row.get("raw_bs_jawOpen")) if _num(row.get("raw_bs_jawOpen")) is not None else np.nan,
            ]
            pm = mp if mp is not None else last_macro_pid.get(pid, last_macro_global)
            if pm is not None:
                macro[fi] = pm
    # Pose observations sparse; keyed by (person_id, frame_index) so overlay matches focus track.
    pose_by_pid: dict[str, dict[int, dict[str, Any]]] = {}
    pose_path = s1 / "pose_observations.jsonl"
    if pose_path.is_file():
        with pose_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    po = json.loads(line)
                except Exception:
                    continue
                pid = str(po.get("person_id", ""))
                pose_by_pid.setdefault(pid, {})[int(po.get("frame_index", -1))] = po
    return {
        "meta": meta, "fps": fps, "pts": pts, "focus_bbox": focus_bbox, "focus_pid": focus_pid,
        "boxes": boxes, "actions": actions, "macro": macro, "quality": quality,
        "rms": rms, "flow": flow, "speech": speech, "pose_by_pid": pose_by_pid,
        "source": Path(meta.get("source_path", "")),
    }


def _draw_curve(canvas: np.ndarray, x: int, y: int, w: int, h: int, series: list[tuple[np.ndarray, tuple[int, int, int]]],
                lo: float, hi: float) -> None:
    cv.rectangle(canvas, (x, y), (x + w, y + h), (24, 20, 33), -1)
    cv.rectangle(canvas, (x, y), (x + w, y + h), (58, 49, 82), 1)
    span = max(hi - lo, 1e-6)
    for arr, color in series:
        pts = []
        n = len(arr)
        for i, v in enumerate(arr):
            if v is None or not np.isfinite(v):
                if len(pts) > 1:
                    cv.polylines(canvas, [np.array(pts, np.int32)], False, color, 2, cv.LINE_AA)
                pts = []
                continue
            xx = x + int(i / max(n - 1, 1) * (w - 4)) + 2
            yy = y + h - 3 - int(np.clip((float(v) - lo) / span, 0, 1) * (h - 8))
            pts.append((xx, yy))
        if len(pts) > 1:
            cv.polylines(canvas, [np.array(pts, np.int32)], False, color, 2, cv.LINE_AA)


def _fmt_pid(pid: str) -> str:
    if not pid:
        return ""
    return pid.replace("p_s000_", "").replace("p_s", "s")


def render_ui(video_name: str, out_path: str | Path, *, start: float = 0.0,
              end: float | None = None, output_root: str | Path = "outputs",
              progress_every: int = 500) -> Path:
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    s4 = v2_root / "stage4"
    timeline = json.loads((s4 / "timeline.json").read_text(encoding="utf-8"))
    clusters = timeline.get("event_clusters", [])
    atomic = {e["event_id"]: e for e in timeline.get("atomic_events", [])}
    assessments = {a["cluster_id"]: a for a in timeline.get("assessments", [])}
    packs_by_cluster = {p.get("cluster_id"): p for p in timeline.get("evidence_packs", [])}
    vmeta = timeline.get("video_meta") or {}
    source = Path(vmeta.get("source_path", ""))
    if not source.is_file():
        raise FileNotFoundError(f"source video missing: {source}")
    fps = float(vmeta.get("fps_nominal") or FPS_DEFAULT)
    src_w, src_h = int(vmeta.get("width") or 1280), int(vmeta.get("height") or 720)
    duration = float(vmeta.get("duration_sec") or 0.0)
    data = _load_compact_data(v2_root, int(vmeta.get("frame_count") or 0))
    pts = data["pts"]
    n_frames = len(pts)
    if end is None:
        end = duration if duration > 0 else float(pts[-1] if n_frames else 0.0)
    start_frame = max(0, int(round(start * fps)))
    end_frame = min(n_frames, int(round(end * fps))) if end is not None else n_frames
    # active cluster per frame.
    active_idx = np.full(n_frames, -1, dtype=np.int16)
    status_by_cluster = {}
    for ci, c in enumerate(clusters):
        tr = c.get("time_range") or {}
        s, e = float(tr.get("start_sec", 0.0)), float(tr.get("end_sec", 0.0))
        f0 = max(0, int(math.floor(s * fps)))
        f1 = min(n_frames, int(math.ceil((e + 0.1) * fps)) + 1)
        # prefer higher score if overlapping.
        for fi in range(f0, max(f0, f1)):
            prev = active_idx[fi]
            if prev < 0 or (c.get("score") or 0) >= (clusters[prev].get("score") or 0):
                active_idx[fi] = ci
        status_by_cluster[c.get("cluster_id")] = (assessments.get(c.get("cluster_id")) or {}).get("status", "uncertain")
    base = _make_base_canvas()
    card_cache: dict[int, np.ndarray] = {}
    strip_cache: dict[int, np.ndarray | None] = {}

    def get_strip(ci: int) -> np.ndarray | None:
        if ci in strip_cache:
            return strip_cache[ci]
        c = clusters[ci]
        pack = packs_by_cluster.get(c.get("cluster_id")) or {}
        img = None
        for ref in pack.get("l0_micro", []) or []:
            if ref.get("kind") == "image" and "oao_strip" in str(ref.get("ref_id", "")):
                p = v2_root / ref["uri"]
                if p.is_file():
                    im = cv.imread(str(p))
                    if im is not None:
                        img = cv.resize(im, (400, 148), interpolation=cv.INTER_AREA)
                break
        strip_cache[ci] = img
        return img

    def get_card(ci: int) -> np.ndarray:
        if ci not in card_cache:
            c = clusters[ci]
            card_cache[ci] = _render_event_card(c, assessments.get(c.get("cluster_id")),
                                                atomic, packs_by_cluster.get(c.get("cluster_id")))
        return card_cache[ci]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # encode audio from original; trim with -ss/-t for subclips.
    cmd = ["ffmpeg", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-"]
    if abs(start) > 1e-6 or end < duration - 1e-3:
        cmd += ["-ss", f"{start:.4f}", "-t", f"{end - start:.4f}"]
    cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv.VideoCapture(str(source))
    cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)
    last_pose_obs: dict[str, tuple[int, dict[str, Any]]] = {}
    t0 = None
    import time as _time
    t0 = _time.time()
    for fi in range(start_frame, end_frame):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = base.copy()
        t = float(pts[fi]) if fi < len(pts) else fi / fps
        # main video
        vid = cv.resize(frame, (VID_W, VID_H), interpolation=cv.INTER_LINEAR)
        sx, sy = VID_W / max(src_w, 1), VID_H / max(src_h, 1)
        # face boxes
        focus_pid = data["focus_pid"][fi] if fi < len(data["focus_pid"]) else ""
        if focus_pid:
            pmap = data["pose_by_pid"].get(focus_pid)
            if pmap and fi in pmap:
                last_pose_obs[focus_pid] = (fi, pmap[fi])
            entry = last_pose_obs.get(focus_pid)
            if entry is not None and 0 <= fi - entry[0] <= 6:
                kps = entry[1].get("keypoints") or {}
                def kp(name: str):
                    v = kps.get(name)
                    return (int(VID_X + float(v[0]) * sx), int(VID_Y + float(v[1]) * sy)) if v else None
                for a, b in [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
                             ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
                             ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
                             ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
                             ("nose", "left_shoulder"), ("nose", "right_shoulder")]:
                    pa, pb = kp(a), kp(b)
                    if pa and pb:
                        cv.line(vid, pa, pb, (230, 214, 101), 2, cv.LINE_AA)
        for pid, box, q in data["boxes"][fi]:
            x0 = int(max(0, min(VID_W - 1, box[0] * sx)))
            y0 = int(max(0, min(VID_H - 1, box[1] * sy)))
            x1 = int(max(0, min(VID_W - 1, box[2] * sx)))
            y1 = int(max(0, min(VID_H - 1, box[3] * sy)))
            if x1 <= x0 or y1 <= y0:
                continue
            is_focus = pid == focus_pid
            col = _bgr(COL_ACCENT) if is_focus else (190, 180, 205)
            cv.rectangle(vid, (x0, y0), (x1, y1), col, 3 if is_focus else 1, cv.LINE_AA)
            label = f"T{_fmt_pid(pid).split('mp')[-1]}" if "mp" in pid else _fmt_pid(pid)[-5:]
            cv.putText(vid, label, (x0, max(14, y0 - 5)), cv.FONT_HERSHEY_SIMPLEX,
                       0.48, col, 1, cv.LINE_AA)
        canvas[VID_Y:VID_Y + VID_H, VID_X:VID_X + VID_W] = vid
        # focus crops
        fbox = data["focus_bbox"][fi] if fi < len(data["focus_bbox"]) else None
        if fbox is not None and np.isfinite(fbox).all() and fi < len(data["focus_bbox"]):
            bx0, by0, bx1, by1 = [int(v) for v in fbox]
            bw, bh = bx1 - bx0, by1 - by0
            if bw > 8 and bh > 8:
                def crop_region(xa, ya, xb, yb, dst_x, dst_y, dw, dh):
                    xa, ya = max(0, xa), max(0, ya)
                    xb, yb = min(frame.shape[1], xb), min(frame.shape[0], yb)
                    if xb <= xa or yb <= ya:
                        return
                    cr = cv.resize(frame[ya:yb, xa:xb], (dw, dh), interpolation=cv.INTER_CUBIC)
                    canvas[dst_y:dst_y + dh, dst_x:dst_x + dw] = cr
                # eye region
                crop_region(bx0 + int(bw * 0.14), by0 + int(bh * 0.22), bx0 + int(bw * 0.86), by0 + int(bh * 0.53),
                            24, 696, 216, 132)
                cv.rectangle(canvas, (24, 696), (240, 828), _bgr(COL_ACCENT), 2)
                # mouth region
                crop_region(bx0 + int(bw * 0.22), by0 + int(bh * 0.58), bx0 + int(bw * 0.80), by0 + int(bh * 0.96),
                            260, 696, 216, 132)
                cv.rectangle(canvas, (260, 696), (476, 828), _bgr(COL_ACCENT), 2)
        # macro bars
        macro_row_y = 152
        macro_vals = data["macro"][fi] if fi < len(data["macro"]) else np.full(7, np.nan)
        for i, (_, label) in enumerate(MACRO_LABELS):
            yy = macro_row_y + i * 31
            bar_x, bar_w = 96, 260
            cv.rectangle(canvas, (bar_x, yy + 4), (bar_x + bar_w, yy + 20), (48, 40, 66), -1)
            v = float(macro_vals[i]) if i < len(macro_vals) and np.isfinite(macro_vals[i]) else 0.0
            fill = int(np.clip(v, 0, 1) * bar_w)
            if fill > 0:
                cv.rectangle(canvas, (bar_x, yy + 4), (bar_x + fill, yy + 20), _bgr(COL_PINK), -1)
            txt = f"{v*100:4.1f}%" if np.isfinite(macro_vals[i]) else "  --"
            cv.putText(canvas, txt, (bar_x + bar_w + 10, yy + 18), cv.FONT_HERSHEY_SIMPLEX,
                       0.52, _bgr(COL_INK), 1, cv.LINE_AA)
        # action bars
        action_row_y = 442
        act_vals = data["actions"][fi] if fi < len(data["actions"]) else np.full(7, np.nan)
        for i, (_, label) in enumerate(ACTION_LABELS):
            yy = action_row_y + i * 31
            bar_x, bar_w = 120, 236
            cv.rectangle(canvas, (bar_x, yy + 4), (bar_x + bar_w, yy + 20), (48, 40, 66), -1)
            v = float(act_vals[i]) if i < len(act_vals) and np.isfinite(act_vals[i]) else 0.0
            fill = int(np.clip(v, 0, 1) * bar_w)
            if fill > 0:
                cv.rectangle(canvas, (bar_x, yy + 4), (bar_x + fill, yy + 20), _bgr(COL_ACCENT), -1)
            txt = f"{v*100:3.0f}" if np.isfinite(act_vals[i]) else " --"
            cv.putText(canvas, txt, (bar_x + bar_w + 10, yy + 18), cv.FONT_HERSHEY_SIMPLEX,
                       0.52, _bgr(COL_INK), 1, cv.LINE_AA)
        # curves last 10s window
        win = int(round(10 * fps))
        lo = max(0, fi - win + 1)
        xs = slice(lo, fi + 1)
        _draw_curve(canvas, 24, 884, 452, 70,
                    [(data["actions"][xs, 1], _bgr(COL_ACCENT)), (data["actions"][xs, 2], _bgr(COL_PINK))],
                    0.0, 1.0)
        flow_arr = data["flow"][xs]
        rms_arr = data["rms"][xs]
        flow_norm = np.clip(np.nan_to_num(flow_arr, nan=0.0) / 2.0, 0, 1)
        rms_norm = np.clip((np.nan_to_num(rms_arr, nan=-60.0) + 50.0) / 45.0, 0, 1)
        _draw_curve(canvas, 24, 985, 452, 68,
                    [(flow_norm, _bgr(COL_CYAN)), (rms_norm, _bgr(COL_WARN))], 0.0, 1.0)
        # time and focus info
        cv.putText(canvas, _fmt_time(t, with_ms=True), (24, 50), cv.FONT_HERSHEY_SIMPLEX,
                   0.95, _bgr(COL_INK), 2, cv.LINE_AA)
        info = f"FRAME {fi:05d} / {fps:.0f}fps / focus {_fmt_pid(focus_pid) or '-'}"
        cv.putText(canvas, info, (24, 78), cv.FONT_HERSHEY_SIMPLEX, 0.48, _bgr(COL_MUTED), 1, cv.LINE_AA)
        # active event card/strip
        ci = int(active_idx[fi]) if fi < len(active_idx) else -1
        if ci >= 0:
            card = get_card(ci)
            canvas[BOTTOM_Y + 32:BOTTOM_Y + 32 + card.shape[0], VID_X + 10:VID_X + 10 + card.shape[1]] = card
            strip = get_strip(ci)
            if strip is not None:
                sy0, sx0 = BOTTOM_Y + 38, VID_X + 940
                canvas[sy0:sy0 + strip.shape[0], sx0:sx0 + strip.shape[1]] = strip
        # timeline bar
        tl_y = 1012
        tx0, tx1 = VID_X + 20, W - 40
        cv.rectangle(canvas, (tx0, tl_y - 4), (tx1, tl_y + 6), (48, 40, 66), -1)
        dur = max(duration, 1e-6)
        for ci2, c in enumerate(clusters):
            tr = c.get("time_range") or {}
            s, e = float(tr.get("start_sec", 0.0)), float(tr.get("end_sec", 0.0))
            x0 = tx0 + int(s / dur * (tx1 - tx0))
            x1 = tx0 + int(max(e, s + 0.05) / dur * (tx1 - tx0))
            st = status_by_cluster.get(c.get("cluster_id"))
            col = COL_OK if st in ("confirmed", "probable") else (COL_BAD if st in ("artifact", "rejected") else COL_WARN)
            thick = 8 if ci == ci2 else 5
            cv.rectangle(canvas, (x0, tl_y - thick // 2), (max(x0 + 2, x1), tl_y + thick // 2), _bgr(col), -1)
        px = tx0 + int(np.clip(t / dur, 0, 1) * (tx1 - tx0))
        cv.line(canvas, (px, tl_y - 12), (px, tl_y + 12), (240, 240, 250), 2, cv.LINE_AA)
        for minute in range(0, int(dur // 60) + 1, 2):
            mx = tx0 + int(minute * 60 / dur * (tx1 - tx0))
            cv.putText(canvas, f"{minute:02d}:00", (mx + 2, tl_y + 28), cv.FONT_HERSHEY_SIMPLEX,
                       0.38, _bgr(COL_MUTED), 1, cv.LINE_AA)
        proc.stdin.write(canvas.tobytes())
        if progress_every and fi >= start_frame and (fi - start_frame) % progress_every == 0 and fi > start_frame:
            el = _time.time() - t0
            print(f"[render] frame {fi}/{end_frame} ({fi-start_frame} done, {el:.1f}s)", flush=True)
    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}")
    print(f"[render] wrote {out} in {_time.time() - t0:.1f}s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render V2 analysis UI video")
    ap.add_argument("--video-name", required=True, help="outputs/<video_name>/v2 stem")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    args = ap.parse_args(argv)
    render_ui(args.video_name, args.out, start=args.start, end=args.end, output_root=args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
