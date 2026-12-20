#!/usr/bin/env python3
"""Render a 1920x1080 analysis-UI video from Behavior Engine V2 outputs.

Visual style:
  - light lavender background, white rounded sidebar with purple gradient header
  - "微表情动作" 8 action coefficients + sparkline
  - "情绪分布 HSE·B2" seven-class appearance bars (not emotion truth)
  - main clean video area with time pill and subtitle-style current candidate strip
  - bottom large pink candidate headline + concise fact lines + stacked eye/mouth crops
All values come from the local V2 outputs; no dialogue is invented (ASR unavailable → 原话从略).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

W, H = 1920, 1080
SIDEBAR = (12, 12, 492, 1068)  # x, y, w, h
VID = (510, 12, 1392, 783)     # x, y, w, h (16:9)
BOTTOM = (508, 804, 1400, 264)
FPS_DEFAULT = 25.0

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

# RGB colors (converted to BGR when drawing with OpenCV)
BG = (245, 242, 249)
WHITE = (255, 255, 255)
INK = (43, 35, 54)
MUTED = (139, 130, 153)
PURPLE = (105, 77, 183)
PURPLE_LIGHT = (232, 225, 246)
PURPLE_DARK = (73, 49, 136)
PINK = (226, 55, 116)
TRACK = (237, 232, 245)
TRACK_PINK = (247, 233, 239)

ACTION_ROWS = [
    ("smile", "嘴角上提"),
    ("press", "双唇压紧"),
    ("blink", "眼睛闭合"),
    ("squint", "眼周收紧"),
    ("browDown", "眉间压"),
    ("jaw", "下颌张开"),
    ("asym", "嘴角左右差"),
    ("browUp", "抬眉"),
]
MACRO_ROWS = [
    ("neutral", "中性"), ("happiness", "喜悦"), ("surprise", "惊讶"),
    ("sadness", "悲伤"), ("anger", "愤怒"), ("fear", "恐惧"), ("disgust", "厌恶"),
]
BODY_ROWS = [
    ("torso_lean_deg", "身体前倾"), ("shoulder_raise", "肩部抬升"),
    ("head_turn_deg", "头部转动"), ("arm_span_ratio", "手臂展开"),
    ("hand_motion_speed_max", "手部速度"), ("hand_touching_face", "手触面部"),
]
BODY_RAW_KEYS = ["torso_lean_deg", "shoulder_raise", "head_turn_deg", "arm_span_ratio",
                 "hand_motion_speed_max", "hand_touching_face", "arms_folded_hint"]
BODY_COLOR = (47, 157, 143)
TEAL_TRACK = (230, 242, 240)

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
MACRO_ZH = dict(MACRO_ROWS)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REG
    if not Path(path).is_file():
        path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    return ImageFont.truetype(path, size=size)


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


def _fmt_clock(t: float) -> str:
    t = max(0.0, float(t))
    m = int(t // 60)
    s = t - m * 60
    return f"{m:02d}:{s:06.3f}"


def _fmt_range(a: float, b: float) -> str:
    return f"{int(a//60):02d}:{a%60:05.2f}–{int(b//60):02d}:{b%60:05.2f}"


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur); cur = ""; continue
        if draw.textlength(cur + ch, font=font) <= max_w:
            cur += ch
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines or [""]


def _rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
    cv.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
    for cx, cy in ((radius, radius), (w - radius - 1, radius),
                   (radius, h - radius - 1), (w - radius - 1, h - radius - 1)):
        cv.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def _draw_curve(canvas: np.ndarray, x: int, y: int, w: int, h: int,
                series: list[tuple[np.ndarray, tuple[int, int, int]]], lo: float, hi: float,
                bg: tuple[int, int, int] | None = None) -> None:
    if bg is not None:
        cv.rectangle(canvas, (x, y), (x + w, y + h), _bgr(bg), -1)
    span = max(hi - lo, 1e-6)
    for arr, color in series:
        pts = []
        n = len(arr)
        for i, v in enumerate(arr):
            if v is None or not np.isfinite(v):
                if len(pts) > 1:
                    cv.polylines(canvas, [np.array(pts, np.int32)], False, _bgr(color), 2, cv.LINE_AA)
                pts = []
                continue
            xx = x + 2 + int(i / max(n - 1, 1) * (w - 4))
            yy = y + h - 2 - int(np.clip((float(v) - lo) / span, 0, 1) * (h - 5))
            pts.append((xx, yy))
        if len(pts) > 1:
            cv.polylines(canvas, [np.array(pts, np.int32)], False, _bgr(color), 2, cv.LINE_AA)


def _make_base_canvas() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    sx, sy, sw, sh = SIDEBAR
    d.rounded_rectangle((sx, sy, sx + sw, sy + sh), radius=22, fill=WHITE)
    # Purple gradient header card (slightly shorter to fit three left sections).
    hx, hy, hw, hh = sx + 14, sy + 14, sw - 28, 176
    c0 = np.array([88, 61, 156], dtype=float)
    c1 = np.array([139, 111, 214], dtype=float)
    ys = np.linspace(0, 1, hh)[:, None, None]
    xs = np.linspace(0, 1, hw)[None, :, None]
    mix = np.clip(0.55 * xs + 0.45 * ys, 0, 1)
    grad = (c0[None, None, :] * (1 - mix) + c1[None, None, :] * mix).astype(np.uint8)
    grad_im = Image.fromarray(grad)
    mask = Image.new("L", (hw, hh), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, hw - 1, hh - 1), radius=18, fill=255)
    im.paste(grad_im, (hx, hy), mask)
    d = ImageDraw.Draw(im)
    for k in range(4):
        pts = []
        for t in np.linspace(0, 1, 60):
            xx = hx + int(hw * 0.52 + t * hw * 0.55)
            yy = hy + int(18 + k * 27 + 17 * math.sin(t * math.pi * 2 + k))
            pts.append((xx, yy))
        d.line(pts, fill=(160, 137, 224), width=1)
    d.ellipse((hx + 22, hy + 20, hx + 31, hy + 29), fill=(255, 190, 220))
    d.text((hx + 40, hy + 12), "情绪观感", font=_font(18), fill=(232, 223, 250))
    d.text((hx + 22, hy + 42), "听原声", font=_font(50, True), fill=WHITE)
    # Dynamic observation line is overlaid each frame near hy+104; static note below.
    d.text((hx + 24, hy + 142), "原声保留 · 未启用 ASR 转录，原话从略", font=_font(13), fill=(224, 214, 247))
    # Section 1: micro actions.
    y = 206
    d.rounded_rectangle((sx + 22, y + 7, sx + 30, y + 15), radius=4, fill=PINK)
    d.text((sx + 40, y), "微表情动作", font=_font(22, True), fill=INK)
    pill = "动作系数"
    tw = d.textlength(pill, font=_font(14))
    px = sx + sw - 24 - int(tw) - 22
    d.rounded_rectangle((px, y + 1, px + int(tw) + 22, y + 26), radius=13, fill=(243, 238, 250))
    d.text((px + 11, y + 4), pill, font=_font(14), fill=PURPLE)
    action_start = 242
    for i, (key, label) in enumerate(ACTION_ROWS):
        yy = action_start + i * 34
        d.text((sx + 24, yy), label, font=_font(17), fill=INK)
    # Section 2: body / hand gestures.
    y = 516
    d.rounded_rectangle((sx + 22, y + 7, sx + 30, y + 15), radius=4, fill=BODY_COLOR)
    d.text((sx + 40, y), "肢体 / 手势动作", font=_font(22, True), fill=INK)
    pill_b = "Pose + Hands"
    twb = d.textlength(pill_b, font=_font(13))
    pxb = sx + sw - 24 - int(twb) - 22
    d.rounded_rectangle((pxb, y + 1, pxb + int(twb) + 22, y + 26), radius=13, fill=(232, 243, 240))
    d.text((pxb + 11, y + 4), pill_b, font=_font(13), fill=BODY_COLOR)
    body_start_base = 552
    for i, (key, label) in enumerate(BODY_ROWS):
        yy = body_start_base + i * 32
        d.text((sx + 24, yy), label, font=_font(17), fill=INK)
    # Section 3: HSE macro distribution.
    y = 742
    d.rounded_rectangle((sx + 22, y + 7, sx + 30, y + 15), radius=4, fill=PINK)
    d.text((sx + 40, y), "宏表情外观", font=_font(22, True), fill=INK)
    pill2 = "HSE·B2"
    tw2 = d.textlength(pill2, font=_font(14))
    px2 = sx + sw - 24 - int(tw2) - 22
    d.rounded_rectangle((px2, y + 1, px2 + int(tw2) + 22, y + 26), radius=13, fill=(247, 235, 241))
    d.text((px2 + 11, y + 4), pill2, font=_font(14), fill=PINK)
    macro_start = 778
    for i, (key, label) in enumerate(MACRO_ROWS):
        yy = macro_start + i * 32
        d.text((sx + 24, yy), label, font=_font(17), fill=INK)
    d.text((sx + 26, sy + sh - 30), "外观参考与显示校准；原始 HSEmotion 概率另存数据文件",
           font=_font(12), fill=MUTED)
    # Bottom white card.
    bx, by, bw, bh = BOTTOM
    d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=18, fill=WHITE)
    d.text((1448 + 238, 812 + 16), "眼周 / 闭眼", font=_font(19), fill=MUTED)
    d.text((1448 + 238, 812 + 132 + 16), "嘴角上提", font=_font(19), fill=MUTED)
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def _text_tile(text: str, size: int, bold: bool, fg: tuple[int, int, int],
               bg: tuple[int, int, int], pad_x: int = 10, pad_y: int = 5) -> np.ndarray:
    font = _font(size, bold)
    tw = int(font.getlength(text)) + pad_x * 2
    im = Image.new("RGB", (tw, size + pad_y * 2 + 4), bg)
    d = ImageDraw.Draw(im)
    d.text((pad_x, pad_y), text, font=font, fill=fg)
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def _text_overlay(text: str, size: int, bold: bool, fg: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    font = _font(size, bold)
    tw = int(font.getlength(text)) + 6
    th = size + 8
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((2, 1), text, font=font, fill=fg + (255,))
    arr = np.asarray(im)
    return arr[:, :, :3][:, :, ::-1].copy(), arr[:, :, 3:4].astype(np.float32) / 255.0


def _paste_overlay(canvas: np.ndarray, bg_bgr: np.ndarray, alpha: np.ndarray, x: int, y: int) -> None:
    h, w = bg_bgr.shape[:2]
    if x < 0 or y < 0 or y + h > canvas.shape[0] or x + w > canvas.shape[1]:
        return
    roi = canvas[y:y + h, x:x + w].astype(np.float32)
    canvas[y:y + h, x:x + w] = np.clip(roi * (1 - alpha) + bg_bgr.astype(np.float32) * alpha, 0, 255).astype(np.uint8)


def _load_macro_probs(row: dict[str, Any]) -> list[float] | None:
    vals = [_num(row.get(f"raw_macro_{k}_prob")) for k, _ in MACRO_ROWS]
    return vals if any(v is not None for v in vals) else None


def _calibrate_macro_neutral_sad(macro: np.ndarray, actions: np.ndarray, gain: float) -> np.ndarray:
    """Display-only calibration for HSEmotion neutral/sadness confusion.

    HSEmotion enet_b2_7 frequently splits calm/listening faces between neutral and
    sadness (documented model limitation). When top1 is neutral or sadness AND facial
    actions provide no negative-expression evidence (browDown/press low), move part of
    the sadness mass to neutral for UI display. Raw model probabilities stay untouched.
    """
    if gain <= 0:
        return macro
    out = np.array(macro, dtype=float, copy=True)
    n = out.shape[0]
    for i in range(n):
        p = out[i]
        if not np.isfinite(p).all():
            continue
        top = int(np.argmax(p))
        if top not in (0, 3):  # neutral(0) or sadness(3) in MACRO_ROWS order
            continue
        a = actions[i] if i < len(actions) else np.full(len(ACTION_ROWS), np.nan)
        brow = float(a[4]) if np.isfinite(a[4]) else 0.0
        press = float(a[1]) if np.isfinite(a[1]) else 0.0
        neg = max(float(np.clip(brow / 0.20, 0, 1)), float(np.clip(press / 0.25, 0, 1)))
        factor = max(0.0, gain * (1.0 - neg))
        moved = factor * p[3]
        p[0] += moved
        p[3] -= moved
        out[i] = p
    return out


def _load_compact_data(v2_root: Path, n_frames: int, action_sigma: float = 1.6,
                       macro_sigma: float = 3.0, neutral_sad_gain: float = 0.75) -> dict[str, Any]:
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
    actions = np.full((n_frames, len(ACTION_ROWS)), np.nan, dtype=float)
    macro = np.full((n_frames, len(MACRO_ROWS)), np.nan, dtype=float)
    rms = np.full(n_frames, np.nan, dtype=float)
    flow = np.full(n_frames, np.nan, dtype=float)
    focus_score = np.zeros(n_frames, dtype=float)
    last_macro_pid: dict[str, list[float]] = {}
    last_macro_global: list[float] | None = None
    # Prefer dedicated continuous target-focus extraction (ROI crop + upscale).
    target_path = s1 / "target_focus.jsonl"
    if target_path.is_file():
        rms_by_frame = [None] * n_frames
        audio_path = s1 / "audio_features.jsonl"
        if audio_path.is_file():
            with audio_path.open("r", encoding="utf-8-sig") as f:
                ai = 0
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        af = json.loads(line)
                    except Exception:
                        ai += 1
                        continue
                    if ai < n_frames:
                        rv = _num(af.get("rms_db"))
                        if rv is not None:
                            rms[ai] = rv
                    ai += 1
        focus_label = "目标人物"
        mpath = s1 / "target_focus_manifest.json"
        if mpath.is_file():
            try:
                focus_label = json.loads(mpath.read_text(encoding="utf-8")).get("label") or focus_label
            except Exception:
                pass
        focus_pid = [focus_label] * n_frames
        macro_updates: list[tuple[int, list[float]]] = []
        with target_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                fi = int(row.get("frame_index", -1))
                if fi < 0 or fi >= n_frames:
                    continue
                if row.get("bbox_x0") is not None:
                    focus_bbox[fi] = [float(row[k]) for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1")]
                focus_pid[fi] = row.get("label") or focus_label
                act_d = row.get("actions") or {}
                actions[fi] = [_num(act_d.get(k)) if _num(act_d.get(k)) is not None else np.nan for k, _ in ACTION_ROWS]
                mac_d = row.get("macro") or {}
                macro[fi] = [_num(mac_d.get(k)) if _num(mac_d.get(k)) is not None else np.nan for k, _ in MACRO_ROWS]
                if row.get("macro_top1") is not None and mac_d:
                    vals = [_num(mac_d.get(k)) for k, _ in MACRO_ROWS]
                    if all(v is not None for v in vals):
                        macro_updates.append((fi, [float(v) for v in vals]))
                fl = _num(row.get("flow_mean"))
                if fl is not None:
                    flow[fi] = fl
        # Linearly interpolate HSEmotion between macro update frames (fixes 5-frame stepped bars).
        if macro_updates:
            macro_updates.sort(key=lambda x: x[0])
            uf = np.array([x[0] for x in macro_updates], dtype=float)
            uv = np.array([x[1] for x in macro_updates], dtype=float)
            idx = np.arange(n_frames, dtype=float)
            for j in range(len(MACRO_ROWS)):
                macro[:, j] = np.interp(idx, uf, uv[:, j])
        # UI-only temporal smoothing (raw per-frame values stay untouched in stage1 files).
        body = np.full((n_frames, len(BODY_RAW_KEYS)), np.nan, dtype=float)
        body_path = s1 / "target_body.jsonl"
        if body_path.is_file():
            with body_path.open("r", encoding="utf-8-sig") as bf:
                for line in bf:
                    if not line.strip():
                        continue
                    try:
                        br = json.loads(line)
                    except Exception:
                        continue
                    bi = int(br.get("frame_index", -1))
                    if bi < 0 or bi >= n_frames:
                        continue
                    for bj, bk in enumerate(BODY_RAW_KEYS):
                        bv = _num(br.get(bk))
                        if bv is not None:
                            body[bi, bj] = bv
        actions = _smooth_matrix(actions, action_sigma)
        macro = _smooth_matrix(macro, macro_sigma)
        macro = _calibrate_macro_neutral_sad(macro, actions, neutral_sad_gain)
        flow = _smooth_matrix(flow[:, None], 2.0)[:, 0]
        rms = _smooth_matrix(rms[:, None], 2.0)[:, 0]
        body = _smooth_matrix(body, 2.0)
        return {"meta": meta, "fps": fps, "pts": pts, "focus_bbox": focus_bbox,
                "focus_pid": focus_pid, "focus_label": focus_label, "target_mode": True,
                "actions": actions, "macro": macro, "body": body, "rms": rms, "flow": flow,
                "source": Path(meta.get("source_path", ""))}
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
        mp = _load_macro_probs(row)
        if mp is not None:
            last_macro_pid[pid] = mp
            last_macro_global = mp
        r = _num(row.get("raw_rms_db"))
        if r is not None:
            rms[fi] = r
        if not (fv in (1, True, 1.0)) or box is None:
            continue
        face_px = _num(row.get("raw_face_px")) or max(box[2] - box[0], box[3] - box[1], 1.0)
        score = (q if q is not None else 0.5) * face_px
        if score > focus_score[fi]:
            focus_score[fi] = score
            focus_bbox[fi] = box
            focus_pid[fi] = pid
            fl = _num(row.get("raw_flow_motion_mean"))
            if fl is not None:
                flow[fi] = fl
            smile_l = _num(row.get("raw_bs_mouthSmileLeft"))
            smile_r = _num(row.get("raw_bs_mouthSmileRight"))
            asym = abs(smile_l - smile_r) if smile_l is not None and smile_r is not None else None
            vals = {
                "smile": _avg(row, ["raw_bs_mouthSmileLeft", "raw_bs_mouthSmileRight"]),
                "press": _avg(row, ["raw_bs_mouthPressLeft", "raw_bs_mouthPressRight"]),
                "blink": _avg(row, ["raw_bs_eyeBlinkLeft", "raw_bs_eyeBlinkRight"]),
                "squint": _avg(row, ["raw_bs_eyeSquintLeft", "raw_bs_eyeSquintRight"]),
                "browDown": _avg(row, ["raw_bs_browDownLeft", "raw_bs_browDownRight"]),
                "jaw": _num(row.get("raw_bs_jawOpen")),
                "asym": asym,
                "browUp": _avg(row, ["raw_bs_browInnerUp", "raw_bs_browOuterUpLeft", "raw_bs_browOuterUpRight"]),
            }
            actions[fi] = [vals[k] if vals[k] is not None else np.nan for k, _ in ACTION_ROWS]
            pm = mp if mp is not None else last_macro_pid.get(pid, last_macro_global)
            if pm is not None:
                macro[fi] = [v if v is not None else np.nan for v in pm]
    actions = _smooth_matrix(actions, action_sigma)
    macro = _smooth_matrix(macro, macro_sigma)
    macro = _calibrate_macro_neutral_sad(macro, actions, neutral_sad_gain)
    flow = _smooth_matrix(flow[:, None], 2.0)[:, 0]
    rms = _smooth_matrix(rms[:, None], 2.0)[:, 0]
    return {"meta": meta, "fps": fps, "pts": pts, "focus_bbox": focus_bbox,
            "focus_pid": focus_pid, "actions": actions, "macro": macro,
            "body": np.full((n_frames, len(BODY_RAW_KEYS)), np.nan),
            "rms": rms, "flow": flow, "source": Path(meta.get("source_path", ""))}


def _smooth_matrix(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return arr
    try:
        from scipy.ndimage import gaussian_filter1d
    except Exception:
        return arr
    n, k = arr.shape
    out = np.array(arr, dtype=float, copy=True)
    idx = np.arange(n)
    for j in range(k):
        col = out[:, j].copy()
        good = np.isfinite(col)
        if not good.any():
            continue
        if not good.all():
            col[~good] = np.interp(idx[~good], idx[good], col[good])
        out[:, j] = gaussian_filter1d(col, sigma=float(sigma), mode="nearest")
    return out


def _fmt_pid(pid: str) -> str:
    if not pid:
        return "-"
    if "mp" in pid:
        return "mp" + pid.split("mp")[-1]
    return pid.replace("p_s000_", "")[-8:] or pid


def _event_summary(cluster: dict[str, Any], assessment: dict[str, Any] | None,
                   atomic: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tr = cluster.get("time_range") or {}
    ts0, ts1 = float(tr.get("start_sec", 0.0)), float(tr.get("end_sec", 0.0))
    evs = [atomic[i] for i in cluster.get("atomic_event_ids", []) if i in atomic]
    types = []
    for e in evs:
        zh = EVENT_TYPE_ZH.get(e.get("event_type"), str(e.get("event_type", "事件")))
        if zh not in types:
            types.append(zh)
    status = (assessment or {}).get("status", "uncertain")
    label = (assessment or {}).get("label", "")
    macro = cluster.get("metadata", {}).get("macro_context_hsemotion") or {}
    macro_txt = "无"
    if macro.get("top1"):
        macro_txt = f"{MACRO_ZH.get(macro['top1'], macro['top1'])} {float(macro.get('top1_prob') or 0)*100:.1f}%"
    if cluster.get("mismatch_flag"):
        headline = "宏表情与局部动作出现反差"
    elif status == "probable":
        headline = "多通道动作同步出现"
    else:
        headline = "局部动作候选事件"
    body1 = f"触发：{' / '.join(types[:5]) if types else '—'}"
    body2 = (f"规则：{STATUS_ZH.get(status, status)} / {LABEL_ZH.get(label, label)} · "
             f"HSEmotion 基调：{macro_txt}（仅外观参考） · 反差：{'是' if cluster.get('mismatch_flag') else '否'}")
    meta = f"{cluster.get('cluster_id')} · {_fmt_range(ts0, ts1)} · 分数 {cluster.get('score')}"
    return {"headline": headline, "body1": body1, "body2": body2, "meta": meta,
            "types": types, "status": status, "person_ids": cluster.get("person_ids") or []}


def _render_bottom_text(summary: dict[str, Any] | None) -> np.ndarray:
    """Render bottom-left text tile (900x220) on white background."""
    w, h = 900, 220
    im = Image.new("RGB", (w, h), WHITE)
    d = ImageDraw.Draw(im)
    if summary is None:
        d.rounded_rectangle((0, 26, 5, 62), radius=2, fill=PINK)
        d.text((18, 16), "当前区间暂无候选事件", font=_font(38, True), fill=INK)
        lines = ["逐帧显示焦点人物动作系数、HSE 外观参考与眼嘴局部；",
                 "候选事件与证据时间轴见 report.html。"]
        for i, line in enumerate(lines):
            d.text((18, 88 + i * 40), line, font=_font(22), fill=INK)
        d.text((18, 184), "原声保留 · 未启用 ASR 转录，原话从略 · 算法候选不构成情绪结论",
               font=_font(14), fill=MUTED)
    else:
        d.rounded_rectangle((0, 26, 5, 62), radius=2, fill=PINK)
        d.text((18, 12), summary["headline"], font=_font(38, True), fill=PINK)
        lines1 = _wrap(d, summary["body1"], _font(20), 870)[:1]
        d.text((18, 76), lines1[0], font=_font(20), fill=INK)
        lines2 = _wrap(d, summary["body2"], _font(17), 870)[:2]
        for j, line in enumerate(lines2):
            d.text((18, 110 + j * 26), line, font=_font(17), fill=INK)
        d.text((18, 172), summary["meta"], font=_font(16), fill=PURPLE)
        d.text((18, 198), "算法候选，不是情绪结论；中性/悲伤易混已按动作一致性做显示校准，原始值另存", font=_font(14), fill=MUTED)
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def _render_subtitle_tile(summary: dict[str, Any] | None, person_label: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (name_chip, subtitle_strip) BGR images with white text on purple/dark translucency."""
    # name chip
    txt = f"焦点 {person_label}"
    f_chip = _font(19, True)
    nw, nh = int(f_chip.getlength(txt)) + 28, 36
    im = Image.new("RGB", (nw, nh), (94, 69, 159))
    d = ImageDraw.Draw(im)
    d.text((14, 5), txt, font=f_chip, fill=WHITE)
    chip = cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)
    # subtitle strip
    if summary is None:
        text = "逐帧特征显示 · 无候选事件"
    else:
        text = "算法候选：" + " / ".join(summary["types"][:4]) if summary["types"] else "算法候选"
    tw = int(_font(19).getlength(text)) + 30
    sw = max(240, min(760, tw))
    im2 = Image.new("RGB", (sw, 38), (45, 39, 58))
    d2 = ImageDraw.Draw(im2)
    d2.text((14, 6), text, font=_font(19), fill=WHITE)
    strip = cv.cvtColor(np.asarray(im2), cv.COLOR_RGB2BGR)
    return chip, strip


def _paste_alpha(canvas: np.ndarray, img_bgr: np.ndarray, x: int, y: int, alpha: float) -> None:
    h, w = img_bgr.shape[:2]
    if y + h > canvas.shape[0] or x + w > canvas.shape[1] or x < 0 or y < 0:
        return
    roi = canvas[y:y + h, x:x + w].astype(np.float32)
    src = img_bgr.astype(np.float32)
    canvas[y:y + h, x:x + w] = np.clip(roi * (1 - alpha) + src * alpha, 0, 255).astype(np.uint8)


def render_ui(video_name: str, out_path: str | Path, *, start: float = 0.0,
              end: float | None = None, output_root: str | Path = "outputs",
              progress_every: int = 500, action_sigma: float = 1.6,
              macro_sigma: float = 3.0, neutral_sad_gain: float = 0.75) -> Path:
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    s4 = v2_root / "stage4"
    timeline = json.loads((s4 / "timeline.json").read_text(encoding="utf-8"))
    clusters = timeline.get("event_clusters", [])
    atomic = {e["event_id"]: e for e in timeline.get("atomic_events", [])}
    assessments = {a["cluster_id"]: a for a in timeline.get("assessments", [])}
    vmeta = timeline.get("video_meta") or {}
    source = Path(vmeta.get("source_path", ""))
    if not source.is_file():
        raise FileNotFoundError(f"source video missing: {source}")
    fps = float(vmeta.get("fps_nominal") or FPS_DEFAULT)
    src_w, src_h = int(vmeta.get("width") or 1280), int(vmeta.get("height") or 720)
    duration = float(vmeta.get("duration_sec") or 0.0)
    # frame count from video meta or pts
    data = _load_compact_data(v2_root, int(vmeta.get("frame_count") or 0),
                              action_sigma=action_sigma, macro_sigma=macro_sigma,
                              neutral_sad_gain=neutral_sad_gain)
    pts = data["pts"]
    n_frames = len(pts)
    if end is None:
        end = duration if duration > 0 else float(pts[-1] if n_frames else 0.0)
    start_frame = max(0, int(round(start * fps)))
    end_frame = min(n_frames, int(round(end * fps))) if end is not None else n_frames
    active_idx = np.full(n_frames, -1, dtype=np.int16)
    for ci, c in enumerate(clusters):
        tr = c.get("time_range") or {}
        s, e = float(tr.get("start_sec", 0.0)), float(tr.get("end_sec", 0.0))
        f0 = max(0, int(math.floor(s * fps)))
        f1 = min(n_frames, int(math.ceil((e + 0.1) * fps)) + 1)
        for fi in range(f0, max(f0, f1)):
            prev = active_idx[fi]
            if prev < 0 or (c.get("score") or 0) >= (clusters[prev].get("score") or 0):
                active_idx[fi] = ci
    summaries: dict[int, dict[str, Any]] = {}
    for ci, c in enumerate(clusters):
        summaries[ci] = _event_summary(c, assessments.get(c.get("cluster_id")), atomic)
    base = _make_base_canvas()
    bottom_cache: dict[int | None, np.ndarray] = {}
    sub_cache: dict[int | None, tuple[np.ndarray, np.ndarray]] = {}
    pill_prefix = _text_tile("原声", 20, True, WHITE, (38, 32, 47), pad_x=0, pad_y=0)
    watermark_tile = _text_tile("行为分析 V2.0 | 候选非结论", 14, False, (240, 236, 248),
                                (32, 28, 43), pad_x=10, pad_y=6)
    yes_tile = _text_tile("是", 18, True, INK, WHITE, pad_x=0, pad_y=0)
    no_tile = _text_tile("否", 18, True, INK, WHITE, pad_x=0, pad_y=0)
    header_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    vid_mask = _rounded_mask(VID[2], VID[3], 18)

    def get_bottom(ci: int | None) -> np.ndarray:
        if ci not in bottom_cache:
            bottom_cache[ci] = _render_bottom_text(summaries.get(ci) if ci is not None and ci >= 0 else None)
        return bottom_cache[ci]

    def get_sub(ci: int | None, person_label: str) -> tuple[np.ndarray, np.ndarray]:
        key = ci if ci is not None and ci >= 0 else -1
        if key not in sub_cache:
            sub_cache[key] = _render_subtitle_tile(summaries.get(ci) if ci is not None and ci >= 0 else None,
                                                   person_label)
        return sub_cache[key]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-"]
    if abs(start) > 1e-6 or end < duration - 1e-3:
        cmd += ["-ss", f"{start:.4f}", "-t", f"{end - start:.4f}"]
    cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv.VideoCapture(str(source))
    cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)
    t0 = time.time()
    vx, vy, vw, vh = VID
    sx_m, sy_m = vw / max(src_w, 1), vh / max(src_h, 1)
    for fi in range(start_frame, end_frame):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = base.copy()
        t = float(pts[fi]) if fi < len(pts) else fi / fps
        focus_pid = data["focus_pid"][fi] if fi < len(data["focus_pid"]) else ""
        # ---- video region ----
        vid = cv.resize(frame, (vw, vh), interpolation=cv.INTER_LINEAR)
        # paste video into main area with rounded mask (only corners masked via precomputed mask, simple crop)
        roi = canvas[vy:vy + vh, vx:vx + vw]
        roi[:] = vid
        # time pill top-left inside video
        pv = np.zeros((36, 210, 3), dtype=np.uint8)
        pv[:] = (38, 32, 47)
        ph, pw = pill_prefix.shape[:2]
        pv[2:2 + ph, 10:10 + pw] = pill_prefix
        cv.putText(pv, _fmt_clock(t), (18 + pw, 26), cv.FONT_HERSHEY_SIMPLEX, 0.68,
                   (245, 242, 249), 2, cv.LINE_AA)
        _paste_alpha(canvas, pv, vx + 18, vy + 18, 0.76)
        # top-right subtle watermark (PIL-rendered Chinese, cached)
        _paste_alpha(canvas, watermark_tile, vx + vw - watermark_tile.shape[1] - 18, vy + 18, 0.62)
        # subtitle chip + strip
        ci = int(active_idx[fi]) if fi < len(active_idx) else -1
        if data.get("target_mode"):
            label_pid = data.get("focus_label") or focus_pid or "目标人物"
        else:
            label_pid = _fmt_pid(focus_pid) if focus_pid else "无"
        chip, strip = get_sub(ci if ci >= 0 else None, label_pid)
        sub_x = vx + 78
        sub_y = vy + vh - 58
        _paste_alpha(canvas, chip, sub_x, sub_y, 0.86)
        _paste_alpha(canvas, strip, sub_x + chip.shape[1] + 8, sub_y + 1, 0.82)
        # ---- action rows ----
        action_start = 242
        act = data["actions"][fi] if fi < len(data["actions"]) else np.full(len(ACTION_ROWS), np.nan)
        for i, (key, label) in enumerate(ACTION_ROWS):
            yy = action_start + i * 34
            val = float(act[i]) if i < len(act) and np.isfinite(act[i]) else 0.0
            if key == "browUp":
                lo = max(0, fi - 149)
                arr = data["actions"][lo:fi + 1, i]
                _draw_curve(canvas, 154, yy + 1, 192, 18, [(arr, PURPLE)], 0.0, 1.0)
                cv.putText(canvas, f"{val:4.2f}", (360, yy + 17), cv.FONT_HERSHEY_SIMPLEX,
                           0.62, _bgr(INK), 2, cv.LINE_AA)
                continue
            bx, bw, bh = 136, 208, 7
            by = yy + 7
            cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), _bgr(TRACK), -1)
            fill = int(np.clip(val, 0, 1) * bw)
            if fill > 0:
                cv.rectangle(canvas, (bx, by), (bx + fill, by + bh), _bgr(PURPLE), -1)
            cv.putText(canvas, f"{val:4.2f}", (360, yy + 17), cv.FONT_HERSHEY_SIMPLEX,
                       0.62, _bgr(INK), 2, cv.LINE_AA)
        # ---- body / hand gesture rows ----
        body_vals = data.get("body", np.full((n_frames, len(BODY_RAW_KEYS)), np.nan))
        brow = body_vals[fi] if fi < len(body_vals) else np.full(len(BODY_RAW_KEYS), np.nan)
        body_start = 552
        for i, (key, label) in enumerate(BODY_ROWS):
            yy = body_start + i * 32
            raw = float(brow[i]) if i < len(brow) and np.isfinite(brow[i]) else None
            if raw is None:
                cv.putText(canvas, "  --", (360, yy + 17), cv.FONT_HERSHEY_SIMPLEX, 0.58, _bgr(INK), 1, cv.LINE_AA)
                continue
            if key == "torso_lean_deg":
                norm = np.clip(abs(raw) / 25.0, 0, 1); txt = f"{raw:+5.1f}"
            elif key == "shoulder_raise":
                norm = np.clip(abs(raw) / 1.2, 0, 1); txt = f"{raw:+5.2f}"
            elif key == "head_turn_deg":
                norm = np.clip(abs(raw) / 40.0, 0, 1); txt = f"{raw:+5.1f}"
            elif key == "arm_span_ratio":
                norm = np.clip(raw / 2.5, 0, 1); txt = f"{raw:5.2f}"
            elif key == "hand_motion_speed_max":
                norm = np.clip(raw / 15.0, 0, 1); txt = f"{raw:5.1f}"
            else:
                norm = 1.0 if raw > 0.5 else 0.0; txt = None
            bx, bw, bh = 136, 208, 6
            by = yy + 8
            cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), _bgr(TEAL_TRACK), -1)
            fill = int(np.clip(norm, 0, 1) * bw)
            if fill > 0:
                cv.rectangle(canvas, (bx, by), (bx + fill, by + bh), _bgr(BODY_COLOR), -1)
            if txt is not None:
                cv.putText(canvas, txt, (360, yy + 17), cv.FONT_HERSHEY_SIMPLEX,
                           0.58, _bgr(INK), 2, cv.LINE_AA)
            else:
                tile = yes_tile if raw > 0.5 else no_tile
                canvas[yy - 2:yy - 2 + tile.shape[0], 360:360 + tile.shape[1]] = tile
        # ---- macro rows ----
        macro_start = 778
        mv = data["macro"][fi] if fi < len(data["macro"]) else np.full(len(MACRO_ROWS), np.nan)
        for i, (key, label) in enumerate(MACRO_ROWS):
            yy = macro_start + i * 32
            val = float(mv[i]) if i < len(mv) and np.isfinite(mv[i]) else 0.0
            bx, bw, bh = 108, 232, 7
            by = yy + 7
            cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), _bgr(TRACK_PINK), -1)
            fill = int(np.clip(val, 0, 1) * bw)
            if fill > 0:
                cv.rectangle(canvas, (bx, by), (bx + fill, by + bh), _bgr(PINK), -1)
            cv.putText(canvas, f"{val*100:4.1f}%", (360, yy + 17), cv.FONT_HERSHEY_SIMPLEX,
                       0.60, _bgr(INK), 2, cv.LINE_AA)
        # ---- dynamic observation line in purple header ----
        expr_parts = []
        if np.isfinite(act[0]) and float(act[0]) > 0.32:
            expr_parts.append("嘴角上扬")
        if np.isfinite(act[4]) and float(act[4]) > 0.32:
            expr_parts.append("眉部下压")
        if np.isfinite(act[1]) and float(act[1]) > 0.25:
            expr_parts.append("双唇压紧")
        if np.isfinite(act[2]) and float(act[2]) > 0.35:
            expr_parts.append("闭眼")
        if np.isfinite(act[3]) and float(act[3]) > 0.30:
            expr_parts.append("眼周收紧")
        if not expr_parts:
            expr_parts.append("面部平稳")
        body_text = "姿态平稳"
        folded = float(brow[6]) if len(brow) > 6 and np.isfinite(brow[6]) else 0.0
        if len(brow) > 5 and np.isfinite(brow[5]) and brow[5] > 0.5:
            body_text = "手触面部"
        elif len(brow) > 4 and np.isfinite(brow[4]) and brow[4] > 8.0:
            body_text = "手部动作"
        elif len(brow) > 2 and np.isfinite(brow[2]) and abs(brow[2]) > 10.0:
            body_text = "头部转动"
        elif np.isfinite(brow[0]) and abs(brow[0]) > 7.0:
            body_text = "身体前倾" if brow[0] > 0 else "身体后仰"
        elif folded > 0.5:
            body_text = "双臂收拢"
        obs_line = f"观测：{' / '.join(expr_parts[:2])} · {body_text}"
        if obs_line not in header_cache:
            header_cache[obs_line] = _text_overlay(obs_line, 16, True, (255, 242, 250))
        hb, ha = header_cache[obs_line]
        _paste_overlay(canvas, hb, ha, SIDEBAR[0] + 14 + 24, SIDEBAR[1] + 14 + 104)
        # ---- bottom text ----
        bottom = get_bottom(ci if ci >= 0 else None)
        bx0, by0 = BOTTOM[0], BOTTOM[1]
        canvas[by0 + 18:by0 + 18 + bottom.shape[0], bx0 + 12:bx0 + 12 + bottom.shape[1]] = bottom
        # ---- right eye / mouth crops ----
        fbox = data["focus_bbox"][fi] if fi < len(data["focus_bbox"]) else None
        eye_crop = mouth_crop = None
        if fbox is not None and np.isfinite(fbox).all():
            bx_a, by_a, bx_b, by_b = [int(v) for v in fbox]
            bw_f, bh_f = bx_b - bx_a, by_b - by_a
            if bw_f > 8 and bh_f > 8:
                def crop_region(xa, ya, xb, yb, dw, dh):
                    xa, ya = max(0, xa), max(0, ya)
                    xb, yb = min(frame.shape[1], xb), min(frame.shape[0], yb)
                    if xb <= xa or yb <= ya:
                        return None
                    return cv.resize(frame[ya:yb, xa:xb], (dw, dh), interpolation=cv.INTER_CUBIC)
                eye_crop = crop_region(bx_a + int(bw_f * 0.12), by_a + int(bh_f * 0.20),
                                       bx_a + int(bw_f * 0.88), by_a + int(bh_f * 0.50), 222, 112)
                mouth_crop = crop_region(bx_a + int(bw_f * 0.22), by_a + int(bh_f * 0.60),
                                         bx_a + int(bw_f * 0.80), by_a + int(bh_f * 0.96), 222, 112)
        cx0, cy0 = 1448, 812
        if eye_crop is not None:
            canvas[cy0:cy0 + 112, cx0:cx0 + 222] = eye_crop
            cv.rectangle(canvas, (cx0, cy0), (cx0 + 222, cy0 + 112), _bgr((226, 219, 240)), 1)
        if mouth_crop is not None:
            canvas[cy0 + 132:cy0 + 132 + 112, cx0:cx0 + 222] = mouth_crop
            cv.rectangle(canvas, (cx0, cy0 + 132), (cx0 + 222, cy0 + 132 + 112), _bgr((226, 219, 240)), 1)
        # labels & values to right of crops
        blink = float(act[2]) if np.isfinite(act[2]) else 0.0
        smile = float(act[0]) if np.isfinite(act[0]) else 0.0
        cv.putText(canvas, f"{blink:4.2f}", (cx0 + 398, cy0 + 34), cv.FONT_HERSHEY_SIMPLEX,
                   0.78, _bgr(INK), 2, cv.LINE_AA)
        _draw_curve(canvas, cx0 + 238, cy0 + 64, 214, 26,
                    [(data["actions"][max(0, fi - 149):fi + 1, 2], PURPLE)], 0.0, 1.0)
        cv.putText(canvas, f"{smile:4.2f}", (cx0 + 398, cy0 + 166), cv.FONT_HERSHEY_SIMPLEX,
                   0.78, _bgr(INK), 2, cv.LINE_AA)
        _draw_curve(canvas, cx0 + 238, cy0 + 196, 214, 26,
                    [(data["actions"][max(0, fi - 149):fi + 1, 0], PINK)], 0.0, 1.0)
        proc.stdin.write(canvas.tobytes())
        if progress_every and fi >= start_frame and (fi - start_frame) % progress_every == 0 and fi > start_frame:
            print(f"[render] frame {fi}/{end_frame} ({fi-start_frame} done, {time.time()-t0:.1f}s)", flush=True)
    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}")
    print(f"[render] wrote {out} in {time.time() - t0:.1f}s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render V2 analysis UI video (light lavender reference style)")
    ap.add_argument("--video-name", required=True, help="outputs/<video_name>/v2 stem")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--action-smooth-sigma", type=float, default=1.6)
    ap.add_argument("--macro-smooth-sigma", type=float, default=3.0)
    ap.add_argument("--neutral-sad-calibration", type=float, default=0.75,
                    help="display-only neutral/sadness confusion correction gain (0 disables)")
    args = ap.parse_args(argv)
    render_ui(args.video_name, args.out, start=args.start, end=args.end,
              output_root=args.output_root, action_sigma=args.action_smooth_sigma,
              macro_sigma=args.macro_smooth_sigma,
              neutral_sad_gain=args.neutral_sad_calibration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
