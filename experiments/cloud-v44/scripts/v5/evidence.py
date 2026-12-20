"""Write raw/derived tables and visual evidence (full-res keyframes, crops, comparison, curves)."""
import csv
import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from .config import ROOT


def _save(path, im, quality=94):
    ok, buf = cv.imencode(".jpg", im, [1, quality])
    if not ok:
        raise IOError(f"encode failed: {path}")
    Path(path).write_bytes(buf.tobytes())


def write_tables(data, baseline, temporal, cfg, timeline, events):
    out = ROOT / cfg["analysis"]["output_dir"]
    # 1. raw measurements are carried over byte-for-byte from the immutable Li90 metrics.
    shutil.copyfile(data.data_dir / "metrics.csv", out / "raw_metrics.csv")
    # 2. raw and displayed FER scores as actually cached; no re-invention.
    names = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
    with open(out / "raw_fer_scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_frame", "time_s", "valid", "shot"] + [f"raw_{k}_pct" for k in names] + [f"display_{k}_pct" for k in names])
        for i in range(data.n):
            w.writerow([i, round(i / data.fps, 4), int(data.valid[i]), int(data.shot[i])] +
                       [f"{data.fer_raw[i, j] * 100:.5f}" if np.isfinite(data.fer_raw[i, j]) else "" for j in range(7)] +
                       [f"{data.fer_display[i, j] * 100:.5f}" if np.isfinite(data.fer_display[i, j]) else "" for j in range(7)])
    # 3. face quality/gating for each frame, including off-camera and missing rows (no zeros faked).
    c0, c1 = [int(x * data.fps) for x in cfg["analysis"]["core_window"]]
    k0, k1 = [int(x * data.fps) for x in cfg["analysis"]["contrast_window"]]
    with open(out / "face_quality.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "shot", "valid", "off_camera", "facePx", "yaw", "pitch", "roll", "quality", "lowq", "qok", "in_core", "in_contrast"])
        for i in range(data.n):
            fmt = lambda x: f"{x:.4f}" if np.isfinite(x) else ""
            w.writerow([i, round(i / data.fps, 4), int(data.shot[i]), int(data.valid[i]), int(data.off_camera[i]),
                        fmt(data.face_px[i]), fmt(data.yaw[i]), fmt(data.a["pitch"][i]), fmt(data.a["roll"][i]),
                        data.quality_label(i), int(data.lowq[i]), int(data.qok[i]), int(c0 <= i < c1), int(k0 <= i < k1)])
    # 4. audio_features.csv is produced by audio_analysis.py; registration only if present.
    audio_ok = (out / "audio_features.csv").is_file()
    return {"raw_metrics": "raw_metrics.csv", "raw_fer_scores": "raw_fer_scores.csv", "face_quality": "face_quality.csv",
            "audio_features": "audio_features.csv" if audio_ok else None}


def _facecrop(data, im, i, margin=1.65):
    pts = data.xyz[i, :, :2]
    cx, cy = (pts[33] + pts[263]) * 0.5
    rr = max(60.0, float(np.linalg.norm(pts[33] - pts[263])) * margin)
    x0, y0 = int(max(0, cx - rr)), int(max(0, cy - rr * 0.92))
    x1, y1 = int(min(im.shape[1], cx + rr)), int(min(im.shape[0], cy + rr * 0.92))
    return im[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def write_evidence(data, temporal, cfg, timeline, events):
    out = ROOT / cfg["analysis"]["output_dir"]
    for sub in ("keyframes", "crops", "comparison", "curves"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    by = {e["event_id"]: e for e in events}
    # 5-stage keyframes for all non-derived events. For cut-limited events, note the transition frame.
    kf_index = {}
    for e in events:
        eid = e["event_id"]
        if eid == "E06_compare":
            continue
        s, p, t = e["source_start"], e["source_peak"], e["source_end"]
        picks = {
            "pre": max(0, s - 7), "onset": s, "apex": p, "end": t, "after": min(data.n - 1, t + 7),
        }
        rows = []
        for stage, fr in picks.items():
            im = data.still(fr)
            path = out / "keyframes" / f"{eid}_{stage}_{fr:04d}.jpg"
            _save(path, im, 92)
            rows.append({"stage": stage, "frame": int(fr), "time_s": round(fr / data.fps, 4), "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                         "shot": int(data.shot[fr]), "valid": bool(data.valid[fr]), "qok": bool(data.qok[fr])})
        kf_index[eid] = rows
        # crops around the face, plus registered eye/mouth crops at the apex
        apex = p
        im = data.still(apex)
        crop, box = _facecrop(data, im, apex)
        _save(out / "crops" / f"{eid}_apex_face.jpg", crop, 94)
        if data.qok[apex]:
            # same geometry as UI: eye/mouth strips
            import math
            pts = data.xyz[apex, :, :2]
            a, b = pts[33], pts[263]
            ang = math.degrees(math.atan2(*(b - a)[::-1]))
            eyes = (a + b) * 0.5
            mouth = (pts[61] + pts[291]) * 0.5
            for nm, ctr, length in [("eyes", eyes, max(144, np.linalg.norm(b - a) * 1.64)), ("mouth", mouth, max(119, np.linalg.norm(pts[61] - pts[291]) * 2.38))]:
                mat = cv.getRotationMatrix2D(tuple(ctr), ang, 330 / length)
                mat[:, 2] += np.array([165, 68]) - ctr
                z = cv.warpAffine(im, mat, (330, 136), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
                _save(out / "crops" / f"{eid}_apex_{nm}.jpg", z, 94)
    (out / "keyframes" / "index.json").write_text(json.dumps(kf_index, ensure_ascii=False, indent=1), encoding="utf-8")
    # A labelled comparison poster (two frozen frames + raw action values; not a new occurrence).
    left, right = 1309, 2368
    a = data.a
    poster = np.full((1080, 1920, 3), (34, 26, 46), np.uint8)
    for k, (fr, title) in enumerate([(left, "43.63 秒 · 先闭眼，后短笑"), (right, "78.93 秒 · 眼睛还睁着，笑开")]):
        im = data.still(fr)
        pts = data.xyz[fr, :, :2]
        cx, cy = (pts[33] + pts[263]) * 0.5
        px = float(np.linalg.norm(pts[33] - pts[263]))
        hh = int(np.clip(px * 4.4, 360, 650))
        ww = round(hh * 800 / 720)
        xx = int(max(0, min(im.shape[1] - ww, cx - ww / 2)))
        yy = int(max(0, min(im.shape[0] - hh, cy - hh / 2)))
        crop = cv.resize(im[yy:yy + hh, xx:xx + ww], (800, 720), interpolation=cv.INTER_CUBIC)
        x0 = 60 + k * 900
        poster[150:150 + 720, x0:x0 + 800] = crop
        cv.putText(poster, title, (x0, 105), cv.FONT_HERSHEY_SIMPLEX, 0.95, (255, 238, 245), 2, cv.LINE_AA)
        vals = f"闭眼 {a['blink'][fr]:.2f}   嘴角 {a['smile'][fr]:.2f}   双唇压紧 {a['press'][fr]:.2f}   下颌 {a['jaw'][fr]:.2f}"
        cv.putText(poster, vals, (x0, 930), cv.FONT_HERSHEY_SIMPLEX, 0.72, (238, 224, 245), 2, cv.LINE_AA)
    cv.putText(poster, "同一人物，两次笑意的动作结构不同；回放不等于新发生的事件。", (60, 1010), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv.LINE_AA)
    _save(out / "comparison" / "E03_1309_vs_E05_2368.jpg", poster, 94)
    # Curves (real values; 30 fps frames).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, lo, hi, marks in [("core_34_52", c0 := 1020, 1560, [1224, 1285, 1306, 1330, 1354, 1439, 1465]),
                                ("contrast_78_81", 2340, 2430, [2359, 2368, 2411])]:
        fig, ax = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
        fs = np.arange(lo, hi)
        for n, (key, col) in enumerate([("smile", "#e3356b"), ("blink", "#7054db"), ("press", "#b06a2e"), ("jaw", "#1f9d8f")]):
            ax[n].plot(fs / 30.0, a[key][lo:hi], color=col, lw=2)
            ax[n].set_ylabel(key, rotation=0, labelpad=18)
            for m in marks:
                ax[n].axvline(m / 30.0, color="#b9a7cf", lw=0.6, ls="--", alpha=0.7)
            ax[n].grid(alpha=0.25)
        ax[3].set_xlabel("source time (s) · frames 30 fps")
        fig.suptitle(f"Li Yitong · raw action coefficients · {name.replace('_', ' ')}")
        fig.tight_layout()
        fig.savefig(out / "curves" / f"{name}.png", dpi=130)
        plt.close(fig)
    return {"keyframes": kf_index, "comparison": "comparison/E03_1309_vs_E05_2368.jpg"}
