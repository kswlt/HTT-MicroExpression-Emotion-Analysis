"""Raw tables and visual evidence for the Huang V5 rework."""
import csv
import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np

from .config import ROOT


def _save(path, im, quality=94):
    ok, buf = cv.imencode(".jpg", im, [1, quality])
    if not ok:
        raise IOError(path)
    Path(path).write_bytes(buf.tobytes())


def _facecrop(data, im, i, margin=1.8):
    pts = data.xyz[i, :, :2]
    cx, cy = (pts[33] + pts[263]) * 0.5
    rr = max(60.0, float(np.linalg.norm(pts[33] - pts[263])) * margin)
    x0, y0 = int(max(0, cx - rr)), int(max(0, cy - rr * 0.92))
    x1, y1 = int(min(im.shape[1], cx + rr)), int(min(im.shape[0], cy + rr * 0.92))
    return im[y0:y1, x0:x1].copy()


def write_tables(data, cfg):
    out = ROOT / cfg["analysis"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data.data_dir / "metrics.csv", out / "raw_metrics.csv")
    names = data.fer_names
    with open(out / "raw_fer_scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_frame", "time_s", "valid", "shot"] + [f"raw_{k}_pct" for k in names] + [f"display_{k}_pct" for k in names])
        for i in range(data.n):
            w.writerow([i, round(i / 30, 4), int(data.valid[i]), int(data.shot[i])] +
                       [f"{data.fer_raw[i, j] * 100:.5f}" if np.isfinite(data.fer_raw[i, j]) else "" for j in range(7)] +
                       [f"{data.fer_display[i, j] * 100:.5f}" if np.isfinite(data.fer_display[i, j]) else "" for j in range(7)])
    with open(out / "face_quality.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "shot", "valid", "off_camera", "facePx", "yaw", "pitch", "roll", "quality", "lowq", "qok"])
        for i in range(data.n):
            fmt = lambda x: f"{x:.4f}" if np.isfinite(x) else ""
            w.writerow([i, round(i / 30, 4), int(data.shot[i]), int(data.valid[i]), int(data.off_camera[i]),
                        fmt(data.face_px[i]), fmt(data.yaw[i]), fmt(data.a["pitch"][i]), fmt(data.a["roll"][i]),
                        data.quality_label(i), int(data.lowq[i]), int(data.qok[i])])


def write_evidence(data, cfg, timeline, events):
    out = ROOT / cfg["analysis"]["output_dir"]
    for s in ("keyframes", "crops", "comparison", "curves"):
        (out / s).mkdir(parents=True, exist_ok=True)
    index = {}
    for e in events:
        eid = e["event_id"]
        s, p, t = e["source_start"], e["source_peak"], e["source_end"]
        if eid == "H03_two_smiles":
            picks = {"dui_peak": 923, "trough": 940, "yeshi_peak": 946}
        elif eid == "H05_compare_closes":
            picks = {"dui_921": 921, "bulianxi_1204": 1204, "close_1212": 1212}
        elif eid == "H09_fer_disgust":
            picks = {"fer_1158": 1158, "fer_1454": 1454}
        elif s is None:
            picks = {"apex": p}
        else:
            picks = {"pre": max(0, s - 7), "onset": s, "apex": p, "end": t, "after": min(data.n - 1, t + 7)}
        rows = []
        for stage, fr in picks.items():
            im = data.still(fr)
            path = out / "keyframes" / f"{eid}_{stage}_{fr:04d}.jpg"
            _save(path, im, 92)
            rows.append({"stage": stage, "frame": int(fr), "time_s": round(fr / 30, 4), "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                         "shot": int(data.shot[fr]), "valid": bool(data.valid[fr]), "qok": bool(data.qok[fr])})
        index[eid] = rows
        apex = p if p is not None else picks[next(iter(picks))]
        if data.qok[apex]:
            im = data.still(apex)
            _save(out / "crops" / f"{eid}_apex_face.jpg", _facecrop(data, im, apex), 94)
            # eye/mouth strips, same registered geometry as V5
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
    (out / "keyframes" / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    A = data.a
    # Comparison 1: the two smiles and the trough.
    poster = np.full((1080, 1920, 3), (34, 26, 46), np.uint8)
    for k, (fr, title) in enumerate([(923, "30.77s  'Dui'  smile 0.956"), (940, "31.33s  trough 0.290"), (946, "31.53s  'Ye bu shi'  smile 0.915")]):
        im = data.still(fr)
        pts = data.xyz[fr, :, :2]
        cx, cy = (pts[33] + pts[263]) * 0.5
        px = float(np.linalg.norm(pts[33] - pts[263]))
        hh = int(np.clip(px * 4.3, 340, 620)); ww = round(hh * 600 / 720)
        xx = int(max(0, min(im.shape[1] - ww, cx - ww / 2))); yy = int(max(0, min(im.shape[0] - hh, cy - hh / 2)))
        tile = cv.resize(im[yy:yy + hh, xx:xx + ww], (600, 720), interpolation=cv.INTER_CUBIC)
        x0 = 30 + k * 630
        poster[120:840, x0:x0 + 600] = tile
        cv.putText(poster, title, (x0, 82), cv.FONT_HERSHEY_SIMPLEX, 0.78, (255, 238, 245), 2, cv.LINE_AA)
        vals = f"blink {A['blink'][fr]:.2f}   jaw {A['jaw'][fr]:.2f}   press {A['press'][fr]:.2f}   FER happy {data.fer_display[fr,3]*100:.1f}%"
        cv.putText(poster, vals, (x0, 900), cv.FONT_HERSHEY_SIMPLEX, 0.62, (238, 224, 245), 1, cv.LINE_AA)
    cv.putText(poster, "Two smiles, one trough: 0.956 -> 0.290 -> 0.915 over 23 frames (0.767 s); FER stays ~100%.", (30, 970), cv.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv.LINE_AA)
    cv.putText(poster, "Visible action structure, not a verdict on whether she meant 'yes'.", (30, 1025), cv.FONT_HERSHEY_SIMPLEX, 0.68, (205, 190, 220), 1, cv.LINE_AA)
    _save(out / "comparison" / "H03_dui_yeshi_smiles.jpg", poster, 94)
    # Comparison 2: closed eyes with smile vs flat mouth.
    poster = np.full((1080, 1920, 3), (34, 26, 46), np.uint8)
    for k, (fr, title, sub) in enumerate([(921, "30.70s  'Dui' + closed eyes", "smile 0.950 | eyeBlink 0.717 | EAR 0.041 | FER happy 99.8%"),
                                          (1204, "40.13s  'Bu lianxi le' + closed eyes", "smile 0.000 | eyeBlink 0.793 | EAR 0.027 | FER neutral 99.6%")]):
        im = data.still(fr)
        pts = data.xyz[fr, :, :2]
        cx, cy = (pts[33] + pts[263]) * 0.5
        px = float(np.linalg.norm(pts[33] - pts[263]))
        hh = int(np.clip(px * 4.6, 380, 680)); ww = round(hh * 800 / 720)
        xx = int(max(0, min(im.shape[1] - ww, cx - ww / 2))); yy = int(max(0, min(im.shape[0] - hh, cy - hh / 2)))
        tile = cv.resize(im[yy:yy + hh, xx:xx + ww], (800, 720), interpolation=cv.INTER_CUBIC)
        x0 = 40 + k * 880
        poster[110:830, x0:x0 + 800] = tile
        cv.putText(poster, title, (x0, 76), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 238, 245), 2, cv.LINE_AA)
        cv.putText(poster, sub, (x0, 900), cv.FONT_HERSHEY_SIMPLEX, 0.66, (238, 224, 245), 1, cv.LINE_AA)
    cv.putText(poster, "Same visible action (eyes closed), different mouth; neither is proof of an inner state.", (50, 980), cv.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv.LINE_AA)
    cv.putText(poster, "FER reference: 99.8% happy vs 99.6% neutral - a classifier appearance, not a ruler of feeling.", (50, 1030), cv.FONT_HERSHEY_SIMPLEX, 0.66, (205, 190, 220), 1, cv.LINE_AA)
    _save(out / "comparison" / "H05_dui_vs_bulianxi_closes.jpg", poster, 94)
    # Curves (raw action coefficients; 30 fps).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, lo, hi, marks in [("dui_yeshi_888_960", 888, 960, [923, 940, 946]), ("long_close_1195_1220", 1195, 1220, [1204, 1206, 1212]),
                                ("source_overview_0_2122", 0, 2122, [923, 946, 1158, 1204, 1454, 1832])]:
        fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
        fs = np.arange(lo, hi)
        for n, (key, col) in enumerate([("smile", "#e3356b"), ("blink", "#7054db"), ("press", "#b06a2e"), ("jaw", "#1f9d8f")]):
            ax[n].plot(fs / 30.0, A[key][lo:hi], color=col, lw=1.8)
            ax[n].set_ylabel(key, rotation=0, labelpad=18)
            for m in marks:
                ax[n].axvline(m / 30.0, color="#b9a7cf", lw=0.7, ls="--", alpha=0.7)
            ax[n].grid(alpha=0.25)
        ax[3].set_xlabel("source time (s) · 30 fps")
        fig.suptitle("Huang Tingting V5 · raw action coefficients · " + name)
        fig.tight_layout()
        fig.savefig(out / "curves" / f"{name}.png", dpi=120)
        plt.close(fig)
    return {"keyframes": index}

