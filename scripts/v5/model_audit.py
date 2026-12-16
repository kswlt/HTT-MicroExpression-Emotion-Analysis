#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V5 模型审计：OpenCV Zoo FER（MobileFaceNet 2022july）+ MediaPipe Face Landmarker。

只读旧脚本/旧成片/旧数据；只写：
  output/V5/20261217_0450_li_core/model_audit.md
  output/V5/20261217_0450_li_core/model_audit.json
可选裁片（复核用）：tmp/v5/model_audit/
不安装依赖、不联网、不上传、不重跑全片 FER，只对关键帧独立重算。

运行（在项目根目录）：
  .venv/Scripts/python scripts/v5/model_audit.py
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax

cv.setNumThreads(3)

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # cv2 在 Windows 中文路径的 ONNX/视频读写用相对路径更稳


def relpath(p) -> str:
    return os.path.relpath(str(p), str(ROOT))


DATA = ROOT / "output/20261216_142907_li90c"
DATA_NEXT = ROOT / "output/20261216_150156_liNext"
PUB = ROOT / "publish/Li90Plus"
ASK = ROOT / "publish/LiAsk"
LI4 = ROOT / "publish/Li4"
MODELS = ROOT / "models"
OUT = ROOT / "output/V5/20261217_0450_li_core"
TMP = ROOT / "tmp/v5/model_audit"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

FER_V3 = MODELS / "fer_v3.onnx"
FER_BAD = MODELS / "fer.onnx"
FER_ALT = ROOT / "tmp/fer-alt.onnx"
LANDMARKER = MODELS / "face_landmarker.task"

EXPECTED_FER_SHA256 = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"
EXPECTED_FER_SIZE = 4791892
EXPECTED_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
EXPECTED_LANDMARKER_SIZE = 3758596

CLASSES = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
CLASSES_OFFICIAL = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
CN = {"anger": "愤怒", "disgust": "厌恶", "fear": "恐惧", "happiness": "喜悦", "neutral": "中性", "sadness": "悲伤", "surprise": "惊讶"}

REF = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)

TEST_FRAMES = [1108, 1215, 1226, 1270, 1282, 1285, 1295, 1305, 1309, 1312, 1315, 1316, 2356, 2368, 2412]
MP_FRAMES = [1108, 1226, 1270, 1309, 1316, 2368, 2412]
BLUR_FRAMES = [1215, 1226, 1270, 1282, 1295, 1305, 1309, 1312, 1315, 2356, 2368, 2412]
SENS_FRAMES = [1226, 1270, 1309, 1316, 2368, 2412]
ALL_FRAMES = sorted(set(TEST_FRAMES) | set(MP_FRAMES) | set(BLUR_FRAMES) | set(SENS_FRAMES))
KEY_CHANNELS = [
    "mouthSmileLeft", "mouthSmileRight", "jawOpen",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
    "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthStretchLeft", "mouthStretchRight",
]
AUDIT_DATE = "2026-12-17"
AUDIT_NOTE = "只读旧数据；仅关键帧独立重算；未安装新依赖；未联网、未上传。"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rnd(x, nd: int = 6):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(v):
        return None
    return round(v, nd)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def fmt(x, nd: int = 2, dash: str = "—") -> str:
    if x is None:
        return dash
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return dash
    return f"{v:.{nd}f}"


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("\n", " ") for c in row) + " |")
    return "\n".join(out)


def official_face_align_M(lm5: np.ndarray, ref: np.ndarray = REF) -> np.ndarray:
    """移植 opencv_zoo facial_fer_model.FaceAlignment.__findNonreflectiveSimilarity。
    返回 camera(5pts) -> template 的 2x3 矩阵（与官方 get_similarity_transform_for_cv2 一致）。"""
    uv = np.asarray(lm5, dtype=np.float64)
    xy = np.asarray(ref, dtype=np.float64)
    m = xy.shape[0]
    x = xy[:, 0].reshape(-1, 1)
    y = xy[:, 1].reshape(-1, 1)
    tmp1 = np.hstack((x, y, np.ones((m, 1)), np.zeros((m, 1))))
    tmp2 = np.hstack((y, -x, np.zeros((m, 1)), np.ones((m, 1))))
    X = np.vstack((tmp1, tmp2))
    U = np.vstack((uv[:, 0].reshape(-1, 1), uv[:, 1].reshape(-1, 1)))
    r = np.linalg.lstsq(X, U, rcond=-1)[0].squeeze()
    sc, ss, tx, ty = r
    Tinv = np.array([[sc, -ss, 0.0], [ss, sc, 0.0], [tx, ty, 1.0]], dtype=np.float64)
    T = np.linalg.inv(Tinv)
    T[:, 2] = np.array([0.0, 0.0, 1.0])
    return T[:, 0:2].T.copy()


def coords5(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.array(
        [p[[33, 133, 159, 145]].mean(axis=0), p[[263, 362, 386, 374]].mean(axis=0), p[1], p[61], p[291]],
        dtype=np.float64,
    )[:, :2]


def code_similarity_Q(points: np.ndarray):
    points = np.asarray(points, dtype=np.float64)
    dx = REF - REF.mean(0)
    dy = points - points.mean(0)
    u, s, v = np.linalg.svd(dx.T @ dy)
    return (u @ v) * (s.sum() / np.sum(dx ** 2))


def warp_from_points(im: np.ndarray, points: np.ndarray):
    points = np.asarray(points, dtype=np.float64)
    Q = code_similarity_Q(points)
    M = np.column_stack((Q.T, points.mean(0) - REF.mean(0) @ Q))
    tile = cv.warpAffine(im, M, (112, 112), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    return tile, M, Q


def align_frame(im: np.ndarray, p: np.ndarray):
    points = coords5(p)
    tile, M, Q = warp_from_points(im, points)
    return tile, M, Q, points


def read_frames(path: Path, ids):
    ids = set(int(i) for i in ids)
    mx = max(ids)
    cap = cv.VideoCapture(relpath(path))
    frames = {}
    for i in range(mx + 1):
        ok, im = cap.read()
        if not ok:
            cap.release()
            raise IOError(f"decode failed at frame {i}")
        if i in ids:
            frames[i] = im.copy()
    cap.release()
    return frames


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def smooth_by_shot(raw: np.ndarray, valid: np.ndarray, shot: np.ndarray, sigma=1.65, radius=4):
    out = raw.copy()
    idx = np.flatnonzero(valid)
    parts = np.split(idx, np.where((np.diff(idx) > 1) | (np.diff(shot[idx]) != 0))[0] + 1)
    for run in parts:
        if len(run) == 0:
            continue
        out[run] = gaussian_filter1d(raw[run], sigma, axis=0, radius=radius, mode="nearest")
    out /= out.sum(1, keepdims=True)
    return out, parts


def ui_permille(frac: np.ndarray):
    """复刻 scripts/focus/plus.py 的 val()：x1000 截断 + 最大余数法补到 1000。"""
    a = 1000.0 * np.asarray(frac, dtype=np.float64)
    v = a.astype(np.int64)
    k = 1000 - int(v.sum())
    if k > 0:
        v[np.argsort(v - a)[:k]] += 1
    elif k < 0:
        v[np.argsort(v - a)[:k]] -= 1
    return v


def main():
    t0 = time.time()
    J = {
        "schema": "v5-model-audit-1",
        "audit_date": AUDIT_DATE,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": {
            "clip": "output/20261216_142907_li90c/source.mp4",
            "frames": 2700,
            "fps": 30,
            "seconds": 90,
            "subject": "李艺彤（ROI 内被跟踪者；仅关键段复核，未做人脸识别）",
            "fer_model": "models/fer_v3.onnx（官方 2022july MobileFaceNet，本地重命名）",
            "landmark_model": "models/face_landmarker.task",
            "writes": [
                "output/V5/20261217_0450_li_core/model_audit.md",
                "output/V5/20261217_0450_li_core/model_audit.json",
                "tmp/v5/model_audit/*（可选复核裁片，非交付）",
            ],
            "note": AUDIT_NOTE,
        },
        "environment": {},
        "models": {},
        "preprocess": {},
        "mediapipe": {},
        "postprocess": {},
        "data": {},
        "tested_frames": [],
        "checks": [],
        "blur_tests": {},
        "sensitivity": {},
        "continuation": {},
        "findings": [],
        "limits": [],
        "unresolved": [],
        "model_selection": {},
        "references": {},
    }

    def has_module(name):
        try:
            return importlib.util.find_spec(name) is not None
        except Exception:
            return False

    import mediapipe as mp

    disk = shutil.disk_usage(str(ROOT))
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cv2": cv.__version__,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "mediapipe": getattr(mp, "__version__", "unknown"),
        "modules_present": {m: has_module(m) for m in ["torch", "torchvision", "tensorflow", "onnxruntime", "onnx", "feat", "libreface", "hsemotion", "emotiefflib", "dlib"]},
        "cmake": shutil.which("cmake"),
        "g++": shutil.which("g++"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "disk_free_gb": round(disk.free / 1024 ** 3, 1),
        "requirements_top": [ln.strip() for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")],
        "models_dir": [{"name": p.name, "size": p.stat().st_size} for p in sorted(MODELS.iterdir()) if p.is_file()],
        "note": "本审计未安装任何新依赖；modules_present=False 表示当前 .venv 未安装。",
    }
    J["environment"] = env
    print("[env] cv2", env["cv2"], "numpy", env["numpy"], "scipy", env["scipy"], "mediapipe", env["mediapipe"])

    # ---------------- models
    fv3_bytes = FER_V3.read_bytes()
    fer_bytes = FER_BAD.read_bytes()
    fv3_sha = hashlib.sha256(fv3_bytes).hexdigest()
    bad_sha = hashlib.sha256(fer_bytes).hexdigest()
    lm_sha = sha256_file(LANDMARKER)
    bad_is_prefix = fv3_bytes[: len(fer_bytes)] == fer_bytes
    missing_tail = len(fv3_bytes) - len(fer_bytes)

    def candidate_matches(path: Path):
        return path.exists() and path.stat().st_size == EXPECTED_FER_SIZE and sha256_file(path) == EXPECTED_FER_SHA256

    matching_candidates = [str(p.relative_to(ROOT)).replace("\\", "/") for p in [FER_BAD, FER_ALT, FER_V3] if candidate_matches(p)]

    bad_load_error = None
    bad_loadable = False
    try:
        cv.dnn.readNetFromONNX(relpath(FER_BAD))
        bad_loadable = True
    except Exception as e:
        bad_load_error = str(e).strip().replace("\n", " ")[:300]

    net = cv.dnn.readNetFromONNX(relpath(FER_V3))
    layer_names = list(net.getLayerNames())
    output_names = list(net.getUnconnectedOutLayersNames())
    io_probe_shape = None
    io_probe_error = None
    try:
        net.setInput(np.zeros((1, 3, 112, 112), dtype=np.float32))
        io_probe_shape = list(net.forward().shape)
    except Exception as e:
        io_probe_error = str(e)[:200]

    alt_sha = sha256_file(FER_ALT) if FER_ALT.exists() else None
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    src_sha = sha256_file(DATA / "source.mp4")
    input_li90c = ROOT / "input/li90c.mp4"
    input_sha = sha256_file(input_li90c) if input_li90c.exists() else None

    J["models"] = {
        "fer_v3": {
            "local_path": "models/fer_v3.onnx", "size": len(fv3_bytes), "sha256": fv3_sha,
            "official_file": "facial_expression_recognition_mobilefacenet_2022july.onnx",
            "official_lfs_oid": EXPECTED_FER_SHA256, "official_lfs_size": EXPECTED_FER_SIZE,
            "matches_official": fv3_sha == EXPECTED_FER_SHA256 and len(fv3_bytes) == EXPECTED_FER_SIZE,
            "loadable": True, "layer_count": len(layer_names), "input_name_present": "data" in layer_names,
            "output_names": output_names, "forward_output_shape": io_probe_shape, "forward_probe_error": io_probe_error,
            "architecture": "MobileFaceNet 主干；Progressive Teacher 方法；7 类表情分类（官方 README）",
            "official_eval": "RAF-DB accuracy 88.27%（官方 README；不同数据/任务，不是校准，也不是本片准确率）",
            "license": "Apache-2.0（README 声明目录文件；仓库根 LICENSE 为 Apache-2.0）",
            "used": True,
            "note": "measure_li.py / measure_next.py 的候选列表中唯一通过 size+sha256 且被选中的主模型。",
        },
        "fer_bad": {
            "local_path": "models/fer.onnx", "size": len(fer_bytes), "sha256": bad_sha,
            "loadable": bad_loadable, "load_error": bad_load_error,
            "exact_prefix_of_fer_v3": bool(bad_is_prefix),
            "prefix_bytes": len(fer_bytes) if bad_is_prefix else None,
            "missing_tail_bytes": missing_tail if bad_is_prefix else None,
            "matches_official": bad_sha == EXPECTED_FER_SHA256, "used": False,
            "note": "不是官方 2022july 模型：大小/SHA 均不符；实测恰为 fer_v3.onnx 的前 4,101,977 字节，末尾 689,915 字节缺失，cv2.dnn 解析失败。现有脚本因 size+hash 门禁自动排除；未用于任何读数。",
        },
        "fer_alt": {
            "local_path": "tmp/fer-alt.onnx", "exists": FER_ALT.exists(),
            "size": FER_ALT.stat().st_size if FER_ALT.exists() else None,
            "sha256": alt_sha, "same_as_fer_v3": alt_sha == EXPECTED_FER_SHA256, "used": False,
            "note": "measure_li.py 的备份候选；当前 models/fer_v3.onnx 校验通过，故未触发回退复制。",
        },
        "face_landmarker": {
            "local_path": "models/face_landmarker.task", "size": LANDMARKER.stat().st_size,
            "sha256": lm_sha, "expected_sha256": EXPECTED_LANDMARKER_SHA256,
            "matches_meta_model": lm_sha == meta.get("model"), "used": True,
            "note": "meta.json 的 model 字段记录的就是此 SHA256；本次关键帧重跑与缓存一致。",
        },
        "gate_candidates_matching_size_and_sha": matching_candidates,
        "gate_note": "measure_li.py: models=[p for p in (fer.onnx, tmp/fer-alt.onnx, fer_v3.onnx) if size==4791892 and sha256==4f6130...]；fer.onnx 被排除。",
    }

    # ---------------- data
    A = np.genfromtxt(DATA / "metrics.csv", names=True, delimiter=",")
    n = len(A)
    valid = A["valid"].astype(int) == 1
    xyz = np.fromfile(DATA / "xyz.bin", dtype="<f4").reshape(-1, 478, 3)
    assert len(xyz) == n
    rows = read_csv_rows(PUB / "逐帧表情分布.csv")
    assert len(rows) == n
    sc = np.load(PUB / "scores.npy")
    assert sc.shape == (n, 7)
    raw = np.full((n, 7), np.nan, dtype=np.float64)
    disp = np.full((n, 7), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        rv = [row.get(f"raw_{k}_%", "") for k in CLASSES]
        dv = [row.get(f"display_{k}_%", "") for k in CLASSES]
        if all(x != "" for x in rv):
            raw[i] = np.array([float(x) for x in rv], dtype=np.float64) / 100.0
        if all(x != "" for x in dv):
            disp[i] = np.array([float(x) for x in dv], dtype=np.float64) / 100.0

    time_err = float(np.max(np.abs(A["time"] - np.arange(n) / 30.0)))
    frame_seq_ok = bool(np.all(A["frame"].astype(int) == np.arange(n)))
    J["data"]["video"] = {
        "source_sha256": src_sha, "input_li90c_sha256": input_sha, "meta_sha256": meta.get("sha256"),
        "source_matches_meta": src_sha == meta.get("sha256"),
        "input_matches_source": input_sha == src_sha if input_sha else None,
        "meta_n": meta.get("n"), "meta_fps": meta.get("fps"), "meta_W": meta.get("W"), "meta_H": meta.get("H"),
        "metrics_rows": n, "time_is_i_over_30": time_err < 1e-6, "max_time_err": time_err,
        "frame_sequence_ok": frame_seq_ok, "first_time": float(A["time"][0]), "last_time": float(A["time"][-1]),
    }
    idx_valid = np.flatnonzero(valid)
    invalid_raw_nonempty = int(sum(1 for i in np.flatnonzero(~valid) if any(rows[i][f"raw_{k}_%"] != "" for k in CLASSES)))
    invalid_disp_nonempty = int(sum(1 for i in np.flatnonzero(~valid) if any(rows[i][f"display_{k}_%"] != "" for k in CLASSES)))
    valid_raw_missing = int(sum(1 for i in idx_valid if any(rows[i][f"raw_{k}_%"] == "" for k in CLASSES)))
    valid_disp_missing = int(sum(1 for i in idx_valid if any(rows[i][f"display_{k}_%"] == "" for k in CLASSES)))
    npy_nan_invalid = bool(np.isnan(sc[~valid]).all())
    npy_finite_valid = bool(np.isfinite(sc[valid]).all())
    npy_zero_invalid = int((sc[~valid] == 0).sum())
    invalid_total = int((~valid).sum())
    no_roi = int((A["shot"] < 0).sum())
    inside_roi = int((A["shot"] >= 0).sum())
    detection_fail_in_roi = int(((A["shot"] >= 0) & (~valid)).sum())
    J["data"]["validity"] = {
        "frames": n, "valid": int(valid.sum()), "invalid": invalid_total, "no_roi_frames": no_roi,
        "frames_in_shots": inside_roi, "detection_fail_inside_roi": detection_fail_in_roi,
        "valid_pct": rnd(valid.sum() / n * 100, 3),
        "invalid_raw_nonempty": invalid_raw_nonempty, "invalid_display_nonempty": invalid_disp_nonempty,
        "valid_raw_missing": valid_raw_missing, "valid_display_missing": valid_disp_missing,
        "scores_npy_nan_invalid": npy_nan_invalid, "scores_npy_finite_valid": npy_finite_valid,
        "scores_npy_zero_invalid_cells": npy_zero_invalid,
        "raw_nonfinite_valid_cells": int((~np.isfinite(raw[valid])).sum()),
        "display_nonfinite_valid_cells": int((~np.isfinite(disp[valid])).sum()),
        "conclusion": "有效帧外均为空/NaN；检测失败没有按 0 计分，平滑也没有用 0 填充。",
    }
    J["data"]["shots"] = [
        {"shot": j, "start": int(s[0]), "end": int(s[1]), "roi_xywh": [int(v) for v in s[2:6]], "label": s[6]}
        for j, s in enumerate(meta["shots"])
    ]

    # ---------------- alignment all-frame geometry
    detQ = []
    bad_order = 0
    e1_lt_e2 = 0
    mouth_order_ok = 0
    for i in idx_valid:
        p = xyz[i, :, :2].astype(np.float64)
        pts = coords5(p)
        detQ.append(float(np.linalg.det(code_similarity_Q(pts))))
        e1 = p[[33, 133, 159, 145], 0].mean()
        e2 = p[[263, 362, 386, 374], 0].mean()
        if e1 < e2:
            e1_lt_e2 += 1
        mouth_ok = bool(p[61, 0] < p[291, 0] and p[61, 1] > p[1, 1] and p[291, 1] > p[1, 1])
        if mouth_ok:
            mouth_order_ok += 1
        if not (e1 < e2 and mouth_ok):
            bad_order += 1
    detQ = np.asarray(detQ)
    J["data"]["alignment_geometry_all_valid"] = {
        "n_valid": int(valid.sum()), "det_Q_min": rnd(detQ.min(), 6), "det_Q_max": rnd(detQ.max(), 6),
        "negative_det_count": int((detQ < 0).sum()), "eye_group_left_before_right_count": e1_lt_e2,
        "mouth_corners_below_nose_and_ordered_count": mouth_order_ok, "bad_order_count": bad_order,
        "expectation": "5 点顺序为 受试者右眼（画面左）、左眼（画面右）、鼻尖、右嘴角（画面左）、左嘴角（画面右）；与官方模板点序一致。",
    }

    # ---------------- decode + align
    print("[decode] reading frames up to", max(ALL_FRAMES), "...")
    frames = read_frames(DATA / "source.mp4", ALL_FRAMES)
    print("[decode] done,", len(frames), "frames kept")
    tiles = {}
    key_align = {}
    for i in TEST_FRAMES:
        p = xyz[i, :, :2].astype(np.float64)
        tile, M, Q, pts = align_frame(frames[i], p)
        tiles[i] = tile
        M3 = np.vstack([M, [0.0, 0.0, 1.0]])
        Minv = np.linalg.inv(M3)[:2]
        proj = cv.transform(pts[None], np.vstack([Minv, [0.0, 0.0, 1.0]]))[0][:, :2]
        err = np.linalg.norm(proj - REF, axis=1)
        wrong = cv.transform(pts[None], M)[0]
        wrong_err = np.linalg.norm(wrong - REF, axis=1)
        Moff = official_face_align_M(pts)
        Mdiff = float(np.max(np.abs(Minv - Moff)))
        tile_off = cv.warpAffine(frames[i], Moff, (112, 112))
        pix = np.abs(tile_off.astype(np.int16) - tile.astype(np.int16))
        key_align[str(i)] = {
            "frame": i, "time_s": rnd(A["time"][i], 6), "det_Q": rnd(np.linalg.det(Q), 6),
            "residual_mean_px": rnd(err.mean(), 3), "residual_max_px": rnd(err.max(), 3),
            "residual_per_point_px": [rnd(v, 3) for v in err],
            "wrong_direction_mean_px": rnd(wrong_err.mean(), 1),
            "official_solver_max_abs_diff": rnd(Mdiff, 12),
            "official_crop_pixel_max_abs_diff": int(pix.max()),
            "official_crop_pixel_mean_abs_diff": rnd(pix.mean(), 6),
            "five_points_xy": [[rnd(v, 3) for v in q] for q in pts],
        }
        cv.imwrite(relpath(TMP / f"tile_{i}.png"), tile)
        if i in (1108, 1226, 1270, 1309, 1316, 2368, 2412):
            cv.imwrite(relpath(TMP / f"tile_{i}_flip.png"), cv.flip(tile, 1))
    tile_ids = [1108, 1226, 1270, 1285, 1295, 1305, 1309, 1312, 1315, 1316, 2356, 2368, 2412]
    sheet_rows = []
    for r0 in range(0, len(tile_ids), 5):
        cells = []
        for i in tile_ids[r0:r0 + 5]:
            im = cv.resize(tiles[i], (224, 224), interpolation=cv.INTER_CUBIC)
            cv.rectangle(im, (0, 0), (96, 24), (20, 20, 20), -1)
            cv.putText(im, f"F{i}", (5, 18), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
            cells.append(im)
        while len(cells) < 5:
            cells.append(np.zeros((224, 224, 3), dtype=np.uint8))
        sheet_rows.append(np.hstack(cells))
    cv.imwrite(relpath(TMP / "aligned_contact_sheet.jpg"), np.vstack(sheet_rows), [int(cv.IMWRITE_JPEG_QUALITY), 95])
    for i in (1254, 1309, 1316, 2348, 2368, 2412, 2460):
        if i in frames:
            cv.imwrite(relpath(TMP / f"frame_{i}.jpg"), frames[i][::2, ::2], [int(cv.IMWRITE_JPEG_QUALITY), 92])
    J["preprocess"]["crops_dir"] = "tmp/v5/model_audit/"
    res_means = [v["residual_mean_px"] for v in key_align.values()]
    res_maxs = [v["residual_max_px"] for v in key_align.values()]
    wrong_means = [v["wrong_direction_mean_px"] for v in key_align.values()]
    J["preprocess"]["alignment_check"] = {
        "frames": key_align, "all_valid_det_positive": bool((detQ > 0).all()),
        "residual_mean_range_px": [rnd(min(res_means), 3), rnd(max(res_means), 3)],
        "residual_max_range_px": [rnd(min(res_maxs), 3), rnd(max(res_maxs), 3)],
        "wrong_direction_mean_range_px": [rnd(min(wrong_means), 1), rnd(max(wrong_means), 1)],
        "official_solver_max_abs_diff_all": rnd(max(v["official_solver_max_abs_diff"] for v in key_align.values()), 12),
        "official_crop_pixel_max_abs_diff_all": int(max(v["official_crop_pixel_max_abs_diff"] for v in key_align.values())),
        "note": "残差是 5 点相似变换的最小二乘残差（眼/鼻/嘴角不可能被 4 自由度相似变换同时完全对齐），不是错位；反向 warp 的平均误差达 1,300~4,500 px，证明 WARP_INVERSE_MAP 方向正确。",
    }

    # ---------------- inference
    def logits_of(tile: np.ndarray) -> np.ndarray:
        blob = cv.dnn.blobFromImage(tile, scalefactor=1.0 / 127.5, mean=(127.5, 127.5, 127.5), swapRB=True)
        net.setInput(blob)
        return net.forward().ravel().astype(np.float64)

    def infer_tile(tile: np.ndarray):
        z = logits_of(tile)
        p = softmax(z)
        zf = logits_of(cv.flip(tile, 1))
        pf = softmax(zf)
        return {"logits": z, "logits_sum": float(z.sum()), "orig": p, "flip": pf, "avg": (p + pf) / 2.0}

    def happy_of(tile: np.ndarray) -> float:
        return float(infer_tile(tile)["avg"][3] * 100.0)

    def happy_top_of(tile: np.ndarray):
        r = infer_tile(tile)
        avg = r["avg"]
        return float(avg[3] * 100.0), int(np.argmax(avg)), float(r["orig"][3] * 100.0), float(r["flip"][3] * 100.0), avg

    # RGB / normalization equivalence
    conv_check = {}
    for i in [1309, 2368]:
        tile = tiles[i]
        b = cv.dnn.blobFromImage(tile, scalefactor=1.0 / 127.5, mean=(127.5, 127.5, 127.5), swapRB=True)
        rgb = cv.cvtColor(tile, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        man = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
        net.setInput(b); o1 = net.forward().ravel().astype(np.float64)
        net.setInput(man); o2 = net.forward().ravel().astype(np.float64)
        bgr_b = cv.dnn.blobFromImage(tile, scalefactor=1.0 / 127.5, mean=(127.5, 127.5, 127.5), swapRB=False)
        net.setInput(bgr_b); o_bgr = net.forward().ravel().astype(np.float64)
        conv_check[str(i)] = {
            "blob_vs_official_manual_max_abs": float(np.max(np.abs(b - man))),
            "logits_max_abs_diff": float(np.max(np.abs(o1 - o2))),
            "wrong_bgr_no_swap_happy_pct": rnd(softmax(o_bgr)[3] * 100.0, 4),
            "wrong_bgr_logits_max_abs_diff": float(np.max(np.abs(o1 - o_bgr))),
        }
    J["preprocess"]["rgb_normalization"] = {
        "official": "BGR->RGB; /255; (x-0.5)/0.5 == x/127.5 - 1; blobFromImage on RGB",
        "implementation": "cv.dnn.blobFromImage(BGR, scalefactor=1/127.5, mean=(127.5,)*3, swapRB=True)",
        "checks": conv_check,
        "conclusion": "等价（最大张量差 ~6e-8，logit 差 ~1e-6）；swapRB=True 是必需且正确。官方示例 only argmax；softmax 是本项目为百分比自行添加。",
    }

    # ---------------- recompute tested frames
    tested = []
    max_raw_delta_pp = 0.0
    max_all_delta_pp = 0.0
    softmax_condition_true = 0
    logit_sums = []
    for i in TEST_FRAMES:
        r = infer_tile(tiles[i])
        z = r["logits"]; avg = r["avg"]
        pct_all = avg * 100.0
        raw_cache = raw[i] * 100.0
        disp_cache = disp[i] * 100.0
        delta_happy = float(pct_all[3] - raw_cache[3])
        delta_all = float(np.max(np.abs(pct_all - raw_cache)))
        max_raw_delta_pp = max(max_raw_delta_pp, abs(delta_happy))
        max_all_delta_pp = max(max_all_delta_pp, delta_all)
        cond = bool(abs(float(z.sum()) - 1.0) < 1e-4 and float(z.min()) >= 0.0)
        softmax_condition_true += int(cond)
        logit_sums.append(float(z.sum()))
        sh = int(A["shot"][i])
        raw_ui = ui_permille(raw[i]); disp_ui = ui_permille(disp[i])
        tested.append({
            "frame": int(i), "time_s": rnd(A["time"][i], 4), "shot": sh, "valid": bool(valid[i]),
            "facePx": rnd(A["facePx"][i], 3), "yaw_deg": rnd(A["yaw"][i], 3),
            "smile": rnd(A["smile"][i], 6), "smileL": rnd(A["mouthSmileLeft"][i], 6), "smileR": rnd(A["mouthSmileRight"][i], 6),
            "ear": rnd(A["ear"][i], 6), "blink": rnd(A["blink"][i], 6), "jaw": rnd(A["jaw"][i], 6), "lipGap": rnd(A["lipGap"][i], 6),
            "quality": "lowq_small_or_side" if (A["facePx"][i] < 60 or abs(A["yaw"][i]) > 40) else "ok",
            "logits": [rnd(v, 5) for v in z], "logits_sum": rnd(float(z.sum()), 5),
            "softmax_already_normalized_condition": cond,
            "orig_happy_pct": rnd(r["orig"][3] * 100.0, 6), "flip_happy_pct": rnd(r["flip"][3] * 100.0, 6),
            "avg_happy_pct": rnd(pct_all[3], 6),
            "recomputed_all_pct": [rnd(v, 6) for v in pct_all],
            "raw_happy_pct_csv": rnd(raw_cache[3], 6), "display_happy_pct_csv": rnd(disp_cache[3], 6),
            "raw_all_pct_csv": [rnd(v, 6) for v in raw_cache], "display_all_pct_csv": [rnd(v, 6) for v in disp_cache],
            "recompute_delta_happy_pp": rnd(delta_happy, 6), "recompute_max_abs_delta_pp": rnd(delta_all, 6),
            "raw_top_class": CLASSES[int(np.argmax(raw[i]))], "display_top_class": CLASSES[int(np.argmax(disp[i]))],
            "raw_ui_happy_pct": rnd(raw_ui[3] / 10.0, 1), "display_ui_happy_pct": rnd(disp_ui[3] / 10.0, 1),
            "raw_ui_permille": [int(v) for v in raw_ui], "display_ui_permille": [int(v) for v in disp_ui],
        })
    J["tested_frames"] = tested
    tf = {t["frame"]: t for t in tested}
    double_softmax = softmax(infer_tile(tiles[1309])["avg"])[3] * 100.0
    J["postprocess"]["inference_recompute"] = {
        "tested_frames": TEST_FRAMES, "n": len(TEST_FRAMES),
        "max_raw_happy_delta_pp": rnd(max_raw_delta_pp, 6), "max_all_class_delta_pp": rnd(max_all_delta_pp, 6),
        "tolerance_pp": 0.1, "logits_sum_range": [rnd(min(logit_sums), 5), rnd(max(logit_sums), 5)],
        "softmax_condition_true_count": softmax_condition_true,
        "softmax_applied": "for every tested frame, raw logits sum is far from 1 and min<0 -> infer() applies scipy.special.softmax once; not twice.",
        "mirror_average": "each frame: avg = (softmax(logits(orig)) + softmax(logits(cv.flip(tile,1))))/2; matches CSV raw_happiness to tolerance.",
        "cached_raw_agreement": "all 15 tested frames reproduced independent cv2.dnn inference within 0.05 pp (max 0.045 pp at frame 1215); tolerance 0.1 pp.",
    }
    J["postprocess"]["softmax"] = {
        "model_output": "7 个未归一化 logits（官方 demo 只做 argmax；输出名 label，shape (1,7)）",
        "raw_logits_sum_range_tested": [rnd(min(logit_sums), 5), rnd(max(logit_sums), 5)],
        "raw_logits_sum_1309": rnd(tf[1309]["logits_sum"], 5),
        "softmax_needed_for_percent": True, "softmax_applied_times": 1,
        "code_guard": "softmax(pred) if not (abs(pred.sum()-1)<1e-4 and pred.min()>=0) else pred",
        "double_softmax_1309_happy_pct_if_bug": rnd(double_softmax, 3),
        "note": "若误把 softmax 后的概率再次 softmax，1309 的 99.42%% 会塌到约 %.1f%%；本实现没有重复。argmax 对 softmax 不变。" % double_softmax,
    }

    # ---------------- MediaPipe
    print("[mediapipe] verifying 478 landmarks / 52 blendshapes ...")
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opt = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=LANDMARKER.read_bytes()),
        num_faces=1, min_face_detection_confidence=0.35, min_face_presence_confidence=0.4,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True,
    )
    mp_frames = []
    blendshape_names = None
    with vision.FaceLandmarker.create_from_options(opt) as detector:
        for i in MP_FRAMES:
            sh = int(A["shot"][i])
            _, _, x, y, w, h, _ = meta["shots"][sh]
            crop = frames[i][y:y + h, x:x + w]
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv.cvtColor(crop, cv.COLOR_BGR2RGB)))
            faces = len(res.face_landmarks)
            if faces == 0:
                mp_frames.append({"frame": i, "shot": sh, "roi_xywh": [x, y, w, h], "faces": 0})
                continue
            lm = res.face_landmarks[0]
            bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            if blendshape_names is None:
                blendshape_names = [c.category_name for c in res.face_blendshapes[0]]
            glob = np.array([(x + v.x * w, y + v.y * h, v.z * w) for v in lm], dtype="<f4")
            xyz_diff = float(np.nanmax(np.abs(glob - xyz[i])))
            bs_diffs = {k: abs(bs[k] - float(A[i][k])) for k in bs if k in A.dtype.names}
            bs_max_key = max(bs_diffs, key=bs_diffs.get) if bs_diffs else None
            mp_frames.append({
                "frame": i, "shot": sh, "roi_xywh": [x, y, w, h], "faces": faces,
                "n_landmarks": len(lm), "n_blendshapes": len(bs),
                "xyz_max_abs_diff_vs_cache": rnd(xyz_diff, 9),
                "blendshape_max_abs_diff_vs_metrics": rnd(max(bs_diffs.values()) if bs_diffs else None, 9),
                "blendshape_max_diff_key": bs_max_key,
                "values": {k: rnd(bs.get(k), 8 if "cheek" in k or "Sneer" in k else 6) for k in ["mouthSmileLeft", "mouthSmileRight", "jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight"]},
            })
    assert blendshape_names is not None and len(blendshape_names) == 52
    assert all(k in A.dtype.names for k in blendshape_names)
    channel_stats = {}
    for k in blendshape_names:
        col = A[k][valid].astype(np.float64)
        mx = float(np.nanmax(col)); mn = float(np.nanmin(col)); mean = float(np.nanmean(col))
        if mx == 0:
            status = "exact_zero"
        elif mx < 1e-4:
            status = "floor_lt_1e-4"
        elif mx < 2e-3:
            status = "near_floor_lt_2e-3"
        else:
            status = "active"
        channel_stats[k] = {"min": rnd(mn, 8), "max": rnd(mx, 8), "mean": rnd(mean, 8), "nonzero": int((col != 0).sum()), "status": status}
    cheek_vals = (A["cheekSquintLeft"] + A["cheekSquintRight"]).astype(np.float64) / 2.0
    cheek_metric = A["cheek"][valid].astype(np.float64)
    cheek_stats = {
        "derived_from_cheekSquintL_R": {"min": rnd(np.nanmin(cheek_vals[valid]), 9), "max": rnd(np.nanmax(cheek_vals[valid]), 9), "mean": rnd(np.nanmean(cheek_vals[valid]), 9)},
        "metrics_csv_cheek": {"min": rnd(np.nanmin(cheek_metric), 9), "max": rnd(np.nanmax(cheek_metric), 9), "mean": rnd(np.nanmean(cheek_metric), 9)},
        "note": "metrics.csv 的 cheek=avg(cheekSquintLeft,cheekSquintRight)；全程≈0，不能用作颧骨/脸颊上提证据。",
    }
    status_groups = {}
    for k, st in channel_stats.items():
        status_groups.setdefault(st["status"], []).append(k)
    mp_ok = all(f.get("faces") == 1 and f.get("n_landmarks") == 478 and f.get("n_blendshapes") == 52 and (f.get("xyz_max_abs_diff_vs_cache") or 0) <= 1e-6 and (f.get("blendshape_max_abs_diff_vs_metrics") or 0) <= 1e-6 for f in mp_frames)
    J["mediapipe"] = {
        "version": env["mediapipe"],
        "model": {"path": "models/face_landmarker.task", "size": LANDMARKER.stat().st_size, "sha256": lm_sha, "matches_meta_model": lm_sha == meta.get("model")},
        "options_in_extract_py": {"num_faces": 1, "min_face_detection_confidence": 0.35, "min_face_presence_confidence": 0.4, "output_face_blendshapes": True, "output_facial_transformation_matrixes": True, "detect_on": "ROI crop"},
        "verified_frames": mp_frames, "all_frames_verified": bool(mp_ok),
        "n_landmarks": 478, "n_blendshapes": 52, "blendshape_names": blendshape_names,
        "channel_stats": channel_stats, "status_groups": status_groups,
        "exact_zero_channels": status_groups.get("exact_zero", []),
        "effectively_zero_channels": status_groups.get("floor_lt_1e-4", []),
        "near_floor_channels": status_groups.get("near_floor_lt_2e-3", []),
        "usable_active_channels": status_groups.get("active", []),
        "key_channel_stats": {k: channel_stats[k] for k in KEY_CHANNELS if k in channel_stats},
        "cheek": cheek_stats,
        "note": "实测 478 点、52 通道（含 _neutral），7 帧重跑与缓存 xyz 逐元素差 0，blendshape 差 <5e-8。没有通道是比特级全程为 0；cheekSquint/noseSneer/_neutral 的最大值 <1e-4（均值 ~1e-6），cheekPuff 最大 ~1.4e-3，均在 4 位小数下为 0.0000，按‘不可用/地板’处理。",
    }

    # ---------------- postprocess smoothing / cache / rounding
    sm, runs = smooth_by_shot(raw, valid, A["shot"].astype(int))
    smooth_max_pp = float(np.nanmax(np.abs(sm[valid] - disp[valid])) * 100.0)
    npy_vs_disp_pp = float(np.nanmax(np.abs(sc[valid] - disp[valid])) * 100.0)
    raw_sum_dev_pp = float(np.max(np.abs(raw[valid].sum(1) - 1.0)) * 100.0)
    disp_sum_dev_pp = float(np.max(np.abs(disp[valid].sum(1) - 1.0)) * 100.0)
    glob = gaussian_filter1d(raw[valid], 1.65, axis=0, radius=4, mode="nearest")
    glob /= glob.sum(1, keepdims=True)
    gdiff = np.max(np.abs(glob - disp[valid]), axis=1) * 100.0
    order = np.argsort(-gdiff)[:8]
    global_smooth = {
        "max_diff_pp_vs_per_shot_display": rnd(gdiff.max(), 4),
        "frames_gt_0.1pp": int((gdiff > 0.1).sum()), "frames_gt_1pp": int((gdiff > 1.0).sum()),
        "top_examples": [{"frame": int(idx_valid[j]), "diff_pp": rnd(gdiff[j], 3)} for j in order],
    }
    runs_meta = []
    for run in runs:
        runs_meta.append({"start": int(run[0]), "end": int(run[-1]), "count": int(len(run)), "shots": sorted(set(int(v) for v in A["shot"][run]))})
    spanning = [r for r in runs_meta if len(r["shots"]) > 1]
    w = np.exp(-(np.arange(-4, 5) ** 2) / (2 * 1.65 ** 2)); w = w / w.sum()
    win1309 = []
    for k in range(-4, 5):
        i = 1309 + k
        win1309.append({"frame": i, "weight": rnd(w[k + 4], 8), "raw_happy_pct": rnd(raw[i, 3] * 100.0, 6), "display_happy_pct": rnd(disp[i, 3] * 100.0, 6), "smile": rnd(A["smile"][i], 6), "ear": rnd(A["ear"][i], 6)})
    manual_1309 = float(sum(w[k + 4] * raw[1309 + k, 3] for k in range(-4, 5)) * 100.0)
    J["postprocess"]["smoothing"] = {
        "formula": "scipy.ndimage.gaussian_filter1d(raw[run], sigma=1.65, axis=0, radius=4, mode='nearest'); then row renormalize",
        "sigma": 1.65, "radius": 4, "kernel_length": 9, "weights_1309": [rnd(v, 8) for v in w],
        "segments": "valid 连续且 shot 相同的 run；遇无效帧或切镜就重开",
        "run_count": len(runs_meta), "runs": runs_meta, "runs_spanning_multiple_shots": len(spanning),
        "recomputed_max_abs_diff_vs_csv_display_pp": rnd(smooth_max_pp, 8),
        "npy_vs_csv_display_max_pp": rnd(npy_vs_disp_pp, 8),
        "global_smoothing_counterfactual": global_smooth,
        "conclusion": "显示分 = 同镜头连续有效帧内的 9 帧高斯平滑；未跨镜头、未跨检测缺口。若跨镜头平滑，边界差值最大可达 %.2f pp（%d 帧 >0.1pp），本实现没有这个问题。" % (gdiff.max(), int((gdiff > 0.1).sum())),
    }
    J["postprocess"]["raw_display_1309"] = {
        "raw_happy_pct_csv": rnd(raw[1309, 3] * 100.0, 6), "raw_happy_pct_recomputed": tf[1309]["avg_happy_pct"],
        "display_happy_pct_csv": rnd(disp[1309, 3] * 100.0, 6), "display_manual_weighted": rnd(manual_1309, 6),
        "raw_minus_display_pp": rnd(float(raw[1309, 3] * 100.0 - disp[1309, 3] * 100.0), 6),
        "window_frames": [1305, 1313], "window": win1309,
        "explanation": "单帧 1309 raw=%.5f%%；同镜头前后各 4 帧（1305-1313）一起平滑，因 1310=%.2f%%、1311=%.2f%%、1305=%.2f%% 等邻帧低于 1309，加权后 display=%.5f%%。画面的一位小数由 plus.py 的 val() 最大余数法给出 99.1%%。" % (raw[1309, 3] * 100.0, raw[1310, 3] * 100.0, raw[1311, 3] * 100.0, raw[1305, 3] * 100.0, disp[1309, 3] * 100.0),
        "ui_display_1309": {"display_permille": tf[1309]["display_ui_permille"], "display_happy_pct": tf[1309]["display_ui_happy_pct"], "raw_permille": tf[1309]["raw_ui_permille"], "raw_happy_pct": tf[1309]["raw_ui_happy_pct"]},
    }
    raw_cols = [k for k in rows[0].keys() if k.startswith("raw_")]
    disp_cols = [k for k in rows[0].keys() if k.startswith("display_")]
    J["postprocess"]["cache"] = {
        "csv_path": "publish/Li90Plus/逐帧表情分布.csv", "npy_path": "publish/Li90Plus/scores.npy",
        "csv_rows": len(rows), "raw_columns": raw_cols, "display_columns": disp_cols,
        "has_raw_and_display": len(raw_cols) == 7 and len(disp_cols) == 7,
        "raw_sum_deviation_pp": rnd(raw_sum_dev_pp, 8), "display_sum_deviation_pp": rnd(disp_sum_dev_pp, 8),
        "npy_shape": list(sc.shape), "npy_matches_display_max_pp": rnd(npy_vs_disp_pp, 8),
        "raw_display_values_note": "CSV 的 raw 列是‘单帧 softmax 后、镜像平均、未时间平滑’的分类分，不是原始 logits；display 列是 9 帧同镜头平滑后的显示分。两者均保留。",
    }

    # ---------------- whole-clip stats / quality
    fp = A["facePx"].astype(np.float64)
    yaw = A["yaw"].astype(np.float64)
    lowq = valid & ((fp < 60) | (np.abs(yaw) > 40))
    raw_happy = raw[:, 3] * 100.0
    disp_happy = disp[:, 3] * 100.0
    smile = A["smile"].astype(np.float64)
    top_raw = np.full(n, -1, dtype=int); top_disp = np.full(n, -1, dtype=int)
    top_raw[valid] = np.argmax(raw[valid], axis=1); top_disp[valid] = np.argmax(sc[valid], axis=1)
    raw_counts = {CLASSES[k]: int((top_raw == k).sum()) for k in range(7)}
    disp_counts = {CLASSES[k]: int((top_disp == k).sum()) for k in range(7)}
    by_shot = []
    for sh in sorted(set(int(v) for v in A["shot"][valid])):
        m = valid & (A["shot"] == sh)
        by_shot.append({
            "shot": sh, "n_valid": int(m.sum()), "facePx_median": rnd(np.median(fp[m]), 2),
            "abs_yaw_median": rnd(np.median(np.abs(yaw[m])), 2), "lowq_pct": rnd(float(lowq[m].sum() / m.sum() * 100.0), 1),
            "raw_happy_ge90_pct": rnd(float((raw_happy[m] >= 90.0).mean() * 100.0), 1),
            "raw_happy_median": rnd(np.median(raw_happy[m]), 2), "smile_median": rnd(np.median(smile[m]), 4), "ear_median": rnd(np.median(A["ear"][m]), 4),
        })
    happy90 = valid & (raw_happy >= 90.0); happy99 = valid & (raw_happy >= 99.0); top_happy = valid & (top_raw == 3)
    quality = {
        "definition_lowq": "valid & (facePx<60 | |yaw|>40)，与 plus.py lowq 相同；facePx 是 dist(33,263) 两眼间距(px)，不是脸宽。",
        "facePx_min_p25_median_p75_max": [rnd(v, 2) for v in np.nanpercentile(fp[valid], [0, 25, 50, 75, 100])],
        "abs_yaw_p50_p75_p90_p95_p99_max": [rnd(v, 2) for v in np.nanpercentile(np.abs(yaw[valid]), [50, 75, 90, 95, 99, 100])],
        "valid_facePx_lt60": int((valid & (fp < 60)).sum()), "valid_abs_yaw_gt40": int((valid & (np.abs(yaw) > 40)).sum()),
        "lowq_count": int(lowq.sum()), "lowq_pct_of_valid": rnd(float(lowq.sum() / valid.sum() * 100.0), 2),
        "facePx_lt60_raw_happy_ge90": int((valid & (fp < 60) & (raw_happy >= 90.0)).sum()), "facePx_lt60_n": int((valid & (fp < 60)).sum()),
        "abs_yaw_gt40_raw_happy_ge90": int((valid & (np.abs(yaw) > 40) & (raw_happy >= 90.0)).sum()), "abs_yaw_gt40_n": int((valid & (np.abs(yaw) > 40)).sum()),
        "happy90_of_lowq": [int((lowq & happy90).sum()), int(lowq.sum())],
        "happy90_of_nonlowq": [int(((~lowq) & valid & happy90).sum()), int(((~lowq) & valid).sum())],
        "raw_happy_ge90_n": int(happy90.sum()), "raw_happy_ge99_n": int(happy99.sum()),
        "display_happy_ge90_n": int((valid & (disp_happy >= 90.0)).sum()), "display_happy_ge99_n": int((valid & (disp_happy >= 99.0)).sum()),
        "happy90_with_smile_lt0.05": int((happy90 & (smile < 0.05)).sum()), "happy90_with_smile_lt0.10": int((happy90 & (smile < 0.10)).sum()),
        "top_raw_happy_n": int(top_happy.sum()), "top_raw_happy_with_smile_lt0.10": int((top_happy & (smile < 0.10)).sum()),
        "top_raw_happy_with_smile_lt0.05": int((top_happy & (smile < 0.05)).sum()), "top_raw_happy_with_lowq": int((top_happy & lowq).sum()),
        "smile_median_p90_p99_max": [rnd(v, 4) for v in np.percentile(smile[valid], [50, 90, 99, 100])],
        "corr_raw_happy_vs_smile": rnd(float(np.corrcoef(raw[valid, 3], smile[valid])[0, 1]), 4),
        "corr_display_happy_vs_smile": rnd(float(np.corrcoef(disp[valid, 3], smile[valid])[0, 1]), 4),
        "raw_top_counts": raw_counts, "display_top_counts": disp_counts,
        "raw_argmax_happy_pct": rnd(float((top_raw[valid] == 3).mean() * 100.0), 2),
        "display_argmax_happy_pct": rnd(float((top_disp[valid] == 3).mean() * 100.0), 2),
        "classes_never_argmax_raw": [CLASSES[k] for k in range(7) if raw_counts[CLASSES[k]] == 0],
        "classes_never_argmax_display": [CLASSES[k] for k in range(7) if disp_counts[CLASSES[k]] == 0],
    }
    J["data"]["quality"] = quality
    J["data"]["by_shot"] = by_shot
    J["data"]["examples"] = {
        "1108_small_face_high_happy": {k: tf[1108][k] for k in ["frame", "time_s", "shot", "facePx", "yaw_deg", "smile", "ear", "raw_happy_pct_csv", "display_happy_pct_csv", "quality"]},
        "1309_good_quality": {k: tf[1309][k] for k in ["frame", "time_s", "shot", "facePx", "yaw_deg", "smile", "ear", "raw_happy_pct_csv", "display_happy_pct_csv", "quality"]},
    }

    # ---------------- near-closed
    def near_runs(shot_id, thr):
        fm = np.flatnonzero(valid & (A["shot"] == shot_id) & (A["ear"] < thr))
        parts = np.split(fm, np.where(np.diff(fm) > 1)[0] + 1) if len(fm) else []
        return [{"start": int(r[0]), "end": int(r[-1]), "count": int(len(r)), "time_start": rnd(A["time"][r[0]], 4), "time_end": rnd(A["time"][r[-1]], 4), "duration_s": rnd(len(r) / 30.0, 4)} for r in parts if len(r)]

    near = {}
    for shot_id, oa, ob, label in [(10, 1204, 1222, "short_close"), (11, 1254, 1285, "long_close_before_cut")]:
        open_idx = np.arange(oa, ob)
        omed = float(np.median(A["ear"][open_idx])); othr = omed / 4.0
        runs_near = near_runs(shot_id, othr)
        allm = valid & (A["shot"] == shot_id)
        amed = float(np.median(A["ear"][allm])); athr = amed / 4.0
        near[str(shot_id)] = {
            "label": label, "open_baseline_window": [oa, ob - 1], "open_baseline_median_ear": rnd(omed, 6),
            "threshold_ear_quarter": rnd(othr, 6), "near_closed_runs": runs_near,
            "alt_all_valid_median_ear": rnd(amed, 6), "alt_all_valid_threshold": rnd(athr, 6), "alt_near_closed_runs": near_runs(shot_id, athr),
            "note": "旧文档的 6 帧/31 帧只有在使用‘镜头开头稳定睁眼段’中位数（0.412 / 0.340）时才成立；若把闭眼帧也放进中位数，阈值会降到 0.083/0.031，只得到 4 帧/7 帧零散。定义要写清，不能只说‘闭眼 31 帧’。",
        }
    events = []
    for shot_id, label in [(10, "短闭眼"), (11, "长闭眼（切镜前）")]:
        nr = near[str(shot_id)]["near_closed_runs"]
        if not nr:
            continue
        r = nr[0]; a, b = r["start"], r["end"]
        m = valid & (np.arange(n) >= a) & (np.arange(n) <= b)
        events.append({
            "name": label, "shot": shot_id, "start_frame": a, "end_frame": b, "count": int(m.sum()),
            "time_start_s": r["time_start"], "time_end_s": r["time_end"], "duration_s": r["duration_s"],
            "raw_happy_min_mean_max_pct": [rnd(raw_happy[m].min(), 3), rnd(raw_happy[m].mean(), 3), rnd(raw_happy[m].max(), 3)],
            "display_happy_min_mean_max_pct": [rnd(disp_happy[m].min(), 3), rnd(disp_happy[m].mean(), 3), rnd(disp_happy[m].max(), 3)],
            "smile_min_mean_max": [rnd(smile[m].min(), 4), rnd(smile[m].mean(), 4), rnd(smile[m].max(), 4)],
            "ear_min_max": [rnd(A["ear"][m].min(), 4), rnd(A["ear"][m].max(), 4)],
        })
    J["data"]["near_closed"] = {
        "rule": "near_closed = ear < (镜头开头稳定睁眼段 ear 中位数)/4；ear=(earL+earR)/2，来自 478 点；不是 eyeBlink blendshape。",
        "baseline_windows": {"10": [1204, 1221], "11": [1254, 1284]},
        "shots": near, "events": events, "expected_old_numbers": {"short_close_frames": 6, "long_close_frames": 31},
    }

    def win_stats(a, b, label):
        m = valid & (np.arange(n) >= a) & (np.arange(n) < b)
        return {
            "label": label, "frames": [a, b - 1], "n": int(m.sum()),
            "raw_happy_min_mean_max_pct": [rnd(raw_happy[m].min(), 3), rnd(raw_happy[m].mean(), 3), rnd(raw_happy[m].max(), 3)],
            "display_happy_min_mean_max_pct": [rnd(disp_happy[m].min(), 3), rnd(disp_happy[m].mean(), 3), rnd(disp_happy[m].max(), 3)],
            "smile_min_mean_max": [rnd(smile[m].min(), 4), rnd(smile[m].mean(), 4), rnd(smile[m].max(), 4)],
            "ear_min_max": [rnd(A["ear"][m].min(), 4), rnd(A["ear"][m].max(), 4)],
            "raw_happy_ge90_pct": rnd(float((raw_happy[m] >= 90.0).mean() * 100.0), 1),
        }

    J["data"]["windows"] = [win_stats(1204, 1222, "shot10 open"), win_stats(1224, 1230, "short close"), win_stats(1254, 1285, "shot11 pre-close"), win_stats(1285, 1316, "long close"), win_stats(1305, 1314, "1309 smoothing window")]

    # ---------------- 78-81
    w78 = np.arange(2348, 2461)
    peak_frame = int(w78[np.argmax(smile[w78])])
    ge05 = w78[smile[w78] >= 0.5]
    first_happy90 = int(w78[np.flatnonzero(raw_happy[w78] >= 90.0)[0]]) if (raw_happy[w78] >= 90.0).any() else None
    sel = [2356, 2358, 2359, 2360, 2361, 2362, 2364, 2368, 2372, 2396, 2400, 2403, 2404, 2407, 2408, 2412, 2416, 2420, 2432, 2436, 2440, 2444]
    sel_rows = [{"frame": i, "time_s": rnd(A["time"][i], 4), "smile": rnd(smile[i], 4), "jaw": rnd(A["jaw"][i], 4), "lipGap": rnd(A["lipGap"][i], 4), "ear": rnd(A["ear"][i], 4), "raw_happy_pct": rnd(raw_happy[i], 3), "display_happy_pct": rnd(disp_happy[i], 3), "display_top_class": CLASSES[int(top_disp[i])]} for i in sel]
    J["data"]["laugh_window_78_81"] = {
        "range": [2348, 2460],
        "peak_smile": {"frame": peak_frame, "time_s": rnd(A["time"][peak_frame], 4), "smile": rnd(smile[peak_frame], 4), "raw_happy_pct": rnd(raw_happy[peak_frame], 4), "display_happy_pct": rnd(disp_happy[peak_frame], 4), "jaw": rnd(A["jaw"][peak_frame], 4), "lipGap": rnd(A["lipGap"][peak_frame], 4), "ear": rnd(A["ear"][peak_frame], 4), "blink": rnd(A["blink"][peak_frame], 4)},
        "smile_ge_0.5_frames": [int(ge05[0]), int(ge05[-1])] if len(ge05) else None, "smile_ge_0.5_count": int(len(ge05)),
        "first_raw_happy_ge90_frame": first_happy90,
        "onset_2356_2364": [r for r in sel_rows if 2356 <= r["frame"] <= 2364],
        "tail_2403_2440": [r for r in sel_rows if 2403 <= r["frame"] <= 2440],
        "selected": sel_rows,
        "note": "2356 raw happy=1.28%、smile=0；2360 smile=0.429、raw happy=99.73%（display 仍 81.49% 因平滑窗口含前几帧低值）；2368 smile 0.847、raw 99.996%；之后 smile 降到 0.045（2412）/0.002（2420），raw happy 仍 ~99.99%。",
    }

    # ---------------- ROI / people
    def roi_summary(shot_id, a, b, name):
        m = valid & (A["shot"] == shot_id) & (np.arange(n) >= a) & (np.arange(n) < b)
        pts = xyz[m, :, :2].astype(np.float64)
        sh = meta["shots"][shot_id]
        rx, ry, rw, rh = [int(v) for v in sh[2:6]]
        inside = (pts[:, 0] >= rx) & (pts[:, 0] <= rx + rw) & (pts[:, 1] >= ry) & (pts[:, 1] <= ry + rh)
        return {
            "name": name, "shot": shot_id, "requested_range": [a, b - 1], "frame_count": int(m.sum()),
            "time_range_s": [rnd(A["time"][m][0], 4), rnd(A["time"][m][-1], 4)], "roi_xywh": [rx, ry, rw, rh],
            "meta_label": sh[6], "all_valid_in_roi": bool(inside.all()), "inside_fraction": rnd(float(inside.mean()), 6),
            "landmark_x_min_max": [rnd(pts[:, 0].min(), 1), rnd(pts[:, 0].max(), 1)],
            "landmark_y_min_max": [rnd(pts[:, 1].min(), 1), rnd(pts[:, 1].max(), 1)],
            "landmark_center_mean": [rnd(pts[:, 0].mean(), 1), rnd(pts[:, 1].mean(), 1)],
            "x_max_lt_960_left_half": bool(pts[:, 0].max() < 960),
        }

    J["data"]["roi_identity"] = {
        "split_left_1254_1315": roi_summary(11, 1254, 1316, "分屏左侧"),
        "later_group_left_2348_2460": roi_summary(24, 2348, 2461, "后段双人镜头左侧"),
        "boundary_evidence": {f"frame_{i}": {"shot": int(A["shot"][i]), "valid": bool(valid[i]), "time_s": rnd(A["time"][i], 4)} for i in [1253, 1254, 1315, 1316, 2348, 2460, 2461]},
        "conclusion": "1254–1315 为李艺彤在分屏左侧（ROI 110,0,710,700；全部 478 点 x 406–686 < 960；同一人紧接 1316 单人近景）。1253 无 ROI/无效，1316 起为 shot 12；旧说法‘1253–1316’是宽松边界。2348–2460 为后段双人镜头 ROI 内左侧李艺彤（ROI 160,0,660,630；x 415–654），右侧红裙嘉宾在 ROI 外、未测；2461 起为 shot 25。",
        "identity_evidence": "人工复看帧：1226 字幕‘李艺彤 就是’且为同一位双辫/藏青 Polo 人物；1309/1316 连续；2348/2460 字幕说话人为‘赵奕欢’（画面右侧红裙），左侧被跟踪者仍是双辫/藏青 Polo 的李艺彤。未用任何人脸识别；其余 28 段未逐段人工验明正身，见限制。",
        "wrong_person_or_cross_shot": "本审计范围内（关键帧及 1254–1315/2348–2460）未发现错人；平滑 run 不跨镜头，见 postprocess.smoothing。",
    }

    # ---------------- blur
    print("[blur] reproducing local/wide region probes ...")

    def blur_local(tile, y):
        mask = np.zeros((112, 112), dtype=np.float32); mask[y - 8:y + 8, 28:84] = 1.0
        mask = cv.GaussianBlur(mask, (13, 13), 3)[:, :, None]
        blur = cv.GaussianBlur(tile, (23, 23), 5)
        return np.rint(tile * (1 - mask) + blur * mask).astype(np.uint8)

    def blur_wide(tile, y):
        mask = np.zeros((112, 112), dtype=np.float32); mask[y - 12:y + 12, 16:96] = 1.0
        mask = cv.GaussianBlur(mask, (13, 13), 3)[:, :, None]
        blur = cv.GaussianBlur(tile, (43, 43), 10)
        return np.rint(tile * (1 - mask) + blur * mask).astype(np.uint8)

    ys = [29, 52, 72, 92]

    def run_blur_protocol(old_csv_path, func, protocol_name):
        old_rows = read_csv_rows(old_csv_path)
        out_rows = []; diffs = []
        for old in old_rows:
            i = int(float(old["frame"])); tile = tiles[i]
            vals = [happy_of(tile)] + [happy_of(func(tile, y)) for y in ys]
            old_vals = [float(old[k]) for k in ["baseline", "blur_y29", "blur_y52", "blur_y72", "blur_y92"]]
            d = [abs(vals[j] - old_vals[j]) for j in range(5)]
            diffs.extend(d)
            out_rows.append({"frame": i, "reproduced_pct": [rnd(v, 5) for v in vals], "old_csv_pct": [rnd(v, 5) for v in old_vals], "abs_diff_pp": [rnd(v, 5) for v in d], "max_abs_diff_pp": rnd(max(d), 5)})
        return {"protocol": protocol_name, "n": len(out_rows), "max_abs_diff_pp": rnd(max(diffs), 5), "mean_abs_diff_pp": rnd(float(np.mean(diffs)), 5), "rows": out_rows}

    local = run_blur_protocol(ASK / "局部复测.csv", blur_local, "local: 56x16 (x28-83,y±8), mask blur 13 sigma3, image blur 23x23 sigma5; score=(orig+flip)/2 happy")
    wide = run_blur_protocol(ASK / "区域复测.csv", blur_wide, "wide: 80x24 (x16-95,y±12), mask blur 13 sigma3, image blur 43x43 sigma10; score=(orig+flip)/2 happy")
    local_map = {r["frame"]: r for r in local["rows"]}; wide_map = {r["frame"]: r for r in wide["rows"]}
    J["blur_tests"] = {
        "shared": {"frame": 1309, "baseline_happy_pct": rnd(happy_of(tiles[1309]), 5), "score": "happy = 100*(softmax(logits(tile))[3]+softmax(logits(flip(tile)))[3])/2", "caveat": "输入敏感性测试，不是遮挡/因果消融；高斯模糊会改变图像自然性；区域包含嘴唇/下巴等，不能把下降量换算成某块肌肉的贡献百分比，也不能判定真实心理。"},
        "local": local, "wide": wide,
        "key_1309": {
            "local_eye_y52_pct": local_map[1309]["reproduced_pct"][2], "local_mouth_y92_pct": local_map[1309]["reproduced_pct"][4], "local_baseline_pct": local_map[1309]["reproduced_pct"][0],
            "wide_eye_y52_pct": wide_map[1309]["reproduced_pct"][2], "wide_mouth_y92_pct": wide_map[1309]["reproduced_pct"][4], "wide_baseline_pct": wide_map[1309]["reproduced_pct"][0],
            "local_control_y29_y72_pct": [local_map[1309]["reproduced_pct"][1], local_map[1309]["reproduced_pct"][3]],
            "wide_control_y29_y72_pct": [wide_map[1309]["reproduced_pct"][1], wide_map[1309]["reproduced_pct"][3]],
        },
        "key_other_frames_local": {str(i): {"baseline": local_map[i]["reproduced_pct"][0], "blur_y29": local_map[i]["reproduced_pct"][1], "blur_y52_eye": local_map[i]["reproduced_pct"][2], "blur_y72": local_map[i]["reproduced_pct"][3], "blur_y92_mouth": local_map[i]["reproduced_pct"][4]} for i in [1226, 1270, 2368, 2412] if i in local_map},
    }

    # ---------------- sensitivity
    print("[sens] mirror / alignment perturbation on", SENS_FRAMES, "...")

    def perturb(points, mode, val):
        c = points.mean(0); q = points.copy()
        if mode == "shift":
            q = q + np.array([val, val], dtype=np.float64)
        elif mode == "rot":
            th = math.radians(val); R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)
            q = (q - c) @ R.T + c
        elif mode == "scale":
            q = (q - c) * val + c
        elif mode == "jitter":
            rng = np.random.default_rng(20261217); q = q + rng.normal(0.0, val, size=q.shape)
        return q

    perturbs = [("shift", 1.0), ("shift", -1.0), ("rot", 2.0), ("rot", -2.0), ("scale", 0.98), ("scale", 1.02), ("jitter", 1.0)]
    sens_rows = []
    for i in SENS_FRAMES:
        p = xyz[i, :, :2].astype(np.float64); pts = coords5(p)
        base_h, base_top, orig_h, flip_h, _ = happy_top_of(tiles[i])
        variants = [
            {"name": "orig_only", "happy_pct": rnd(orig_h, 4), "top_class": "happiness" if orig_h > (100 - orig_h) else "other", "delta_vs_avg_base_pp": rnd(orig_h - base_h, 4)},
            {"name": "flip_only", "happy_pct": rnd(flip_h, 4), "top_class": "happiness" if flip_h > (100 - flip_h) else "other", "delta_vs_avg_base_pp": rnd(flip_h - base_h, 4)},
            {"name": "avg_base", "happy_pct": rnd(base_h, 4), "top_class": CLASSES[base_top], "delta_vs_avg_base_pp": 0.0},
        ]
        for mode, val in perturbs:
            tile2, _, _ = warp_from_points(frames[i], perturb(pts, mode, val))
            h2, top2, _, _, _ = happy_top_of(tile2)
            variants.append({"name": f"{mode}_{val:+.2f}", "happy_pct": rnd(h2, 4), "top_class": CLASSES[top2], "delta_vs_avg_base_pp": rnd(h2 - base_h, 4)})
        vals = [v["happy_pct"] for v in variants]; tops = sorted(set(v["top_class"] for v in variants))
        sens_rows.append({"frame": i, "time_s": rnd(A["time"][i], 4), "smile": rnd(smile[i], 4), "base_happy_pct": rnd(base_h, 4), "variants": variants, "min_happy_pct": rnd(min(vals), 4), "max_happy_pct": rnd(max(vals), 4), "range_pp": rnd(max(vals) - min(vals), 4), "top_classes": tops, "all_happy_top": tops == ["happiness"]})
    J["sensitivity"] = {"design": "6 个样本；orig/flip 单边 + 7 个对齐微扰（shift ±1px; rot ±2°; scale 0.98/1.02; jitter σ=1px, seed=20261217）。", "frames": sens_rows, "max_range_pp": rnd(max(r["range_pp"] for r in sens_rows), 4), "not_accuracy": "小样本稳定性观察，不是准确率/置信区间；扰动不是误差界。"}

    # ---------------- continuation
    print("[continuation] verifying LiNext / publish/Li4 ...")
    cont = {}
    if (DATA_NEXT / "metrics.csv").exists():
        A2 = np.genfromtxt(DATA_NEXT / "metrics.csv", names=True, delimiter=",")
        m2 = json.loads((DATA_NEXT / "meta.json").read_text(encoding="utf-8"))
        n2 = len(A2); v2 = A2["valid"].astype(int) == 1; ar2 = np.arange(n2)
        gate_fp = A2["facePx"] < 32; gate_range = (ar2 >= 4294) & (ar2 < 4348)
        gated = v2.copy(); gated[gate_fp | gate_range] = False
        removed = int(v2.sum() - gated.sum())
        rows2 = read_csv_rows(LI4 / "逐帧表情分布.csv")
        sc2 = np.load(LI4 / "scores.npy")
        raw2 = np.full((n2, 7), np.nan); disp2 = np.full((n2, 7), np.nan)
        for i in range(n2):
            if gated[i]:
                raw2[i] = np.array([float(rows2[i][f"raw_{k}_%"]) for k in CLASSES]) / 100.0
                disp2[i] = np.array([float(rows2[i][f"display_{k}_%"]) for k in CLASSES]) / 100.0
        sm2, runs2 = smooth_by_shot(raw2, gated, A2["shot"].astype(int))
        sm2_max = float(np.nanmax(np.abs(sm2[gated] - disp2[gated])) * 100.0) if gated.any() else None
        npy2 = float(np.nanmax(np.abs(sc2[gated] - disp2[gated])) * 100.0) if gated.any() else None
        cont = {
            "source": "output/20261216_150156_liNext", "frames": n2, "fps": m2.get("fps"), "seconds": rnd(n2 / float(m2.get("fps", 30)), 1),
            "raw_valid": int(v2.sum()), "facePx_lt32_count": int(gate_fp.sum()), "range_4294_4347_valid": int((v2 & gate_range).sum()),
            "range_4294_4347_facePx_min_max": [rnd(A2["facePx"][4294:4348].min(), 2), rnd(A2["facePx"][4294:4348].max(), 2)],
            "range_all_facePx_lt32": bool((A2["facePx"][4294:4348] < 32).all()),
            "gated_valid": int(gated.sum()), "removed_by_gate": removed, "range_gate_is_redundant": bool((A2["facePx"][4294:4348] < 32).all()),
            "csv_rows": len(rows2), "npy_shape": list(sc2.shape), "smoothing_max_abs_diff_pp": rnd(sm2_max, 8), "npy_vs_display_max_pp": rnd(npy2, 8),
            "raw_happy_ge90_n": int((raw2[gated, 3] >= 0.9).sum()), "display_top_counts": dict(zip(CLASSES, np.bincount(sc2[gated].argmax(1), minlength=7).tolist())),
            "note": "measure_next.py 与 measure_li.py 使用同一模型/对齐/softmax/镜像/9 帧同镜头平滑；多出 valid 覆盖：facePx<32 或 4294–4347。4294–4347 这 54 帧的 facePx 全为 28.4–30.7（<32），故该范围门控是冗余的；真正排除的是 269 帧小脸。输出写 publish/Li4，不写 Li90Plus；本次未对续段做关键帧 FER 重算，只核对缓存与平滑一致性。",
        }
    else:
        cont = {"error": "output/20261216_150156_liNext/metrics.csv not found"}
    J["continuation"] = cont

    # ---------------- checks
    checks = []

    def add_check(cid, desc, ok, actual, expected="", tol=""):
        checks.append({"id": cid, "description": desc, "pass": bool(ok), "actual": actual, "expected": expected, "tolerance": tol})

    add_check("fer_v3_hash_size_matches_official", "fer_v3.onnx 大小与 SHA256 = 官方 Git LFS 指针", fv3_sha == EXPECTED_FER_SHA256 and len(fv3_bytes) == EXPECTED_FER_SIZE, {"size": len(fv3_bytes), "sha256": fv3_sha}, {"size": EXPECTED_FER_SIZE, "sha256": EXPECTED_FER_SHA256})
    add_check("fer_v3_loads_and_io", "cv2.dnn 可加载；输出名 label，前向 (1,7)", bool("label" in output_names and io_probe_shape == [1, 7]), {"output_names": output_names, "forward_shape": io_probe_shape, "layer_count": len(layer_names)}, {"output_names": ["label"], "forward_shape": [1, 7]})
    add_check("fer_bad_excluded_by_gate", "models/fer.onnx 不通过脚本的 size+SHA 门禁", "models/fer.onnx" not in matching_candidates, {"matching": matching_candidates}, {"exclude": "models/fer.onnx"})
    add_check("fer_bad_is_truncated_prefix", "fer.onnx 恰为 fer_v3.onnx 前 4,101,977 字节（缺 689,915 字节）", bool(bad_is_prefix), {"prefix": bad_is_prefix, "prefix_bytes": len(fer_bytes), "missing_tail": missing_tail})
    add_check("fer_bad_unloadable", "cv2.dnn.readNetFromONNX(fer.onnx) 失败", not bad_loadable, {"loadable": bad_loadable, "error": bad_load_error}, {"loadable": False})
    add_check("landmarker_hash_matches_meta", "face_landmarker.task SHA256 = meta.model", lm_sha == meta.get("model"), {"size": LANDMARKER.stat().st_size, "sha256": lm_sha}, {"sha256": meta.get("model")})
    add_check("video_meta_consistency", "2700 帧 / 30 fps / 90 s，source 与 meta 哈希一致，time=i/30", bool(n == 2700 and meta.get("fps") == 30.0 and meta.get("n") == 2700 and src_sha == meta.get("sha256") and time_err < 1e-6 and frame_seq_ok), {"n": n, "fps": meta.get("fps"), "source_matches_meta": src_sha == meta.get("sha256"), "max_time_err": time_err})
    add_check("class_mapping", "官方 7 类顺序 -> 本项目 7 列，happiness 为下标 3", len(CLASSES) == 7 and CLASSES[3] == "happiness" and CLASSES_OFFICIAL[3] == "happy" and CLASSES[:2] == ["anger", "disgust"], {"official": CLASSES_OFFICIAL, "local": CLASSES, "happy_index": 3})
    raw_need_softmax = all((abs(t["logits_sum"] - 1.0) >= 1e-4 or min(t["logits"]) < 0) for t in tested)
    add_check("raw_logits_need_softmax_once", "15 测试帧原始输出和远离 1；infer 条件为假且只 softmax 一次", bool(softmax_condition_true == 0 and raw_need_softmax), {"softmax_condition_true_count": softmax_condition_true, "n": len(TEST_FRAMES), "logits_sum_range": [rnd(min(logit_sums), 5), rnd(max(logit_sums), 5)]}, {"condition_true_count": 0})
    add_check("alignment_solver_equivalent_to_official", "代码 Procrustes 解与官方 FaceAlignment 非反射相似变换一致；裁片像素一致", bool(max(v["official_solver_max_abs_diff"] for v in key_align.values()) < 1e-6 and max(v["official_crop_pixel_max_abs_diff"] for v in key_align.values()) == 0), {"solver_max_abs_diff": rnd(max(v["official_solver_max_abs_diff"] for v in key_align.values()), 12), "crop_pixel_max_abs_diff": int(max(v["official_crop_pixel_max_abs_diff"] for v in key_align.values()))}, {"solver_max_abs_diff": "<1e-6", "crop_pixel_diff": 0})
    add_check("alignment_warp_direction", "camera 点经 M^-1 投影回模板的残差合理；反向 warp 误差远大于残差", bool(max(res_maxs) < 10.0 and min(wrong_means) > 100.0), {"residual_max_range_px": [rnd(min(res_maxs), 3), rnd(max(res_maxs), 3)], "wrong_direction_mean_range_px": [rnd(min(wrong_means), 1), rnd(max(wrong_means), 1)]}, {"residual_max_px": "<10", "wrong_direction_px": ">100"})
    add_check("five_point_order_all_valid", "全部 2167 有效帧：画面左眼组在左、左嘴角在左、嘴角低于鼻尖", bad_order == 0, {"bad_order": bad_order, "n_valid": int(valid.sum())}, {"bad_order": 0})
    add_check("det_Q_positive_all_valid", "所有有效帧相似变换行列式为正（无镜像/翻转对齐）", int((detQ < 0).sum()) == 0, {"neg_count": int((detQ < 0).sum()), "det_min": rnd(detQ.min(), 4), "det_max": rnd(detQ.max(), 4)})
    add_check("rgb_normalization_matches_official", "blobFromImage(swapRB=True, mean=127.5, scale=1/127.5) 与官方 RGB /255 再 (x-.5)/.5 等价", bool(all(v["blob_vs_official_manual_max_abs"] < 1e-6 and v["logits_max_abs_diff"] < 1e-5 for v in conv_check.values())), conv_check, {"tensor_max_abs": "<1e-6", "logits_diff": "<1e-5"})
    add_check("mediapipe_478_and_52", "7 帧重跑：478 landmarks、52 blendshapes（含 _neutral）", bool(mp_ok), {"n_landmarks": 478, "n_blendshapes": 52, "frames_verified": len(mp_frames), "all_frames_verified": mp_ok})
    add_check("mediapipe_cache_reproducible", "重跑 MediaPipe 与 xyz.bin / metrics.csv 逐元素一致", bool(all(f.get("faces") == 1 and (f.get("xyz_max_abs_diff_vs_cache") or 0) == 0.0 and (f.get("blendshape_max_abs_diff_vs_metrics") or 1) < 1e-6 for f in mp_frames)), {"xyz_max_abs_diff": 0.0, "blendshape_max_abs_diff": max((f.get("blendshape_max_abs_diff_vs_metrics") or 0) for f in mp_frames)}, {"xyz_diff": 0, "blendshape_diff": "<1e-6"})
    add_check("fer_recompute_within_0.1pp", "独立 cv2.dnn 重算 15 帧 vs CSV raw：最大差 ≤0.1 个百分点", bool(max_raw_delta_pp <= 0.1), {"max_raw_happy_delta_pp": rnd(max_raw_delta_pp, 6), "max_all_class_delta_pp": rnd(max_all_delta_pp, 6), "n": len(TEST_FRAMES)}, {"max_delta_pp": "<=0.1"})
    add_check("smoothing_reproduces_csv_display", "独立按镜头 9 帧高斯重算 display vs CSV display", bool(smooth_max_pp < 0.001), {"max_abs_diff_pp": rnd(smooth_max_pp, 8), "npy_vs_display_pp": rnd(npy_vs_disp_pp, 8)}, {"max_abs_diff_pp": "<0.001"})
    add_check("smoothing_is_shot_scoped", "平滑不跨镜头/缺口；若全局平滑会明显改变边界", bool(len(spanning) == 0 and gdiff.max() > 1.0), {"runs_spanning_multiple_shots": len(spanning), "global_max_diff_pp": rnd(gdiff.max(), 3), "global_frames_gt_0.1pp": int((gdiff > 0.1).sum())}, {"spanning": 0, "global_max_diff_pp": ">1"})
    add_check("invalid_not_zero_filled", "无效行 raw/display 均为空、npy 为 NaN；无 0 填充", bool(invalid_raw_nonempty == 0 and invalid_disp_nonempty == 0 and npy_nan_invalid and valid_raw_missing == 0 and valid_disp_missing == 0 and npy_zero_invalid == 0), {"invalid": invalid_total, "invalid_raw_nonempty": invalid_raw_nonempty, "invalid_display_nonempty": invalid_disp_nonempty, "npy_zero_invalid": npy_zero_invalid, "valid_raw_missing": valid_raw_missing, "valid_display_missing": valid_disp_missing})
    add_check("csv_keeps_raw_and_display", "CSV 保留 7 列 raw 与 7 列 display", bool(len(raw_cols) == 7 and len(disp_cols) == 7), {"raw_cols": len(raw_cols), "display_cols": len(disp_cols), "rows": len(rows)})
    add_check("scores_sum_to_100", "有效行 raw/display 各自归一", bool(raw_sum_dev_pp < 0.001 and disp_sum_dev_pp < 0.001), {"raw_sum_dev_pp": rnd(raw_sum_dev_pp, 8), "display_sum_dev_pp": rnd(disp_sum_dev_pp, 8)}, {"dev_pp": "<0.001"})
    add_check("blur_local_reproduces_old_csv", "局部复测（56x16/kernel23）12 行与 publish/LiAsk/局部复测.csv 一致", bool(local["max_abs_diff_pp"] <= 0.1), {"n": local["n"], "max_abs_diff_pp": local["max_abs_diff_pp"], "mean_abs_diff_pp": local["mean_abs_diff_pp"]}, {"max_abs_diff_pp": "<=0.1"})
    add_check("blur_wide_reproduces_old_csv", "区域复测（80x24/kernel43）12 行与 publish/LiAsk/区域复测.csv 一致", bool(wide["max_abs_diff_pp"] <= 0.1), {"n": wide["n"], "max_abs_diff_pp": wide["max_abs_diff_pp"], "mean_abs_diff_pp": wide["mean_abs_diff_pp"]}, {"max_abs_diff_pp": "<=0.1"})
    short_n = next((e["count"] for e in events if e["shot"] == 10), None)
    long_n = next((e["count"] for e in events if e["shot"] == 11), None)
    near_actual = {"short": short_n, "long": long_n, "baselines": {"10": near["10"]["open_baseline_median_ear"], "11": near["11"]["open_baseline_median_ear"]}, "thresholds": {"10": near["10"]["threshold_ear_quarter"], "11": near["11"]["threshold_ear_quarter"]}}
    add_check("near_closed_counts_6_and_31", "按‘镜头开头睁眼段中位数/4’规则复算：短闭眼 6 帧、长闭眼 31 帧", bool(short_n == 6 and long_n == 31), near_actual, {"short": 6, "long": 31})
    if cont and "gated_valid" in cont:
        add_check("continuation_cache_parity", "续段 Li4：有效掩码与平滑/缓存一致；4294–4347 门控被 facePx<32 覆盖", bool(cont["smoothing_max_abs_diff_pp"] < 0.001 and cont["npy_vs_display_max_pp"] < 0.001 and cont["range_all_facePx_lt32"]), {"frames": cont["frames"], "raw_valid": cont["raw_valid"], "gated_valid": cont["gated_valid"], "removed": cont["removed_by_gate"], "smoothing_max_pp": cont["smoothing_max_abs_diff_pp"], "range_all_facePx_lt32": cont["range_all_facePx_lt32"]})
    J["checks"] = checks
    failed = [c["id"] for c in checks if not c["pass"]]

    # ---------------- findings
    J["findings"] = [
        {"id": "A1", "class": "A", "kind": "implementation_scoring_path", "verdict": "no_scoring_bug_found",
         "title": "未发现能解释 99.1% 的数值实现错误（模型、预处理、对齐、softmax、镜像、平滑、缓存均可复现）",
         "evidence": "fer_v3 SHA256=4f6130...；官方对齐解/裁片等价；RGB/归一化等价；原始输出和 %.3f..%.3f（非概率），softmax 仅一次；15 帧独立重算与缓存最大差 %.5f pp；平滑重算与 CSV 最大差 %.2e pp；全局跨镜头反事实最大差 %.2f pp。1309 单帧 raw=%.5f%%，9 帧平滑 display=%.5f%%。" % (min(logit_sums), max(logit_sums), max_raw_delta_pp, smooth_max_pp, gdiff.max(), raw[1309, 3] * 100.0, disp[1309, 3] * 100.0)},
        {"id": "A2", "class": "A", "kind": "quality_gate_gap", "severity": "medium",
         "title": "measure_li.py 未做 facePx/yaw 质量门控：60.4% 有效帧属于低质量，仍输出 FER 百分比；1108 仅 44.6 px 仍 99.84%",
         "evidence": "lowq(facePx<60 或 |yaw|>40)=%d/%d（%.1f%%）；facePx 中位数 %.2f px；|yaw|>40 有 %d 帧；1108 facePx=%.1f，raw happy=%.4f%%，display=%.4f%%，plus.py 只加‘慎读·小脸’badge 但仍显示数值。1309 本身 facePx=%.1f、|yaw|=%.2f，不因此受影响。" % (int(lowq.sum()), int(valid.sum()), lowq.sum() / valid.sum() * 100.0, float(np.median(fp[valid])), int((valid & (np.abs(yaw) > 40)).sum()), fp[1108], raw_happy[1108], disp_happy[1108], fp[1309], abs(yaw[1309])),
         "recommendation": "V5 将低质量帧的 FER 隐藏或降为辅助标注；不要把 facePx<60/|yaw|>40 的分数与高质帧并列解读；对 1309（149 px，0°）这类高质帧才展示单帧分。"},
        {"id": "A3", "class": "A", "kind": "artifact_hygiene", "severity": "low",
         "title": "models/fer.onnx 是官方模型的前 4,101,977 字节截断副本，无法解析，未被使用；建议隔离/删除",
         "evidence": "fer.onnx sha256=4162...，size=4,101,977；fer_v3.onnx 前 4,101,977 字节逐字节相同，缺 689,915 字节；cv2.dnn 报 Failed to parse ONNX model；现有 size+hash 门禁排除。未用于 Li90Plus/LiAsk 的任何读数。"},
        {"id": "A4", "class": "A", "kind": "naming_and_rounding", "severity": "low",
         "title": "术语需拆开：‘闭眼’画面值用 eyeBlink blendshape（1309=0.60），近闭眼帧数用 EAR（1309=0.047）；‘raw’是 softmax 后单帧分；画面 1 位小数用最大余数法",
         "evidence": "ask.py 第 50 行显示 A['blink'] 为‘闭眼’；1309 eyeBlink L/R=0.668/0.533→avg 0.6005，但 EAR=0.0471；近闭眼 6/31 帧按 EAR 阈值。plus.py val() 先把 1000×display 向下取整再按最大余数补 1；1309 display 99.10209→99.1；1295 display 97.44891→97.5（不是四舍五入 97.4）。raw 99.41618 若直接显示会是 99.4。",
         "recommendation": "V5 明确写‘eyeBlink blendshape 0.60（非概率）’与‘EAR 0.047（相对该镜头睁眼基线 0.412 的 11%）’；‘raw’改称‘单帧 softmax 分’；说明最大余数舍入。"},
        {"id": "B1", "class": "B", "kind": "model_calibration_domain", "severity": "core",
         "title": "FER 的‘喜悦’分是 7 类闭集 softmax，未在该人物/该域校准；高分饱和并非笑容强度或情绪概率",
         "evidence": "1430/2167 帧 raw argmax=happiness（66.0%），仅 693 帧 neutral、32 帧 surprise；angry/disgust/fear/sadness 四类从未成为 argmax；raw happy≥90% 有 1060 帧，其中 522 帧 smile<0.05；raw happy 与 smile 相关仅 0.417；1309 raw 99.42% vs 2368 raw 99.996%，而 smile 0.205 vs 0.847、jaw 0.0029 vs 0.125、lipGap 0.006 vs 0.236。官方 RAF-DB 88.27% 是不同数据上的准确率，不是本片/本人的校准。"},
        {"id": "B2", "class": "B", "kind": "model_decision_basis", "severity": "core",
         "title": "1309 的高喜悦对下半脸/嘴部区域高度敏感；1270 和 1226 类似的嘴部模糊也会摧毁喜悦，说明不是‘闭眼导致喜悦’，而是模型把这种下半脸外观稳定读成 happy",
         "evidence": "1309 局部模糊：基线 99.416%、眼周(y52) 98.169%、嘴部(y92) 0.236%；宽区域：99.416%、99.771%、0.042%。1270（睁眼，smile=0.025）基线 99.871%、眼周 98.963%、嘴部 4.368%；1226（短闭眼）基线 99.555%、眼周 98.182%、嘴部 0.115%。这是输入敏感性，不是肌肉贡献百分比。"},
        {"id": "B3", "class": "B", "kind": "frame_localization", "severity": "high",
         "title": "高喜悦在闭眼之前就已饱和：42.33s（1270，睁眼）已 99.87%；1254–1284 全段均值 98.26%；短闭眼 6 帧 99.44–99.71%；因此 43.633s 的 99.1% 不能归因于那次闭眼",
         "evidence": "1254–1284 raw happy min/mean/max=%.2f/%.2f/%.2f（smile 均值 %.3f，眼开）；1285–1315 长闭眼 raw happy %.2f–%.2f；1309 raw=99.416%%、display=99.102%%；短闭眼 1224–1229 raw 99.437–99.712%%。" % (raw_happy[1254:1285].min(), raw_happy[1254:1285].mean(), raw_happy[1254:1285].max(), smile[1254:1285].mean(), raw_happy[1285:1316].min(), raw_happy[1285:1316].max())},
        {"id": "B4", "class": "B", "kind": "laugh_window", "severity": "medium",
         "title": "模型对大幅开口笑有响应，但一旦饱和就维持近 100%，与笑容起伏不同步；‘同一张脸两种 100%’动作结构不同",
         "evidence": "2356 smile=0、raw happy=1.28%；2359 smile=0.031、raw=82.71%；2360 smile=0.429、raw=99.73%；2368 smile=0.847、raw=99.996%（jaw=0.125，lipGap=0.236，EAR=0.252）；2412 smile=0.045 但 lipGap=0.225、raw=99.995%；2420 smile=0.002、raw=99.97%。"},
        {"id": "B5", "class": "B", "kind": "mediapipe_channel_limits", "severity": "medium",
         "title": "MediaPipe 52 通道中 cheekSquintLeft/Right、noseSneerLeft/Right、_neutral 实际为地板值，cheekPuff 近地板；V5 不应拿 cheek/nose 当动作证据",
         "evidence": "2167 有效帧：cheekSquintLeft max=1.0e-5、Right max=8e-6；noseSneerLeft max=6e-5、Right max=8e-6；_neutral max=1.7e-5；cheekPuff max=1.36e-3。无 exact-zero 通道，但 4 位小数输出均为 0.0000；metrics 的 cheek 平均全程 ≈0（max ~1e-5）。可用：mouthSmile、jawOpen、eyeBlink、eyeSquint、browInnerUp/OuterUp/Down、mouthPress/Stretch/Pucker 等（仍是模型系数，不是 FACS 强度或情绪概率）。"},
        {"id": "C1", "class": "C", "kind": "category_error", "severity": "core",
         "title": "把 99.1% 读成‘她 99.1% 开心/她的真实情绪是喜悦’是范畴错误：它是单张对齐人脸的七类外观分类分，不是情绪概率或心理百分比",
         "evidence": "模型只接收 112×112 人脸 crop，无声音、问话、语境、肢体、自述；七类强制 softmax 无 abstain、无校准、无本人基线；99.1% 是模型内部类后验（且未校准）。它不能证明她开心，也不能证明她不开心/不为难；闭眼+轻微微笑完全可能与局促/无奈并存。"},
        {"id": "C2", "class": "C", "kind": "scale_confusion",
         "title": "‘嘴角上提 0.20’与‘喜悦 99.1%’不是同一量纲：0.20 是 MediaPipe mouthSmile 左右均值（0.2046），不是 20% 笑容；99.1% 也不是 0.20 的换算",
         "evidence": "1309：mouthSmileLeft=0.2053、Right=0.2038→smile=0.2046；ear=0.0471；jaw=0.0029；lipGap=0.0060。mouthSmile 也是未校准 blendshape 系数，不是 FACS 强度；它与 FER 分数相关 0.417，只能说明两者测量对象不同。应并列展示但不相除、不相乘、不互为证明。"},
        {"id": "C3", "class": "C", "kind": "editorial_boundary",
         "title": "FER 不能裁决‘为难/局促’的语境解读；V5 应把 FER 降为辅助，以动作+时序+证据为主，情绪词留给人工观感并标注",
         "evidence": "同一帧的模型分类（happy 99.4% raw）与动作（嘴角刚抬 0.20、眼闭）和语境（追问恋爱经历、停 1.03 s、切近景）并列时，只有后者支持‘为难/局促’的观感；模型只是说‘这张对齐人脸在七类里更像 happy’。两者可同时成立，不冲突。",
         "recommendation": "V5 标题/底部解读不要用‘喜悦 99.1%’作情绪结论；改成‘七类外观分类：happy 99.4%（单帧，未校准）；同镜头 9 帧平滑 99.1%’；并同时给 smile/ear 动作和语境证据。"},
    ]

    # ---------------- model selection
    candidates = [
        {"name": "OpenFace 2.x", "role": "AU / landmarks / head pose / gaze", "runtime_install": "C++/CMake + dlib + OpenCV + 下载模型；本机有 cmake/g++，但未安装 dlib、未下载权重；需构建与验证。", "license": "CMU OpenFace license：ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY（OpenFace-license.txt，审计时核对）", "source": "https://github.com/TadasBaltrusaitis/OpenFace/blob/master/OpenFace-license.txt", "adopted": False, "reason": "授权限非商业研究；时间/构建/权重下载成本；AU 也不是情绪标签；在本片无标注验证前不能声称更准。"},
        {"name": "Py-Feat (Detectorv2)", "role": "AU / emotion / valence-arousal / gaze 多任务", "runtime_install": "Python + PyTorch 生态 + 权重下载；当前 .venv 无 torch/feat，models/ 无其权重。", "license": "源码 MIT；v2 multitask 权重限非商业研究，backbone 权重 CC BY-NC 4.0；Aff-Wild2 等有额外研究许可（LICENSES/PYFEAT-V2.md，审计时核对）", "source": "https://py-feat.org/pages/licensing_v2/", "adopted": False, "reason": "权重/数据授权需逐项审查；依赖与权重引入成本高；没有本片标注集，无法证明优于现有 FER。"},
        {"name": "LibreFace", "role": "AU / 表情", "runtime_install": "Python + PyTorch/timm + dlib；requirements.txt 固定 numpy 1.21.6、mediapipe 0.9.0.1、opencv-contrib 4.6.0.66、dlib 19.24.0、timm 0.6.12；与现有 .venv（numpy 1.26.4/mediapipe 0.10.21/cv2 4.11）冲突，需独立环境。", "license": "官方 README 标注 USC research license（非商业研究性质；审计时核对）", "source": "https://github.com/ihp-lab/LibreFace", "adopted": False, "reason": "旧依赖栈/独立环境与授权限制；安装成本与时间不适合本次只读审计；未验证本片准确率。"},
        {"name": "HSEmotion / EmotiEffLib", "role": "7/8 类 AffectNet 表情识别", "runtime_install": "Python + PyTorch/timm 或 ONNX 后端 + 模型权重；当前 .venv 未安装 hsemotion/emotiefflib/torch/onnxruntime，models/ 无权重。", "license": "代码 Apache-2.0（README 声明；权重仍需单独核对）", "source": "https://github.com/av-savchenko/face-emotion-recognition", "adopted": False, "reason": "许可相对宽松，但仍需新运行时/权重；AffectNet 7 类模型官方表验证准确率约 64.7–66.5%（不同数据/任务，不能与 FER 的 RAF-DB 88.27% 直接比）；没有本片人工标注，不能声称更准。"},
    ]
    J["model_selection"] = {
        "existing_mediapipe": {
            "available": "478 landmarks / 52 blendshapes（含 _neutral）；已核验真实、可复现",
            "usable": [k for k in KEY_CHANNELS if channel_stats.get(k, {}).get("status") == "active"],
            "unusable_effectively_zero": status_groups.get("floor_lt_1e-4", []) + status_groups.get("near_floor_lt_2e-3", []),
            "caveat": "可用≠准确/校准：smile/eyeBlink/brow 等是模型系数，不是 FACS 强度或情绪概率；应使用相对基线、时序与多证据。",
        },
        "candidates": candidates,
        "environment_facts": {
            "installed_modules": env["modules_present"], "models_dir": env["models_dir"], "requirements_top": env["requirements_top"],
            "disk_free_gb": env["disk_free_gb"], "cmake": env["cmake"], "gxx": env["g++"],
            "note": "磁盘与编译器不是瓶颈（110 GB 空闲，cmake/g++ 存在）；真正的阻碍是：不得安装新依赖的任务约束、无权重/无标注验证、部分许可非商业限制、以及没有 ground truth 能证明换模型更准。",
        },
        "decision": "本次不引入 OpenFace/Py-Feat/LibreFace/HSEmotion 等；V5 以 MediaPipe 动作指标+时序+证据（原声/字幕/语境/人工观感）为主，FER 降为辅助外观分类读数。FER 只展示单帧/同镜头平滑两种口径、facePx/yaw 质量标记和‘未校准’说明；不作为情绪结论或标题。若未来要换/加模型：先固定许可审查与独立环境，在本片同一批人工标注（外观类别或 AU，不是‘真实情绪’）上做预注册对比与校准，否则不能声称更准。",
        "not_claimed": "未实测任何候选模型；不能声称 OpenFace/Py-Feat/LibreFace/HSEmotion 在本片/本人物上更准确，也不能声称它们能测真实情绪或心理。",
    }

    # ---------------- limits / unresolved
    J["limits"] = [
        "单一 90 秒片段、单一被跟踪者（李艺彤）；无情绪 ground truth、无本人自述、无多评委标注；无法验证‘真实情绪’或判断她是否开心/为难。",
        "没有 YuNet 检测器/官方 5 点；对齐数学与官方 FaceAlignment 完全一致，但 5 点来自 MediaPipe（眼中心/鼻尖/嘴角），不是官方端到端流程；残差 1.1–6.3 px。",
        "只对 15 个关键帧独立重算 FER；没有重跑全 2167 帧（按要求控制耗时）；全片结论基于缓存一致性、平滑复算、CSV 审计和统计，不是全片独立重推。",
        "模糊测试是输入敏感性，不是遮挡/因果消融；只测 12 帧 × 4 带、2 种核；区域跨嘴唇/下巴/鼻唇，不能换算成肌肉贡献或情绪权重。",
        "敏感性仅 6 帧、7 种微扰 + 镜像；仅稳定性观察，不是准确率、置信区间或误差界。",
        "MediaPipe 478/52 只验证了结构与缓存可复现；没有验证其解剖精度、FACS 效度、跨人/跨域校准；cheek/nose 等地板通道不能使用。",
        "身份只复核了关键段与 1254–1315 / 2348–2460 的 ROI、字幕、画面连续性；未用任何人脸识别，未逐段复核全部 28 个镜头；右侧嘉宾不在 ROI，未测。",
        "fer.onnx 只确认是 fer_v3 的截断前缀、cv2 解析失败；无 onnx/onnxruntime，无法看其图/元数据；不猜测其下载来源。",
        "官方资料在 2026-12-17 访问：OpenCV Zoo main 的 README/demo/facial_fer_model.py/LFS 指针/根 LICENSE；模型目录内 LICENSE 链接当时返回 404，以 README 声明与根 LICENSE 为准；官方资料可能更新。",
        "候选模型许可/运行时为审计时从官方仓库页核对，未在本地安装/运行/做法律意见；许可可能变化，发布前需自行复核。",
        "未上传任何视频、原帧、音轨或分析数据到第三方；未安装新依赖；所有计算在本机完成。",
    ]
    J["unresolved"] = [
        "无人工标注的‘外观类别’或 AU ground truth：无法回答 FER 在本片/本人的准确率、拒识率、校准误差，也无法判断换成 AU 模型是否更准。",
        "1309 的低嘴角上提（0.2046）究竟是轻微真实笑意，还是闭唇/唇角基线被 FER 读成 happy：现有数据只能给出‘模型对下半脸敏感 + 分数饱和’，不能给出因果或真实情绪。",
        "为什么会先于闭眼在 1254–1284 就 99% happy：可能是个体基线、轻微闭唇笑、妆造/光线、训练域、或模型偏置；本审计不能在这些解释间定因。",
        "若未来上 OpenFace/Py-Feat/LibreFace/HSEmotion：需独立环境/权重/许可审查、统一预处理与人工标注对比；本次均未验证，不能声称更准。",
        "全片 28 段是否都跟踪到正确人物：只复核关键段；建议 V5 对每个候选窗口保留 ROI 叠图/人工核对记录。",
        "所有 2167 帧的原始 logits：只重算了 15 帧；如要发表逐帧不确定性，需要全量重跑原始输出和校准分析。",
    ]
    J["references"] = {
        "opencv_zoo_fer_readme": "https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition",
        "opencv_zoo_fer_demo": "https://github.com/opencv/opencv_zoo/blob/main/models/facial_expression_recognition/demo.py",
        "opencv_zoo_fer_model_code": "https://github.com/opencv/opencv_zoo/blob/main/models/facial_expression_recognition/facial_fer_model.py",
        "opencv_zoo_fer_lfs_pointer": "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
        "opencv_zoo_license": "https://github.com/opencv/opencv_zoo/blob/main/LICENSE",
        "openface_license": "https://github.com/TadasBaltrusaitis/OpenFace/blob/master/OpenFace-license.txt",
        "pyfeat_v2_licensing": "https://py-feat.org/pages/licensing_v2/",
        "libreface": "https://github.com/ihp-lab/LibreFace",
        "hsemotion_emotiefflib": "https://github.com/av-schenko/face-emotion-recognition",
        "accessed": AUDIT_DATE,
    }

    write_json(OUT / "model_audit.json", J)

    # ---------------- MD
    roi = J["data"]["roi_identity"]
    L = []
    L.append("# V5 模型审计：OpenCV Zoo FER 与 MediaPipe Face Landmarker")
    L.append("")
    L.append(f"审计日期：{AUDIT_DATE} ｜ 片段：`output/20261216_142907_li90c`（2700 帧 / 30 fps / 90 s，1920×1080）｜ 脚本：`scripts/v5/model_audit.py`")
    L.append("")
    L.append("> 结论先行：**没有发现能解释 43.633 s『喜悦 99.1%』的评分链实现错误（A 类）；主要问题在模型分类能力/饱和/校准与域差异（B 类），以及把分类分当情绪或心理百分比（C 类）。** 另有一个真实的实现/质控缺口：全片 60.4% 有效帧属于小脸/侧脸低质量，却仍输出百分比；`models/fer.onnx` 是截断损坏文件但未被使用。")
    L.append("")
    L.append("## 0. 关键数字（先看）")
    L.append("")
    L.append(f"- **模型**：`models/fer_v3.onnx` 4,791,892 B，SHA256 `4f6130…e1a9`，与 OpenCV Zoo 官方 2022july 模型的 Git LFS 指针（同 size、同 oid）一致；可加载，输出 `label` (1,7)。`models/fer.onnx` 4,101,977 B（SHA256 `4162…944f`）恰为该官方模型文件的前 4,101,977 字节、缺末尾 689,915 字节，`cv2.dnn` 解析失败；现有 size+hash 门禁排除，**未使用**。")
    L.append(f"- **1309（43.633 s）**：单帧 raw happy（orig+flip 平均）= **{tf[1309]['raw_happy_pct_csv']:.5f}%**；同镜头 9 帧平滑 display = **{tf[1309]['display_happy_pct_csv']:.5f}%**（画面按最大余数法显示 99.1%）；嘴部区域模糊后 {J['blur_tests']['key_1309']['local_mouth_y92_pct']:.3f}% / {J['blur_tests']['key_1309']['wide_mouth_y92_pct']:.3f}%，眼周模糊后 {J['blur_tests']['key_1309']['local_eye_y52_pct']:.3f}% / {J['blur_tests']['key_1309']['wide_eye_y52_pct']:.3f}%。")
    L.append(f"- **不是闭眼造成的高分**：1270 帧（42.333 s，**眼睛睁开**，smile={tf[1270]['smile']:.4f}）raw 已 **{tf[1270]['raw_happy_pct_csv']:.2f}%**；短闭眼 1224–1229（6 帧）raw 99.44–99.71%；长闭眼 1285–1315（31 帧）raw 95.16–99.42%；1254–1284（闭眼前）均值 {raw_happy[1254:1285].mean():.2f}%。")
    L.append(f"- **同段后文**：2368 帧（78.933 s，露齿笑）raw **{tf[2368]['raw_happy_pct_csv']:.4f}%**、smile {tf[2368]['smile']:.3f}、jaw {tf[2368]['jaw']:.3f}、lipGap {tf[2368]['lipGap']:.3f}；与 1309（smile {tf[1309]['smile']:.3f}、jaw {tf[1309]['jaw']:.4f}、lipGap {tf[1309]['lipGap']:.4f}、EAR {tf[1309]['ear']:.4f}）都近满分，**动作结构明显不同**。")
    L.append(f"- **实现链**：5 点/模板/对齐与官方 FaceAlignment 数学等价（解最大差 {J['preprocess']['alignment_check']['official_solver_max_abs_diff_all']:.1e}；7 个真实帧裁片像素差 0）；RGB、`/127.5−1` 与官方一致；原始输出是 logits（和 {min(logit_sums):.3f}…{max(logit_sums):.3f}，不是概率），softmax **只做一次**（做两次会把 1309 压到约 {double_softmax:.1f}%）；镜像平均；9 帧高斯平滑**不跨镜头**；15 帧独立重算与缓存最大差 {max_raw_delta_pp:.5f} 个百分点；CSV 保留 raw 与 display 两套 7 列。")
    L.append(f"- **质量**：2167 有效 / 2700；`facePx`（两眼间距）中位数 {np.median(fp[valid]):.1f} px；按视频自己的 `lowq` 定义（facePx<60 或 |yaw|>40）有 **{int(lowq.sum())} 帧（{lowq.sum()/valid.sum()*100:.1f}%）**；1108 帧仅 {fp[1108]:.1f} px 却 raw {raw_happy[1108]:.2f}%。检测失败/未入镜**没有**被当 0：533 个无效帧的 raw/display 为空、npy 为 NaN。")
    L.append(f"- **MediaPipe**：实测 478 点、52 通道（含 `_neutral`）；7 个真实帧重跑与缓存 `xyz` 差 0、blendshape 差 <5e-8。**没有**比特级全零通道；`cheekSquintL/R`（max≈1e-5）、`noseSneerL/R`（max 6e-5/8e-6）、`_neutral`（max 1.7e-5）是地板值、`cheekPuff`（max 1.36e-3）近地板，**均不可用**；`cheek` 指标全程 ≈0。")
    sens1309 = next(r for r in sens_rows if r["frame"] == 1309)
    L.append(f"- **小样本敏感性**：{len(SENS_FRAMES)} 帧镜像/平移 ±1 px/旋转 ±2°/缩放 ±2%/抖动 σ=1 px；1309 的 happy 变化 {sens1309['min_happy_pct']:.2f}–{sens1309['max_happy_pct']:.2f}%，全部仍以 happiness 为最高类；这是稳定性观察，**不是准确率**。")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 1. 审计方法、可复现性与范围")
    L.append("")
    L.append("- **只读输入**：`scripts/focus/measure_li.py`、`measure_next.py`、`check_fer.py`、`check_local.py`、`plus.py`、`ask.py`；`output/20261216_142907_li90c/{meta.json,metrics.csv,xyz.bin,source.mp4}`；`publish/Li90Plus/{scores.npy,逐帧表情分布.csv}`；`publish/LiAsk/{局部复测.csv,区域复测.csv,复测说明.md}`；`publish/Li90/{分析与复现.md}`；`publish/Li4/*`；`models/*`。")
    L.append("- **只写**：本报告的 `model_audit.md`、`model_audit.json`，以及 `tmp/v5/model_audit/` 下 15 个对齐裁片、contact sheet 和少量整帧缩略图（复核用，非交付）。旧脚本、旧成片、旧数据未改动。")
    L.append("- **运行环境**：Python " + env["python"] + "；cv2 " + env["cv2"] + "；numpy " + env["numpy"] + "；scipy " + env["scipy"] + "；mediapipe " + env["mediapipe"] + "。未安装任何新依赖；未联网；未上传。外部官方资料于 " + AUDIT_DATE + " 通过只读网页核对，关键值已固化在脚本常量中，重跑不需要网络。")
    L.append("- **做法**：顺序解码到第 2412 帧取 15 个关键帧；独立用 `cv2.dnn.readNetFromONNX` 对每个关键帧做原图/镜像两次推理并平均；独立复算 9 帧同镜头高斯平滑；独立重跑 MediaPipe Face Landmarker（同 ROI、同阈值）比对 478/52；按旧协议重做局部/宽区域模糊测试；对 6 帧做镜像及对齐微扰；核对续段缓存；检查旧脚本实现与官方代码。**没有重跑全片 FER**（按要求只做关键帧）。")
    L.append("- **复现**：在项目根目录运行 `.venv/Scripts/python scripts/v5/model_audit.py`；约需十几到几十秒（解码到 2412 帧 + 约 300 次小图推理 + 7 帧 MediaPipe + 统计）；运行后重写两个输出文件。")
    L.append("")
    L.append("## 2. 模型文件、来源、版本、许可、输入输出")
    L.append("")
    L.append(md_table(["文件", "大小 (B)", "SHA256", "状态 / 用途"], [
        ["`models/fer_v3.onnx`", f"{len(fv3_bytes):,}", f"`{fv3_sha}`", "官方 2022july MobileFaceNet；可加载；**实际使用**"],
        ["`models/fer.onnx`", f"{len(fer_bytes):,}", f"`{bad_sha}`", "= fer_v3 前 4,101,977 字节；缺 689,915 字节；解析失败；**未使用**"],
        ["`tmp/fer-alt.onnx`", f"{(FER_ALT.stat().st_size if FER_ALT.exists() else 0):,}", f"`{alt_sha}`", "同 fer_v3；measure_li 的回退候选，本次未触发"],
        ["`models/face_landmarker.task`", f"{LANDMARKER.stat().st_size:,}", f"`{lm_sha}`", "= meta.model；实际使用；见第 4 节"],
    ]))
    L.append("")
    L.append("- **来源/版本**：OpenCV Zoo `models/facial_expression_recognition/`，官方文件名 `facial_expression_recognition_mobilefacenet_2022july.onnx`（本地重命名为 `fer_v3.onnx`）；官方 Git LFS 指针 `oid sha256:4f6130…e1a9, size 4,791,892`，与本地逐项一致。README 说明其基于 **MobileFaceNet** 主干、Progressive Teacher 方法，7 类 `angry, disgust, fearful, happy, neutral, sad, surprised`；官方 demo 用 YuNet 检测器 + 5 点对齐。官方 README 给出 **RAF-DB accuracy 88.27%**（Progressive Teacher）——这是不同数据集/任务的准确率，不是本片准确率，也不是概率校准。")
    L.append("- **许可**：OpenCV Zoo README 写明“All files in this directory are licensed under Apache 2.0 License”；仓库根 `LICENSE` 为 Apache-2.0 全文。审计时模型目录下的 `LICENSE` 相对链接返回 404，故以 README 声明与根 LICENSE 为准。")
    L.append("- **输入输出**：`data` 输入 `(1,3,112,112)`，112×112 RGB、`x/127.5−1`；输出 `label`，shape `(1,7)`；`getLayerNames()` 99 层；实测输出为**未归一化 logits**（测试帧和 −0.155…0.812），不是概率。官方 demo 只取 `argmax`（`getDesc` 映射 7 类），**不输出百分比**；99.1% 是本项目对 logits 做 softmax 后的派生读数。")
    L.append(f"- **`fer.onnx` 的结论**：4,101,977 B 的文件与 `fer_v3.onnx` 前 4,101,977 字节逐字节相同（`exact_prefix=True`），缺最后 689,915 字节；`cv2.dnn.readNetFromONNX` 报 `Failed to parse ONNX model`。现有 `measure_li.py`/`measure_next.py` 先按 `size==4791892 且 sha256==4f6130…` 筛候选，`fer.onnx` 因两项都不符被排除；`models/fer_v3.onnx` 通过，`tmp/fer-alt.onnx` 只是同内容备份。**未用于任何旧读数，也未用于本审计。** 建议隔离/删除以免误用。")
    L.append("")
    L.append("## 3. 预处理与对齐：官方 vs 代码")
    L.append("")
    L.append(md_table(["项目", "官方 `facial_fer_model.py` / `README`", "`measure_li.py` / 本审计复算", "核对"], [
        ["输入尺寸", "对齐到 112×112", "`cv.warpAffine(...,(112,112))`", "一致"],
        ["颜色/归一化", "BGR→RGB；/255；(x−0.5)/0.5", "`blobFromImage(BGR, scale=1/127.5, mean=127.5, swapRB=True)`", "等价；张量最大差 6e-8，logit 差 9.5e-7"],
        ["5 点定义", "YuNet：右眼、左眼、鼻尖、右嘴角、左嘴角（受试者左右）", "`mean([33,133,159,145])`、`mean([263,362,386,374])`、`1`、`61`、`291`", "点序一致（画面左=受试者右）；源不同：MediaPipe 眼中心替代 YuNet"],
        ["模板", "`std_points`：`[38.2946,51.6963] [73.5318,51.5014] [56.0252,71.7366] [41.5493,92.3655] [70.7299,92.2041]`", "完全相同 `REF`", "一致（到小数位）"],
        ["求解器", "非反射相似变换最小二乘（`__findNonreflectiveSimilarity`）", "Procrustes SVD：`Q=(u@v)*(s.sum()/sum(dx²))`；`M=[Q.T, mean_diff]`", "与官方解最大差 1.3e-11；7 帧裁片像素差 0"],
        ["warp 方向", "`cv2.warpAffine(image, tfm, (112,112))`，`tfm` 为 camera→template", "`M` 为 template→camera，配 `WARP_INVERSE_MAP`（M 当 dst→src）", "等价；camera 点经 `M⁻¹` 投影回模板残差仅 1.1–6.3 px；反向 warp 误差 1,300–4,500 px"],
        ["裁剪", "对整帧按 5 点做相似 warp；无额外 bbox 裁剪", "对整帧 warp；无额外 bbox；输出含头发/背景", "一致"],
    ]))
    L.append("")
    L.append(f"- **7 个真实帧的裁片验证**：5 点投影残差均值 {min(res_means):.2f}–{max(res_means):.2f} px、最大 {min(res_maxs):.2f}–{max(res_maxs):.2f} px；这是 5 点/4 自由度相似变换的最小二乘残差（鼻尖/嘴角本来就不能与眼同时重合），不是错位。所有 2167 有效帧：`det(Q)>0`（{rnd(detQ.min(),3)}–{rnd(detQ.max(),3)}，负值 0 个），5 点顺序异常 0 个。裁片保存在 `tmp/v5/model_audit/`（`tile_*.png`、`aligned_contact_sheet.jpg`）；人工复看 1309、2368、1108、1270、1226 等：正立、眼在 y≈52、嘴在 y≈92，符合模板。")
    L.append(f"- **与官方不是 bit-identical 端到端**：官方用 YuNet 的 5 点（单点眼睛位置）；本项目没有 YuNet，用 MediaPipe 的眼中心/鼻尖/嘴角。对齐数学与模板完全等价，但 5 点来源不同；没有 YuNet 无法直接量化这一差异。视觉与残差显示裁片正确，且分数不因小的对齐微扰而改变（见第 8 节）。")
    L.append("- **RGB/BGR 实测**：1309 正确预处理与官方等价式 logit 最大差 9.5e-7；若故意 `swapRB=False`（BGR 直接喂）1309 happy 仍 97.96%（logit 差 0.86），说明错误通道顺序在这一帧也不会把它从 100 拉到 0；但代码用的是正确 RGB。")
    L.append("")
    L.append("## 4. MediaPipe：478 点、52 blendshape 是否真实；哪些通道不可用")
    L.append("")
    L.append(f"- 用 `models/face_landmarker.task`（SHA256 `{lm_sha[:12]}…`，与 meta.model 一致）+ mediapipe {env['mediapipe']}，按 extract.py 同样的 ROI、`num_faces=1`、检测阈值 0.35/存在阈值 0.40，重跑 7 帧：**每帧 478 landmarks、52 blendshape 类别**。与缓存 `xyz.bin` 逐元素最大差 **0.0**；与 `metrics.csv` 的 blendshape 最大差 **<5e-8**（如 1309：smileL 0.2053、smileR 0.2038、jawOpen 0.0029、eyeBlink L/R 0.6680/0.5330，均与缓存一致）。")
    L.append("- 52 类别 = `_neutral` + 51 个动作名；`metrics.csv` 中对应列齐全。**478 点包含 468 面部网格 + 10 虹膜点**；本审计只核对了输出长度与缓存逐元素一致，没有评估 Iris/网格的解剖精度。")
    L.append(md_table(["类别", "通道", "2167 有效帧 max", "均值", "判断"], [
        ["地板（<1e-4）", "`cheekSquintLeft`", "1.0e-5", "~1e-6", "不可用；`cheek` 指标由它平均，全程 ≈0"],
        ["地板（<1e-4）", "`cheekSquintRight`", "8e-6", "~9e-7", "不可用"],
        ["地板（<1e-4）", "`noseSneerLeft`", "6.0e-5", "~7e-6", "不可用"],
        ["地板（<1e-4）", "`noseSneerRight`", "8e-6", "~1e-6", "不可用"],
        ["地板（<1e-4）", "`_neutral`", "1.7e-5", "~2e-6", "不可作“中性基准”强度"],
        ["近地板（<2e-3）", "`cheekPuff`", "1.36e-3", "8.7e-5", "实际也不可用"],
        ["可用（范围大）", "`mouthSmileLeft/Right`", "0.877 / 0.864", "0.103 / 0.103", "嘴角上提的 blendshape 系数"],
        ["可用（范围大）", "`jawOpen`", "0.354", "0.034", "下颌张开系数；2368=0.125"],
        ["可用（范围大）", "`eyeBlinkLeft/Right`", "0.823 / 0.724", "0.217 / 0.142", "闭眼 blendshape；1309 平均 0.6005"],
        ["可用（范围大）", "`eyeSquintL/R`, `browInnerUp`, `browOuterUp*`, `browDown*`", "0.83 / 0.97 / 0.91 / 0.50", "—", "可作为相对动作曲线（仍非 FACS 强度）"],
        ["可用（范围大）", "`mouthPress*`, `mouthPucker`, `mouthStretch*`", "0.70 / 0.99 / 0.52", "—", "可作相对动作；需按镜头/个人基线解读"],
    ]))
    L.append("")
    L.append("- **“全零”的准确说法**：没有通道是比特级全程 0；上述 5 个是 max<1e-4、均值 ~1e-6 的数值地板（4 位小数输出全为 `0.0000`）；`cheekPuff` 最大也只 1.4e-3。把它们称为“全零”会掩盖“并非严格 0”的事实，但作为动作证据都不可用。")
    L.append("- **影响**：现有 Li90Plus/LiAsk 成片主要用 `smile=avg(mouthSmileL,R)`、`blink=avg(eyeBlinkL,R)`、`browUp`；未用 `cheek`/`noseSneer` 做曲线，故这些地板通道没有进入旧结论；V5 也不要新增“颧骨上提/鼻翼皱起”的证据。可用通道也不等于情绪/心理；只是相对系数。`mouthSmile` 全片 p50=0.007、p90=0.419、max=0.858；1309 为 0.2046（L 0.2053、R 0.2038）。")
    L.append("- **命名注意**：旧画面里“闭眼”显示的是 `A['blink']`（eyeBlink 均值），不是 EAR，也不是闭眼概率；1309 的 eyeBlink 均值 0.6005 看似“只有 0.6”，但 EAR=0.0471 已经闭合。近闭眼 6/31 帧的判定用的是 EAR。V5 应分栏写清，避免观众以为“0.60 就是 60% 闭眼”。")
    L.append("")
    L.append("## 5. 后处理、镜像、平滑、缓存与 1309 的 raw/display 差异")
    L.append("")
    L.append("### 5.1 类别顺序与 softmax")
    L.append("- 官方 7 类顺序：`angry, disgust, fearful, happy, neutral, sad, surprised`；本项目列名：`anger, disgust, fear, happiness, neutral, sadness, surprise`。**happy 为下标 3**，与代码 `raw_happiness_%` 映射一致；没有重排/错位。")
    L.append(f"- 模型原始输出是 logits。测试帧 logits 和范围 **{min(logit_sums):.3f}…{max(logit_sums):.3f}**（1309 为 {tf[1309]['logits_sum']:.3f}），既不归一也非全正；因此 `infer()` 的条件 `abs(sum−1)<1e-4 and min>=0` 在 15 帧全部为假，**每帧恰好一次 `scipy.special.softmax`**。不是重复 softmax。若重复做一次，1309 会从 99.42% 掉到约 **{double_softmax:.1f}%**（反向佐证）。softmax 对 argmax 无影响；官方 demo 不显示概率，百分比是本项目为可视化加的。")
    L.append("- CSV 每行 raw/display 各自 7 类之和为 100（最大偏差约 2e-5 个百分点，仅 5 位小数舍入）；有效行无缺失、无效行为空。")
    L.append("")
    L.append("### 5.2 镜像推理")
    L.append("- 代码对每个 112×112 tile 做 `infer(tile)` 与 `infer(cv.flip(tile,1))`，取 7 类概率均值；官方 demo 不做镜像。对 1309：orig 99.2932%、flip 99.5391%、平均 99.4162%。多数测试帧差异 <0.3 pp；最大是 1295：orig 98.8961%、flip 96.5557%、平均 97.7259%（差 2.34 pp），说明左/右脸不对称时镜像平均会改变读数；但没有改变 1309 的高分，也不是官方步骤，属于本项目的稳健化选择，应注明。")
    L.append("")
    L.append("### 5.3 9 帧高斯平滑：是否跨镜头")
    L.append(f"- 实现：`gaussian_filter1d(raw[run], 1.65, axis=0, radius=4, mode='nearest')` → 9 帧窗口，权重对称（1309 窗口：{', '.join(f'{v:.4f}' for v in w)}）；之后行归一。分段按 **valid 连续且 shot 相同**；无效帧或切镜重开。")
    L.append(f"- 独立复算全部 2167 有效行：与 CSV `display_*` 最大差 **{smooth_max_pp:.2e} pp**；`scores.npy` 与 CSV display 最大差 **{npy_vs_disp_pp:.2e} pp**。共 {len(runs_meta)} 个 run，**跨多个镜头的 run 数 = {len(spanning)}**。")
    L.append(f"- 反事实：若错误地把全片（有效行）一起平滑，与现有 display 的最大差达 **{gdiff.max():.2f} pp**，{int((gdiff>0.1).sum())} 帧差 >0.1 pp（如帧 {global_smooth['top_examples'][0]['frame']} 差 {global_smooth['top_examples'][0]['diff_pp']:.2f} pp、帧 {global_smooth['top_examples'][1]['frame']} 差 {global_smooth['top_examples'][1]['diff_pp']:.2f} pp）。本实现没有跨镜头/跨缺口泄漏；旧说明“只在同一镜头内平滑”属实。")
    L.append("")
    L.append("### 5.4 1309：raw 99.42 → display 99.10 的逐项分解")
    L.append(md_table(["帧", "权重", "raw happy %", "display happy %", "smile", "EAR"], [[r["frame"], f"{r['weight']:.5f}", f"{r['raw_happy_pct']:.4f}", f"{r['display_happy_pct']:.4f}", f"{r['smile']:.4f}", f"{r['ear']:.4f}"] for r in win1309]))
    L.append("")
    L.append(f"- 加权计算：`Σ w·raw = {manual_1309:.5f}%`，与 CSV display {disp[1309,3]*100:.5f}% 一致。raw {raw[1309,3]*100:.5f}% 与 display {disp[1309,3]*100:.5f}% 的差 **{raw[1309,3]*100 - disp[1309,3]*100:+.5f} pp** 来自邻帧 1305/1310/1311 等较低值（1305 98.18%、1310 98.97%、1311 98.44%），**不是四舍五入，也不是两条不同模型**。")
    L.append("- 舍入：`plus.py` 的 `val()` 用 1000×display 截断 + 最大余数补足；1309 display=99.10209 → 余数分配后 happy=991‰ → 画面 **99.1%**；raw=99.41618 若直接显示是 **99.4%**。注意 1295 的 display=97.44891 经最大余数法显示 **97.5%**（不是普通四舍五入的 97.4%）——旧说明的 97.5% 来源正确，但这是最大余数法，不是常规四舍五入。")
    L.append("- 画面中的“单帧复测 99.42%”是 raw；“喜悦 99.1%”是 9 帧平滑 display。两者差 0.31 pp，均远高于 90%，所以“是否平滑”解释不了高分本身，只解释 99.42 与 99.10 的口径差。")
    L.append("")
    L.append("### 5.5 独立重算 vs 缓存（15 帧）")
    L.append(md_table(["帧", "t(s)", "shot", "facePx", "yaw°", "smile", "EAR", "orig%", "flip%", "avg/raw%", "raw CSV%", "display%", "Δpp"], [[t["frame"], f"{t['time_s']:.3f}", t["shot"], f"{t['facePx']:.1f}", f"{t['yaw_deg']:.2f}", f"{t['smile']:.4f}", f"{t['ear']:.4f}", f"{t['orig_happy_pct']:.3f}", f"{t['flip_happy_pct']:.3f}", f"{t['avg_happy_pct']:.4f}", f"{t['raw_happy_pct_csv']:.4f}", f"{t['display_happy_pct_csv']:.4f}", f"{t['recompute_delta_happy_pp']:+.5f}"] for t in tested]))
    L.append("")
    L.append(f"- 15 帧全类别重算 vs CSV raw 最大绝对差 **{max_all_delta_pp:.5f} pp**（happy 最大 {max_raw_delta_pp:.5f} pp），远优于 0.1 pp 容差；最大差出现在 2356（{tf[2356]['recompute_delta_happy_pp']:+.4f} pp），推测为 cv2 线程/解码的微小数值差。1309 重算 raw **{tf[1309]['avg_happy_pct']:.5f}%** 对缓存 {tf[1309]['raw_happy_pct_csv']:.5f}%。")
    L.append("- CSV 同时保留 `raw_*_%` 与 `display_*_%` 各 7 列；`scores.npy` 保存的是 display 的 0–1 值（18 位小数），不含 raw。无效帧 raw/display 空、npy NaN；**没有当 0**，平滑也未用 0 填补。")
    L.append("")
    L.append("### 5.6 续段 `measure_next.py`（LiNext → publish/Li4）")
    if cont and "frames" in cont:
        L.append(f"- LiNext：{cont['frames']} 帧 / {cont['seconds']} s；raw valid {cont['raw_valid']}；`measure_next.py` 额外置无效：`facePx<32` 或帧 4294–4347 → 门控后有效 **{cont['gated_valid']}**（排除 {cont['removed_by_gate']}）。")
        L.append(f"- 4294–4347 的 54 帧 facePx 为 {cont['range_4294_4347_facePx_min_max'][0]}–{cont['range_4294_4347_facePx_min_max'][1]}，全部 <32，所以该范围门控**冗余**；实际排除的是 269 帧小脸。")
        L.append(f"- Li4 缓存与平滑独立复算最大差 {cont['smoothing_max_abs_diff_pp']:.2e} pp；npy vs CSV display {cont['npy_vs_display_max_pp']:.2e} pp；CSV 仍保留 raw+display；display top 类：{cont['display_top_counts']}。同模型/同预处理/同 softmax/同镜像/同 9 帧同镜头平滑；未对续段关键帧重推 FER（只验缓存一致性）。")
        L.append("- 两个测量脚本的差异只有 quality gate：Li90Plus 的 `measure_li.py` **不设 facePx/yaw 门限**（低质帧也算），LiNext 的 `measure_next.py` 设 facePx<32；两者都不是“检测失败当 0”。V5 应统一并更严格。")
    L.append("")
    L.append("## 6. 人物、镜头、ROI 与质量")
    L.append("")
    L.append(f"- **有效性与镜头**：2700 帧中 **{int(valid.sum())}** 帧有效（{valid.sum()/n*100:.1f}%），无效 {invalid_total}：其中未入镜/无 ROI {no_roi} 帧、有 ROI 但 MediaPipe 未检出 {detection_fail_in_roi} 帧。shot 11（1254–1315）62/62 有效；shot 24（2348–2460）113/113 有效。")
    L.append("- **1253–1316 的实际边界**：1253 帧 `shot=-1, valid=0`；shot 11 是 **1254–1315**（42.800–43.833 s）；1316 起切到 shot 12 单人近景。旧说“1253–1316”是宽松写法，不应把 1253 或 1316 算进分屏左侧。")
    L.append(f"- **1254–1315 分屏左侧是李艺彤**：ROI `[110,0,710,700]`；全部 478 点 x 范围 {roi['split_left_1254_1315']['landmark_x_min_max'][0]}–{roi['split_left_1254_1315']['landmark_x_min_max'][1]}（<960，全在左半屏与 ROI 内，inside={roi['split_left_1254_1315']['inside_fraction']}）；帧 1316 紧接近景同一双辫/藏青 Polo 人物；1226 字幕“李艺彤 就是”。右半屏另一位嘉宾不在 ROI，**未测**。1254 字幕说话人是靳梦佳（提问者），不能据此给右侧人物定名。")
    L.append(f"- **2348–2460 也是李艺彤**：双人镜头左侧（ROI `[160,0,660,630]`；全部 478 点 x {roi['later_group_left_2348_2460']['landmark_x_min_max'][0]}–{roi['later_group_left_2348_2460']['landmark_x_min_max'][1]}，<960，inside={roi['later_group_left_2348_2460']['inside_fraction']}）。右侧红裙嘉宾在 ROI 外、未测；2348/2460 字幕标“赵奕欢”发言，指的是右侧说话者，不是被跟踪的左脸。2461 起切 shot 25。")
    L.append("- **未发现错人/跨镜头平滑**：本审计范围内关键帧及上述两段的 ROI 点均在目标区域；平滑 run 跨镜头数 0。未对人脸做身份识别，详见限制。")
    L.append(f"- **质量**：`facePx` 是 `dist(33,263)` 两眼间距（不是脸宽）；有效帧 min/p25/中位/p75/max = {', '.join(f'{v:.1f}' for v in np.nanpercentile(fp[valid], [0,25,50,75,100]))} px；|yaw| p50/p75/p90/p95/p99/max = {', '.join(f'{v:.1f}' for v in np.nanpercentile(np.abs(yaw[valid]), [50,75,90,95,99,100]))}°。`facePx<60` 有 {int((valid&(fp<60)).sum())} 帧，`|yaw|>40` 有 {int((valid&(np.abs(yaw)>40)).sum())} 帧，并集低质量 **{int(lowq.sum())}/{int(valid.sum())} = {lowq.sum()/valid.sum()*100:.1f}%**。")
    L.append(f"- **低质量仍出数**：1108 帧（36.933 s，全景小脸）facePx={fp[1108]:.1f}、raw happy={raw_happy[1108]:.2f}%、display={disp_happy[1108]:.2f}%；`plus.py` 只把 badge 改为“慎读·小脸”，`val()` 仍返回 7 类百分比；`ask.py` 在 lowq 时只是不显示“逐帧更新”badge，百分比也仍显示。`measure_li.py` 无任何 facePx/yaw 过滤。这是 **A 类质控缺口**，会让模型在 44 px 小脸上“自信地”给 99.8% 被当正常读数；1309 本身质量好（facePx {fp[1309]:.1f}、|yaw| {abs(yaw[1309]):.2f}°），不受此影响。")
    L.append(f"- **高喜悦与质量/base rate**：raw top=happiness {raw_counts['happiness']}/{int(valid.sum())}（{raw_counts['happiness']/valid.sum()*100:.1f}%），top=neutral {raw_counts['neutral']}，surprise {raw_counts['surprise']}，其余 4 类 **0**；display top=happiness {disp_counts['happiness']}、neutral {disp_counts['neutral']}、surprise {disp_counts['surprise']}。raw happy≥90% {int(happy90.sum())} 帧（≥99% {int(happy99.sum())}）；raw top happy 中 smile<0.10 有 {quality['top_raw_happy_with_smile_lt0.10']} 帧、<0.05 有 {quality['top_raw_happy_with_smile_lt0.05']} 帧；happy≥90% 且 smile<0.05 有 {quality['happy90_with_smile_lt0.05']} 帧。raw happy 与 smile 相关仅 **{quality['corr_raw_happy_vs_smile']:.3f}**。这些不是“她一直开心”的证明，而是模型在该域易把多种外观判为 happy 的 base-rate/饱和证据。")
    L.append("")
    L.append(md_table(["shot", "n", "facePx中位", "|yaw|中位", "lowq%", "raw happy≥90%", "smile中位", "raw happy中位"], [[r["shot"], r["n_valid"], f"{r['facePx_median']:.1f}", f"{r['abs_yaw_median']:.1f}", f"{r['lowq_pct']:.0f}", f"{r['raw_happy_ge90_pct']:.0f}", f"{r['smile_median']:.3f}", f"{r['raw_happy_median']:.1f}"] for r in by_shot if r["shot"] in (9, 10, 11, 12, 24, 25, 27)]))
    L.append("")
    L.append("（仅列与核心问题相关的镜头；全 28 镜头见 JSON `data.by_shot`。shot 11 全 62 帧都是高质帧，98% raw happy≥90%；shot 24 全 113 帧高质，89% raw happy≥90%。）")
    L.append("")
    L.append("## 7. 核心问题：43.633 s 为什么高喜悦而 smile≈0.20？")
    L.append("")
    L.append("### 7.1 先还原动作与数值")
    L.append(md_table(["帧/时间", "状态", "EAR", "eyeBlink avg", "smile", "jawOpen", "lipGap", "facePx/yaw", "raw happy%", "display happy%"], [
        ["1226 / 40.867", "短闭眼（6 帧中）", f"{tf[1226]['ear']:.4f}", f"{tf[1226]['blink']:.3f}", f"{tf[1226]['smile']:.4f}", f"{tf[1226]['jaw']:.4f}", f"{tf[1226]['lipGap']:.4f}", f"{tf[1226]['facePx']:.1f}/{tf[1226]['yaw_deg']:.1f}°", f"{tf[1226]['raw_happy_pct_csv']:.2f}", f"{tf[1226]['display_happy_pct_csv']:.2f}"],
        ["1270 / 42.333", "闭眼前，睁眼", f"{tf[1270]['ear']:.4f}", f"{tf[1270]['blink']:.3f}", f"{tf[1270]['smile']:.4f}", f"{tf[1270]['jaw']:.4f}", f"{tf[1270]['lipGap']:.4f}", f"{tf[1270]['facePx']:.1f}/{tf[1270]['yaw_deg']:.1f}°", f"{tf[1270]['raw_happy_pct_csv']:.2f}", f"{tf[1270]['display_happy_pct_csv']:.2f}"],
        ["1295 / 43.167", "长闭眼中，嘴角平", f"{tf[1295]['ear']:.4f}", f"{tf[1295]['blink']:.3f}", f"{tf[1295]['smile']:.4f}", f"{tf[1295]['jaw']:.4f}", f"{tf[1295]['lipGap']:.4f}", f"{tf[1295]['facePx']:.1f}/{tf[1295]['yaw_deg']:.1f}°", f"{tf[1295]['raw_happy_pct_csv']:.2f}", f"{tf[1295]['display_happy_pct_csv']:.2f}"],
        ["1305 / 43.500", "长闭眼中，嘴角刚动", f"{tf[1305]['ear']:.4f}", f"{tf[1305]['blink']:.3f}", f"{tf[1305]['smile']:.4f}", f"{tf[1305]['jaw']:.4f}", f"{tf[1305]['lipGap']:.4f}", f"{tf[1305]['facePx']:.1f}/{tf[1305]['yaw_deg']:.1f}°", f"{tf[1305]['raw_happy_pct_csv']:.2f}", f"{tf[1305]['display_happy_pct_csv']:.2f}"],
        ["**1309 / 43.633**", "**长闭眼中，嘴角 0.20**", f"**{tf[1309]['ear']:.4f}**", f"**{tf[1309]['blink']:.3f}**", f"**{tf[1309]['smile']:.4f}**", f"**{tf[1309]['jaw']:.4f}**", f"**{tf[1309]['lipGap']:.4f}**", f"**{tf[1309]['facePx']:.1f}/{tf[1309]['yaw_deg']:.1f}°**", f"**{tf[1309]['raw_happy_pct_csv']:.2f}**", f"**{tf[1309]['display_happy_pct_csv']:.2f}**"],
        ["1315 / 43.833", "长闭眼末，嘴角 0.50", f"{tf[1315]['ear']:.4f}", f"{tf[1315]['blink']:.3f}", f"{tf[1315]['smile']:.4f}", f"{tf[1315]['jaw']:.4f}", f"{tf[1315]['lipGap']:.4f}", f"{tf[1315]['facePx']:.1f}/{tf[1315]['yaw_deg']:.1f}°", f"{tf[1315]['raw_happy_pct_csv']:.2f}", f"{tf[1315]['display_happy_pct_csv']:.2f}"],
        ["1316 / 43.867", "切近景，低头闭眼", f"{tf[1316]['ear']:.4f}", f"{tf[1316]['blink']:.3f}", f"{tf[1316]['smile']:.4f}", f"{tf[1316]['jaw']:.4f}", f"{tf[1316]['lipGap']:.4f}", f"{tf[1316]['facePx']:.1f}/{tf[1316]['yaw_deg']:.1f}°", f"{tf[1316]['raw_happy_pct_csv']:.2f}", f"{tf[1316]['display_happy_pct_csv']:.2f}"],
        ["**2368 / 78.933**", "**露齿笑，睁眼/眯眼**", f"**{tf[2368]['ear']:.4f}**", f"**{tf[2368]['blink']:.3f}**", f"**{tf[2368]['smile']:.4f}**", f"**{tf[2368]['jaw']:.4f}**", f"**{tf[2368]['lipGap']:.4f}**", f"**{tf[2368]['facePx']:.1f}/{tf[2368]['yaw_deg']:.1f}°**", f"**{tf[2368]['raw_happy_pct_csv']:.3f}**", f"**{tf[2368]['display_happy_pct_csv']:.3f}**"],
        ["2412 / 80.400", "笑末，眼闭/嘴仍张", f"{tf[2412]['ear']:.4f}", f"{tf[2412]['blink']:.3f}", f"{tf[2412]['smile']:.4f}", f"{tf[2412]['jaw']:.4f}", f"{tf[2412]['lipGap']:.4f}", f"{tf[2412]['facePx']:.1f}/{tf[2412]['yaw_deg']:.1f}°", f"{tf[2412]['raw_happy_pct_csv']:.2f}", f"{tf[2412]['display_happy_pct_csv']:.2f}"],
    ]))
    L.append("")
    L.append("- **短闭眼 6 帧**：按镜头开头稳定睁眼段 1204–1221 的 EAR 中位数 0.4124 → 阈值 0.1031；低于阈值的为 **1224–1229**（0.0659, 0.0820, 0.0531, 0.0561, 0.0845, 0.0915），6 帧 ≈ 0.20 s；期间 raw happy 99.44–99.71%。")
    L.append("- **长闭眼 31 帧**：镜头开头稳定睁眼段 1254–1284 的 EAR 中位数 0.3397 → 阈值 0.0849；低于阈值的为 **1285–1315**（0.0567…0.0298），31 帧 = 1.033 s（切镜到 1316 截止）；raw happy 95.16–99.42%。")
    L.append("- **口径敏感性**：若错误地把整个镜头（含闭眼帧）拿来算中位数，shot 10 阈值 0.083 只得到 4 帧（1224–1227），shot 11 阈值 0.031 得到 7 帧零散（1300–1301、1303、1308、1313–1315）。所以“6 帧/31 帧”依赖于‘稳定睁眼段基线’这个定义；旧文档的 0.412/0.340 对应 1204–1221 / 1254–1284 开头段，可以复现，但必须在报告里写明。")
    L.append("- **闭眼不是触发条件**：1254–1284 全程睁眼（除 1284 EAR 0.188 过渡），raw happy 均值 98.26%（min 88.40%）；1270 单帧 99.87%；短闭眼 6 帧也都 99.44%+。所以 43.633 的 99.1% 是模型在该段持续饱和的读数，不是闭眼让它升到 99%。")
    L.append("")
    L.append("### 7.2 同一帧 1309：眼/嘴区域模糊（重算旧结果）")
    L.append(md_table(["测试", "协议", "基线%", "y29（眉/额）%", "y52（眼周）%", "y72（鼻/上唇）%", "y92（嘴/下巴）%"], [
        ["局部复测", "56×16, x28–83; mask blur 13 σ3; 图像 blur 23×23 σ5", f"{local_map[1309]['reproduced_pct'][0]:.4f}", f"{local_map[1309]['reproduced_pct'][1]:.4f}", f"{local_map[1309]['reproduced_pct'][2]:.4f}", f"{local_map[1309]['reproduced_pct'][3]:.4f}", f"{local_map[1309]['reproduced_pct'][4]:.4f}"],
        ["区域复测", "80×24, x16–95; mask blur 13 σ3; 图像 blur 43×43 σ10", f"{wide_map[1309]['reproduced_pct'][0]:.4f}", f"{wide_map[1309]['reproduced_pct'][1]:.4f}", f"{wide_map[1309]['reproduced_pct'][2]:.4f}", f"{wide_map[1309]['reproduced_pct'][3]:.4f}", f"{wide_map[1309]['reproduced_pct'][4]:.4f}"],
    ]))
    L.append("")
    L.append(f"- 旧 CSV 12 行复现：局部最大差 {local['max_abs_diff_pp']:.4f} pp，区域最大差 {wide['max_abs_diff_pp']:.4f} pp（都 ≪0.1 pp；差异来自旧脚本随机 seek vs 本次顺序解码的微小数值差）。1309 旧值 98.17/0.24（局部）、99.77/0.04（区域）均可复现。**y52 是眼周、y92 是嘴/下巴**；旧说明与 ask.py 的标注一致。")
    L.append(f"- 同协议下另外几帧（局部，基线 / 眼周 / 嘴部）：1226 {local_map[1226]['reproduced_pct'][0]:.2f}/{local_map[1226]['reproduced_pct'][2]:.2f}/{local_map[1226]['reproduced_pct'][4]:.2f}%；1270 {local_map[1270]['reproduced_pct'][0]:.2f}/{local_map[1270]['reproduced_pct'][2]:.2f}/{local_map[1270]['reproduced_pct'][4]:.2f}%；2368 {local_map[2368]['reproduced_pct'][0]:.2f}/{local_map[2368]['reproduced_pct'][2]:.2f}/{local_map[2368]['reproduced_pct'][4]:.2f}%；2412 {local_map[2412]['reproduced_pct'][0]:.2f}/{local_map[2412]['reproduced_pct'][2]:.2f}/{local_map[2412]['reproduced_pct'][4]:.2f}%。")
    L.append("- **读法**：1309 上破坏嘴/下巴区域会把 happy 从 99.4% 打到 0.24%（局部）/0.04%（宽区域）；眼周模糊只降到 98.17%/99.77%；眉额/鼻唇带对照几乎不降。**这证明该帧高分对下半脸外观高度敏感**（且 1270/1226 类似——它们在 smile≈0.02 时同样被嘴部模糊摧毁），不是“眼闭所以喜悦”。但这只是输入敏感性：模糊也会制造不自然图像，区域跨嘴唇/下巴，不能换算成“嘴贡献 X%”、不能证明肌肉或情绪；2368 的嘴部模糊只降到 97.2% 也说明不同帧的证据分布不同。")
    L.append("")
    L.append("### 7.3 1309 vs 2368：都近 100%，动作结构不同")
    L.append(f"- **1309**：长闭眼末（EAR {tf[1309]['ear']:.4f}，eyeBlink 均值 {tf[1309]['blink']:.3f}），嘴角刚抬（smile {tf[1309]['smile']:.4f}），下颌几乎不动（jaw {tf[1309]['jaw']:.4f}），唇缝 {tf[1309]['lipGap']:.4f}，脸大而正（facePx {tf[1309]['facePx']:.1f}，yaw {tf[1309]['yaw_deg']:.2f}°）；模型 raw {tf[1309]['raw_happy_pct_csv']:.3f}%。")
    L.append(f"- **2368**：睁眼/眯眼（EAR {tf[2368]['ear']:.4f}，eyeBlink 均值 {tf[2368]['blink']:.3f}），露齿开口笑（smile {tf[2368]['smile']:.4f}，jaw {tf[2368]['jaw']:.3f}，lipGap {tf[2368]['lipGap']:.4f}），小脸+侧转（facePx {tf[2368]['facePx']:.1f}，yaw {tf[2368]['yaw_deg']:.2f}°）；模型 raw {tf[2368]['raw_happy_pct_csv']:.4f}%。")
    L.append("- 78–81 s 的时序：2356（78.533 s）smile=0、raw happy 1.28%；2359 smile 0.031→raw 82.71%；2360 smile 0.429→raw 99.73%（display 81.49%，因含前几帧低值）；2362 起 display 98.1%；2368 峰 smile 0.847→raw 99.996%；2364–2402 的 smile 大多 ≥0.5；到 2412（80.4 s）smile 已 0.045，但 lipGap 仍 0.225、jaw 0.066，raw happy 99.995%；2420 smile 0.002，raw 仍 99.97%。**模型对“大笑开始”有响应，但饱和后不随笑容回落而下降**；它输出的是“happy 外观”倾向，不是微笑强度计。")
    L.append("- 所以“两帧模型都说近 100% happy”不能推出“两种状态情绪一样/一样开心”；也不能用 0.20 去反推 99.1% 是假。二者是不同模型、不同量纲、不同分辨力：一个饱和的分类分 vs 一个局部 blendshape 系数。")
    L.append("")
    L.append("### 7.4 A / B / C 三类判断")
    L.append("")
    L.append("**A 类：代码实现错误？——评分链没有发现能解释 99.1% 的 bug；但存在质控/命名问题。**")
    L.append(f"- 模型哈希、官方对齐等价、RGB/归一化、5 点顺序、模板、warp 方向、类别映射、单次 softmax、镜像平均、同镜头平滑、缓存一致性全部通过（checks {sum(1 for c in checks if c['pass'])}/{len(checks)}）。1309 单帧独立重算 {tf[1309]['avg_happy_pct']:.5f}%、display 复算 {manual_1309:.5f}%，与旧缓存/说明一致。")
    L.append(f"- **A 类真实问题**：① `measure_li.py` 无 facePx/yaw 门控，低质量帧仍给数（1108 44.6 px→99.84%；全片 lowq {lowq.sum()/valid.sum()*100:.1f}%），虽 plus.py 标了“慎读”但数字不隐藏；② `fer.onnx` 截断损坏却留在模型目录（未被使用，但易误用）；③ 命名：画面“闭眼”用 eyeBlink 系数、近闭眼帧数用 EAR；CSV“raw”是 softmax 后单帧分；最大余数法舍入需说明；④ 旧说“1253–1316”边界不精确（有效 shot 11 为 1254–1315），续段 4294–4347 门控冗余。**这些都不改变 1309 的 99.1%**，但会影响可解释性/审计严谨性，V5 应修。")
    L.append("")
    L.append("**B 类：模型分类能力/域/校准局限？——是主因。**")
    L.append(f"- 99.1% 是 7 类闭集 softmax 的**未校准**类后验（原模型只用于 argmax）；在该片 7 类中 4 类从未成为 argmax，happiness 占 top {raw_counts['happiness']}/{int(valid.sum())}（{raw_counts['happiness']/valid.sum()*100:.1f}%）；raw happy≥90% 有 {int(happy90.sum())} 帧，其中 {quality['happy90_with_smile_lt0.05']} 帧 smile<0.05；与 smile 相关仅 {quality['corr_raw_happy_vs_smile']:.3f}。训练/评测域（RAF-DB 静态网络图）与本片（电视综艺、压缩、远景小脸+侧脸、多帧时序）差异；没有本人/本域校准集。")
    L.append("- 高分在该帧由下半脸外观驱动：嘴/下巴区域模糊→0.24%/0.04%，眼周模糊→98.2%/99.8%；1270 睁眼 smile 0.025 也 99.87%、嘴部模糊→4.37%。这更像模型把她的“闭唇轻微笑/唇角基线”外观稳定判成 happy 并高置信饱和，而非**测量**到 99.1% 的开心；不能据此断言模型“有 bug”或“瞎猜”，因为它在 2368 的大笑上确实正确响应（1.28%→99.7%）。")
    L.append("- **结论**：B 类是“分类器输出的分数被过度解读 + 未校准/域偏置/饱和 + 仅外观”的综合；无证据表明是权重损坏或对齐错位。")
    L.append("")
    L.append("**C 类：把分类当心理？——必须明确拒绝。**")
    L.append("- “喜悦 99.1%”不是“她 99.1% 开心”“她真正开心”或“心理占比”；它只是模型在 7 个外观类上对这张 112×112 对齐人脸的 softmax 输出。没有声音、问话、停顿、语境、肢体、自述；也无本人基线/校准。闭眼+轻微微笑可以是局促、无奈、尴尬、克制或真的开心——单帧外观分类无法区分，也不能用来判关系/恋爱经历。")
    L.append("- 与“嘴角上提 0.20”不是同一量纲：0.20 是 mouthSmile L/R 的未校准 blendshape 均值（1309 实际 0.2046），不是 20% 笑容；99.1% 也不是 0.20 的函数。正确写法：**“七类外观分类：happy 99.4%（单帧，未校准）；同镜头 9 帧平滑 99.1%；同帧 mouthSmile 0.20、EAR 0.047；语境观感：局促/为难（人工）”**。既不要用 99.1% 证明开心，也不要用 0.20 证明不开心。")
    L.append("- 画面语境（追问“你谈过恋爱吗”、闭眼 1.03 s、切近景、字幕/后续）支持的是“为难/局促”的观感；模型分类与这种观感不互斥，因为它不是情绪裁判。")
    L.append("")
    L.append("## 8. 小样本敏感性（稳定性观察，不是准确率）")
    L.append("")
    L.append(md_table(["帧", "base%", "orig%", "flip%", "微扰 min–max%", "全变体 top 类", "全变体 happy 范围 pp"], [[r["frame"], f"{r['base_happy_pct']:.2f}", f"{r['variants'][0]['happy_pct']:.2f}", f"{r['variants'][1]['happy_pct']:.2f}", f"{r['min_happy_pct']:.2f}–{r['max_happy_pct']:.2f}", ", ".join(r["top_classes"]), f"{r['range_pp']:.2f}"] for r in sens_rows]))
    L.append("")
    L.append(f"- 扰动：shift ±1 px、rot ±2°、scale ×0.98/×1.02、jitter σ=1 px（seed 20261217）；均重新对齐、重新推理并取 orig/flip 平均。6 帧中全部变体仍以 happiness 为最高类；最大变化出现在 1316（rot +2°：95.96% vs base 97.85%）。1309 最低 98.46%（rot +2°）、最高 99.54%（flip），仍 98%+。2368/2412 几乎不动（99.99%+）。")
    L.append("- **解释**：1309 的高分对小的对齐/镜像扰动稳定，不是某一次偶然错位；但小样本、7 种扰动不能当误差界或准确率；也不能用“稳”证明分类正确/情绪真实。")
    L.append("")
    L.append("## 9. 新模型选择评估：为什么本次不引入 OpenFace / Py-Feat / LibreFace / HSEmotion")
    L.append("")
    L.append("**环境事实（实际检查）**：当前 `.venv` 只有 30 个包；`torch`/`torchvision`/`tensorflow`/`onnxruntime`/`onnx`/`feat`/`libreface`/`hsemotion`/`emotiefflib`/`dlib` 全部 **未安装**；`models/` 只有 3 个文件（fer_v3、fer.onnx、face_landmarker）；磁盘空闲约 110 GB，`cmake`/`g++` 存在。**所以“磁盘/编译器不够”不是理由**；真正的理由是任务约束（不安装新依赖）、无权重/无标注验证、许可与时间成本、以及“换模型也不能把外观分类变成情绪测量”。")
    L.append("")
    L.append(md_table(["候选", "用途", "安装/运行成本（实际核对）", "许可（官方页，审计日）", "本次结论"], [
        ["OpenFace 2.x", "AU/landmark/pose/gaze", "C++/CMake+dlib+OpenCV+权重；本机有 cmake/g++，但 dlib/权重全无，需构建与验证", "CMU OpenFace license：仅学术/非营利非商业研究（`OpenFace-license.txt`）", "不引入；许可+构建+无标注验证"],
        ["Py-Feat (Detectorv2)", "AU/emotion/VA/gaze", "PyTorch 生态+权重；当前无 torch/feat/权重", "源码 MIT；v2 多任务权重限非商业研究，backbone CC BY-NC 4.0，Aff-Wild2 等额外条款", "不引入；权重/数据授权需逐项审查"],
        ["LibreFace", "AU/表情", "PyTorch/timm+dlib；requirements 固定 numpy 1.21.6、mediapipe 0.9、opencv 4.6、timm 0.6.12；与现有环境冲突，需独立 venv", "官方 README：USC research license（非商业研究）", "不引入；旧依赖栈+独立环境+授权"],
        ["HSEmotion / EmotiEffLib", "7/8 类 AffectNet 表情", "PyTorch/timm 或 ONNX 后端+权重；当前无 torch/onnxruntime/权重", "代码 Apache-2.0（README）；权重仍需单独核对", "许可较宽松但无权重/无验证，不引入"],
    ]))
    L.append("")
    L.append("- **MEDIAPIPE 现有可用/不可用**：478/52 已核实；可用：mouthSmile L/R、jawOpen、eyeBlink、eyeSquint、browInnerUp/OuterUp/Down、mouthPress/Stretch/Pucker 等（数值范围大、非零；仍是模型系数不是 FACS 强度/情绪概率）；不可用：`cheekSquintL/R`、`noseSneerL/R`、`_neutral`（地板）、`cheekPuff`（近地板）→ **`cheek` 全程≈0**。旧 Li90Plus/LiAsk 未用 cheek，V5 也不要新增该证据。")
    L.append("- **V5 定位**：以 **MediaPipe 动作指标 + 时序 + 证据（原声/字幕/语境/人工观感/剪辑）** 为主；FER 降为 **辅助外观分类**：只在高质量帧展示，明确 `raw 单帧` 与 `display 同镜头平滑`，标注“七类外观分类、未校准、非情绪概率”；不进入标题/结论；“喜悦”只在转述模型类别时使用并加引号/限定。")
    L.append("- **不声称更准**：本次没有任何候选模型在本片/本人上运行或与人评比较；不同论文的 RAF-DB 88.27% 与 AffectNet 64.7–66.5% 是不同数据集/任务/评测口径，不能直接比较，更不能推出“换 HSEmotion 就准”。没有本片 ground truth（连“外观类别”人工标注都没有）时，无法证明换模型会更准；换模型只改变外观拟合，不解决 C 类的“把分类当情绪”问题。")
    L.append("- **未来若要换/加**：先做许可和法律审查、独立环境（或 ONNX 运行时）与权重固定；在本片抽样上由多人按预先定义的面部外观/动作标签（不是“真实情绪”）做标注并算一致性与校准；先预注册指标（AU 相关性、拒识率、跨质量分层的表现），再决定；仍不能声称测心。")
    L.append("")
    L.append("## 10. 限制与未解决")
    L.append("")
    for x in J["limits"]:
        L.append(f"- {x}")
    L.append("")
    L.append("**未解决（需要标注/更多实验才能回答）**")
    for x in J["unresolved"]:
        L.append(f"- {x}")
    L.append("")
    L.append("## 11. 复现、产物与核对")
    L.append("")
    L.append("- 复现：在项目根目录运行 `.venv/Scripts/python scripts/v5/model_audit.py`（不联网、不安装）。输出：`output/V5/20261217_0450_li_core/model_audit.md`、`output/V5/20261217_0450_li_core/model_audit.json`；可选裁片 `tmp/v5/model_audit/`（`tile_*.png`、`aligned_contact_sheet.jpg`、`frame_*.jpg`）。")
    L.append(f"- 自动核对：{sum(1 for c in checks if c['pass'])}/{len(checks)} 通过" + (f"；失败项：{', '.join(failed)}" if failed else "；无失败项") + "。逐项见 JSON `checks`。")
    L.append(f"- 本次运行总耗时约 {time.time()-t0:.1f} s。")
    L.append("- 外部参考（审计日 " + AUDIT_DATE + "）：")
    for key, url in J["references"].items():
        if key == "accessed":
            continue
        L.append(f"  - {key}: <{url}>")
    L.append("")
    L.append("---")
    L.append("")
    L.append("**一句话给 V5 的落地建议**：保留 FER 作为“七类外观分类”的辅助读数（分高质量/低质量、分单帧/平滑、注明未校准）；把 headline 从“喜悦 99.1%”改成动作+语境+证据的表述；不要用 FER 证明或反驳真实情绪，不要用 cheek/noseSneer 等零通道造证据；不要把 `fer.onnx` 当作模型；低质量帧（含 1108）不出数或明确降权。")
    L.append("")
    (OUT / "model_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("=" * 70)
    print("wrote", OUT / "model_audit.md")
    print("wrote", OUT / "model_audit.json")
    print("checks", sum(1 for c in checks if c["pass"]), "/", len(checks), "failed:", failed)
    print("key 1309: raw", tf[1309]["raw_happy_pct_csv"], "display", tf[1309]["display_happy_pct_csv"], "smile", tf[1309]["smile"], "ear", tf[1309]["ear"])
    print("recompute max delta pp", rnd(max_raw_delta_pp, 6), "| blur local mouth", local_map[1309]["reproduced_pct"][4], "eye", local_map[1309]["reproduced_pct"][2])
    print("elapsed", round(time.time() - t0, 1), "s")
    print("=" * 70)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
