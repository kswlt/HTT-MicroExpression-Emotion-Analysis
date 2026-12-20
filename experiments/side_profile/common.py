"""Shared geometry, partial alignment and per-AU visibility/quality helpers.

Experimental side-face profile improvement module. Does not modify the main V3
pipeline or UI. All thresholds are explicit and reported; no values are
interpolated or fabricated for missing detections.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AU_INTENSITY = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
AU_NAMES = tuple(f"AU{k:02d}" for k in AU_INTENSITY)
UPPER_AUS = {"AU01", "AU02", "AU04", "AU05", "AU06"}
MOUTH_AUS = {"AU12", "AU15", "AU17", "AU20", "AU25", "AU26"}
NOSE_AUS = {"AU09"}
TARGET_TEMPLATE = np.array([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7],
                            [41.5, 92.4], [70.7, 92.2]], dtype=np.float64) * (256.0 / 112.0)

SEATS: dict[str, dict[str, Any]] = {
    "huang": {"roi": [0.08, 0.10, 0.44, 0.85], "seat": [0.13, 0.394]},
    "li": {"roi": [0.375, 0.075, 0.695, 0.69], "seat": [0.414, 0.618]},
}
WINDOWS = [[18250, 18750], [19250, 21967]]


def landmark_box(lm: np.ndarray) -> tuple[float, float, float, float]:
    xy = lm[:, :2]
    return (float(xy[:, 0].min()), float(xy[:, 1].min()),
            float(xy[:, 0].max()), float(xy[:, 1].max()))


def geometry(lm: np.ndarray) -> dict[str, Any]:
    xy = lm[:, :2].astype(np.float64)
    x0, y0, x1, y1 = landmark_box(lm)
    fw, fh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    eye_l = float(np.linalg.norm(xy[33] - xy[133]))
    eye_r = float(np.linalg.norm(xy[362] - xy[263]))
    mouth_w = float(np.linalg.norm(xy[61] - xy[291]))
    return {
        "face_w": fw, "face_h": fh, "face_px": max(fw, fh),
        "eye_l_ratio": eye_l / fh, "eye_r_ratio": eye_r / fh,
        "mouth_ratio": mouth_w / fh,
        "aspect": fw / fh,
        "eye_l_visible": eye_l / fh >= 0.06,
        "eye_r_visible": eye_r / fh >= 0.06,
        "mouth_visible": mouth_w / fh >= 0.10,
    }


def visibility_weights(lm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Five-point alignment weights from local geometric visibility (no yaw cutoff)."""
    g = geometry(lm)
    def w_eye(ratio: float) -> float:
        return float(np.clip((ratio - 0.04) / 0.10, 0.05, 1.0))
    wl = w_eye(g["eye_l_ratio"])
    wr = w_eye(g["eye_r_ratio"])
    # Mouth corners are somewhat more visible than the far eye, but still downweighted.
    wml = 0.35 + 0.65 * wl
    wmr = 0.35 + 0.65 * wr
    weights = np.array([wl, wr, 1.0, wml, wmr], dtype=np.float64)
    return weights, g


def five_points(lm: np.ndarray) -> np.ndarray | None:
    xy = lm[:, :2].astype(np.float64)
    if not np.isfinite(xy).all():
        return None
    p = np.array([xy[[33, 133]].mean(0), xy[[362, 263]].mean(0), xy[1], xy[61], xy[291]],
                 dtype=np.float64)
    if not np.isfinite(p).all():
        return None
    if np.linalg.norm(p[0] - p[1]) < 12:
        return None
    return p


def weighted_align(img: np.ndarray, lm: np.ndarray, weights: np.ndarray | None = None):
    """Weighted similarity alignment to LibreFace's 256px template, cropped to 224 RGB.

    Far-side eye/mouth corner receive lower weights when geometry shows one hemiface
    is foreshortened. Returns (rgb_224, matrix, residual, weights, geometry) or None.
    """
    p = five_points(lm)
    if p is None:
        return None
    h, w = img.shape[:2]
    if ((p[:, 0] < 0) | (p[:, 0] >= w) | (p[:, 1] < 0) | (p[:, 1] >= h)).any():
        return None
    if weights is None:
        weights, _ = visibility_weights(lm)
    weights = np.asarray(weights, dtype=np.float64)
    wsum = float(weights.sum())
    if wsum <= 0:
        return None
    wn = weights / wsum
    mp = (wn[:, None] * p).sum(0)
    mq = (wn[:, None] * TARGET_TEMPLATE).sum(0)
    x = (p - mp)[:, 0] + 1j * (p - mp)[:, 1]
    y = (TARGET_TEMPLATE - mq)[:, 0] + 1j * (TARGET_TEMPLATE - mq)[:, 1]
    denom = float(np.sum(wn * np.abs(x) ** 2))
    if denom < 1e-6:
        return None
    z = np.sum(wn * y * np.conj(x)) / denom
    scale = float(abs(z))
    if not (0.25 <= scale <= 12.0):
        return None
    m = np.array([[z.real, -z.imag, mq[0] - (z.real * mp[0] - z.imag * mp[1])],
                  [z.imag, z.real, mq[1] - (z.imag * mp[0] + z.real * mp[1])]], dtype=np.float64)
    proj = p @ m[:, :2].T + m[:, 2]
    err_all = np.linalg.norm(proj - TARGET_TEMPLATE, axis=1)
    visible = weights >= 0.30
    if not visible.any():
        visible = np.ones(len(p), dtype=bool)
    residual = float(err_all[visible].max())
    if residual > 42.0:  # partial-profile alignment rescales more than frontal (old gate 27)
        return None
    aligned = cv.warpAffine(img, m, (256, 256), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    crop = cv.cvtColor(aligned[16:240, 16:240], cv.COLOR_BGR2RGB)
    return crop, m, residual, weights, geometry(lm)


def per_au_regions(g: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Independent AU visibility map. Bilateral AUs are marked unilateral when one side is hidden."""
    upper_full = bool(g["eye_l_visible"] and g["eye_r_visible"])
    upper_any = bool(g["eye_l_visible"] or g["eye_r_visible"])
    mouth_ok = bool(g["mouth_visible"])
    mouth_full = bool(mouth_ok and g["mouth_ratio"] >= 0.16)
    nose_ok = bool(g["aspect"] >= 0.45 and upper_any)
    out: dict[str, dict[str, Any]] = {}
    for name in AU_NAMES:
        if name in UPPER_AUS:
            out[name] = {"visible": upper_any, "scope": "full" if upper_full else ("unilateral_visible" if upper_any else "none"),
                         "region": "upper_face"}
        elif name in MOUTH_AUS:
            out[name] = {"visible": mouth_ok, "scope": "full" if mouth_full else ("partial_mouth" if mouth_ok else "none"),
                         "region": "mouth"}
        elif name in NOSE_AUS:
            out[name] = {"visible": nose_ok, "scope": "full" if nose_ok else "none", "region": "nose"}
        else:
            out[name] = {"visible": False, "scope": "none", "region": "unknown"}
    return out


def gaps_from_flags(flags: list[bool] | np.ndarray) -> dict[str, Any]:
    flags = list(bool(x) for x in flags)
    gaps = []
    start = None
    for i, ok in enumerate(flags):
        if not ok and start is None:
            start = i
        if ok and start is not None:
            gaps.append((start, i - 1, i - start))
            start = None
    if start is not None:
        gaps.append((start, len(flags) - 1, len(flags) - start))
    gaps.sort(key=lambda x: -x[2])
    return {
        "valid": int(sum(flags)), "total": len(flags),
        "coverage": round(sum(flags) / max(len(flags), 1), 5),
        "gap_count": len(gaps),
        "longest_gap_frames": int(gaps[0][2]) if gaps else 0,
        "gaps_ge_5": int(sum(1 for x in gaps if x[2] >= 5)),
        "gaps_ge_15": int(sum(1 for x in gaps if x[2] >= 15)),
        "top_gaps": [{"start": a, "end": b, "length": c} for a, b, c in gaps[:8]],
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]
