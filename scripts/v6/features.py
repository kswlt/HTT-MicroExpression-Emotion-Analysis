"""Quality gating, per-shot baselines, dual-track unsmoothed deltas/velocities and light smoothing."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.signal import savgol_filter

TRACKED_METRICS = [
    "ear", "blink", "squint", "cheek", "wide", "browUp", "browDown", "browGap",
    "smile", "asym", "frown", "press", "stretch", "jaw", "lipGap", "width",
    "yaw", "pitch", "roll", "facePx", "flow", "flowBrow", "flowEye", "flowMouth",
    "speed", "angular",
]

DEFAULT_DECIMALS = 6


def quality_gate(yaw: np.ndarray, face_px: np.ndarray, blur: np.ndarray,
                 detected: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    q = cfg.get("quality", {})
    min_px = float(q.get("min_face_px", 60.0))
    max_yaw = float(q.get("max_abs_yaw", 35.0))
    min_blur = float(q.get("min_laplacian_var", 35.0))
    n = len(detected)
    valid = np.asarray(detected, dtype=bool).copy()
    reasons = ["ok"] * n
    for i in range(n):
        if not valid[i]:
            reasons[i] = "no_face"
            continue
        if not np.isfinite(face_px[i]) or face_px[i] < min_px:
            valid[i] = False
            reasons[i] = "small_face"
        elif not np.isfinite(yaw[i]) or abs(yaw[i]) > max_yaw:
            valid[i] = False
            reasons[i] = "large_profile"
        elif not np.isfinite(blur[i]) or blur[i] < min_blur:
            valid[i] = False
            reasons[i] = "blur"
    # Continuous quality score in [0,1]; 0 for invalid frames.
    w = q.get("score_weights", {})
    w_px = float(w.get("face_px", 0.35))
    w_yaw = float(w.get("yaw", 0.35))
    w_blur = float(w.get("blur", 0.30))
    score = np.zeros(n, dtype=float)
    for i in range(n):
        if not valid[i]:
            continue
        s_px = float(np.clip((face_px[i] - min_px) / max(min_px * 1.5, 1e-6), 0.0, 1.0))
        s_yaw = float(np.clip(1.0 - abs(yaw[i]) / max(max_yaw, 1e-6), 0.0, 1.0))
        s_blur = float(np.clip((blur[i] - min_blur) / max(min_blur * 2.0, 1e-6), 0.0, 1.0))
        # Base 0.35 so valid-but-borderline frames still have meaningful score.
        score[i] = float(np.clip(0.35 + 0.65 * (w_px * s_px + w_yaw * s_yaw + w_blur * s_blur), 0.0, 1.0))
    return valid, score, reasons


def _calm_mask(raw: dict[str, np.ndarray], valid: np.ndarray, speech_mask: np.ndarray | None,
               cfg: dict[str, Any]) -> np.ndarray:
    b = cfg.get("baseline", {}).get("calm", {})
    m = valid.copy()
    if b.get("require_not_speaking", True) and speech_mask is not None:
        m &= ~np.asarray(speech_mask, dtype=bool)
    checks = [
        ("smile", b.get("max_smile", 0.18)),
        ("press", b.get("max_press", 0.18)),
        ("jaw", b.get("max_jaw", 0.10)),
        ("blink", b.get("max_blink", 0.28)),
        ("browDown", b.get("max_brow_down", 0.06)),
        ("browUp", b.get("max_brow_up", 0.50)),
    ]
    for key, limit in checks:
        arr = raw.get(key)
        if arr is not None and limit is not None:
            m &= np.nan_to_num(arr, nan=0.0) <= float(limit)
    return m


def compute_baselines(raw: dict[str, np.ndarray], shot_ids: np.ndarray, valid: np.ndarray,
                      speech_mask: np.ndarray | None, metrics: Iterable[str],
                      cfg: dict[str, Any]) -> dict[str, Any]:
    metrics = list(metrics)
    n = len(shot_ids)
    calm = _calm_mask(raw, valid, speech_mask, cfg)
    min_n = int(cfg.get("baseline", {}).get("min_frames_per_shot", 8))

    def med(keys: Iterable[str], mask: np.ndarray) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for k in keys:
            arr = raw.get(k)
            if arr is None:
                out[k] = None
                continue
            vals = np.asarray(arr, dtype=float)[mask]
            vals = vals[np.isfinite(vals)]
            out[k] = float(np.median(vals)) if vals.size else None
        return out

    global_calm = med(metrics, calm)
    global_valid = med(metrics, valid)
    global_base = {k: (global_calm[k] if global_calm.get(k) is not None else global_valid.get(k))
                   for k in metrics}

    shots: dict[str, Any] = {}
    for sid in sorted(set(int(x) for x in shot_ids if x >= 0)):
        sm = shot_ids == sid
        shot_calm = sm & calm
        shot_valid = sm & valid
        n_calm = int(shot_calm.sum())
        n_valid = int(shot_valid.sum())
        fallback = False
        if n_calm >= min_n:
            base = med(metrics, shot_calm)
            used = "calm_median"
        elif n_valid > 0 and cfg.get("baseline", {}).get("fallback_to_global", True):
            # Use the same shot's valid frames first; only fall back globally if none exist.
            base = med(metrics, shot_valid)
            used = "shot_valid_median_fallback"
            fallback = True
        else:
            base = dict(global_base)
            used = "global_fallback"
            fallback = True
        # Fill missing metrics with global baseline.
        for k in metrics:
            if base.get(k) is None:
                base[k] = global_base.get(k)
                if base[k] is not None:
                    fallback = True
        shots[str(sid)] = {
            "baseline": base,
            "n_frames": int(sm.sum()),
            "n_valid": n_valid,
            "n_calm": n_calm,
            "method": used,
            "fallback": bool(fallback),
        }
    return {
        "method": "per-shot median of valid calm frames; no interpolation; invalid frames excluded",
        "calm_definition": cfg.get("baseline", {}).get("calm", {}),
        "global_baseline": global_base,
        "global_counts": {"n_valid": int(valid.sum()), "n_calm": int(calm.sum())},
        "shots": shots,
        "smoothing": cfg.get("smoothing", {}),
    }


def _smooth_runs(values: np.ndarray, shot_ids: np.ndarray, valid: np.ndarray,
                 window: int, polyorder: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    n = len(values)
    if n == 0:
        return out
    # Split by shot and validity so smoothing never crosses a cut or an invalid/missing run.
    key = np.where(valid, shot_ids.astype(float), -9999.0)
    starts = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        if not valid[a] or not np.isfinite(key[a]) or key[a] < 0:
            continue
        seg = np.asarray(values[a:b], dtype=float)
        if len(seg) >= window and window % 2 == 1 and window > polyorder:
            out[a:b] = savgol_filter(seg, window, polyorder, mode="interp")
        else:
            out[a:b] = seg
    return out


def compute_dual_track(raw: dict[str, np.ndarray], shot_ids: np.ndarray, valid: np.ndarray,
                       baselines: dict[str, Any], metrics: Iterable[str],
                       cfg: dict[str, Any], fps: float) -> dict[str, dict[str, np.ndarray]]:
    """Return raw/delta/vel/smooth arrays.

    raw_*   : untouched values from MediaPipe/geometry.
    delta_* : raw_* - per-shot calm median baseline (invalid frames -> NaN).
    vel_*   : first difference of delta per frame * fps; never crosses shot or invalid frame.
    smooth_*: light Savitzky-Golay inside shot x valid runs, for visualization only.
    """
    metrics = list(metrics)
    n = len(shot_ids)
    sm = cfg.get("smoothing", {})
    window = int(sm.get("window", 9))
    poly = int(sm.get("polyorder", 2))
    if window % 2 == 0:
        window += 1
    result: dict[str, dict[str, np.ndarray]] = {"raw": {}, "delta": {}, "vel": {}, "smooth": {}}
    shots = baselines.get("shots", {})
    global_base = baselines.get("global_baseline", {})
    for k in metrics:
        arr = raw.get(k)
        if arr is None:
            r = np.full(n, np.nan)
        else:
            r = np.asarray(arr, dtype=float).copy()
        r_clean = np.where(valid, r, np.nan)

        base_arr = np.full(n, np.nan, dtype=float)
        for i in range(n):
            sid = int(shot_ids[i])
            base = shots.get(str(sid), {}).get("baseline", {}).get(k, global_base.get(k))
            if base is not None and np.isfinite(base):
                base_arr[i] = float(base)
        delta = np.where(valid & np.isfinite(r_clean) & np.isfinite(base_arr), r_clean - base_arr, np.nan)

        vel = np.full(n, np.nan, dtype=float)
        for i in range(1, n):
            if (valid[i] and valid[i - 1] and shot_ids[i] == shot_ids[i - 1] and shot_ids[i] >= 0
                    and np.isfinite(delta[i]) and np.isfinite(delta[i - 1])):
                vel[i] = (delta[i] - delta[i - 1]) * float(fps)
        smooth = _smooth_runs(r, shot_ids, valid, window, poly) if np.isfinite(r_clean).any() else np.full(n, np.nan)
        result["raw"][k] = r
        result["delta"][k] = delta
        result["vel"][k] = vel
        result["smooth"][k] = smooth
    return result


def fmt_float(v: Any, decimals: int = DEFAULT_DECIMALS) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(f):
        return ""
    return f"{f:.{decimals}f}".rstrip("0").rstrip(".") if "." in f"{f:.{decimals}f}" else f"{f:.{decimals}f}"


def read_frame_metrics_csv(path: str | Path) -> dict[str, Any]:
    """Read stage1 frame_metrics.csv into arrays; blank numeric fields become NaN."""
    p = Path(path)
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    n = len(rows)
    int_cols = {"frame", "shot_id", "valid", "speech_mask"}
    str_cols = {"invalid_reason", "macro_top1", "speech_source", "macro_context_top1"}
    data: dict[str, Any] = {"n": n, "columns": cols}
    for c in cols:
        vals = [r.get(c, "") for r in rows]
        if c in str_cols:
            data[c] = vals
        elif c in int_cols:
            arr = np.full(n, -1, dtype=int)
            for i, v in enumerate(vals):
                try:
                    arr[i] = int(float(v))
                except (TypeError, ValueError):
                    arr[i] = -1
            data[c] = arr
        else:
            arr = np.full(n, np.nan, dtype=float)
            for i, v in enumerate(vals):
                if v not in ("", None):
                    try:
                        arr[i] = float(v)
                    except ValueError:
                        arr[i] = np.nan
            data[c] = arr
    return data
