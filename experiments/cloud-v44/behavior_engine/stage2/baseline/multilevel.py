"""Five-level robust baselines: Person, Shot, Rolling, Speech, Non-speech."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import median_filter


def _finite(vals: list[Any]) -> list[float]:
    out = []
    for v in vals:
        if v is None or isinstance(v, bool):
            if isinstance(v, bool):
                out.append(float(v))
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def robust_stats(vals: list[Any], min_samples: int = 8) -> dict[str, Any]:
    a = np.asarray(_finite(vals), dtype=float)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "median": None, "mad": None, "scale": None, "p10": None, "p90": None,
                "reliability": 0.0, "sufficient": False}
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    p10, p90 = [float(x) for x in np.percentile(a, [10, 90])]
    scale = max(1.4826 * mad, 1e-6)
    reliability = float(min(1.0, n / max(min_samples, 1)))
    return {"n": n, "median": med, "mad": mad, "scale": scale, "p10": p10, "p90": p90,
            "min": float(a.min()), "max": float(a.max()),
            "reliability": round(reliability, 4), "sufficient": bool(n >= min_samples)}


def rolling_median(values: list[float | None], pts: list[float], window_sec: float = 30.0,
                   min_samples: int = 3) -> np.ndarray:
    """Per-row trailing/centered rolling median baseline on the real PTS axis."""
    arr = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
    t = np.asarray(pts, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    left = 0
    right = 0
    for i in range(n):
        lo_t, hi_t = t[i] - window_sec / 2.0, t[i] + window_sec / 2.0
        while left < n and t[left] < lo_t:
            left += 1
        while right < n and t[right] <= hi_t:
            right += 1
        seg = arr[left:right]
        seg = seg[np.isfinite(seg)]
        if seg.size >= min_samples:
            out[i] = float(np.median(seg))
        elif seg.size:
            out[i] = float(np.median(seg))
    return out


def _key_quality_ok(r: dict[str, Any], key: str, quality_min: float) -> bool:
    """Family-aware observation quality filter for baseline samples."""
    fv = r.get("raw_face_valid")
    fq = r.get("raw_face_quality_score")
    face_ok = True if fv is None else (bool(fv) and (fq is None or float(fq) >= quality_min))
    if key.startswith(("raw_bs_", "raw_face_", "raw_macro_", "raw_au_")):
        return face_ok
    if key.startswith("raw_flow_"):
        val = r.get("raw_flow_validity")
        if val is not None and float(val) <= 0:
            return False
        return face_ok if fv is not None else True
    if key.startswith("raw_pose_"):
        pq = r.get("raw_pose_quality")
        return True if pq is None else float(pq) >= quality_min
    if key.startswith("raw_hand_"):
        return True
    if key.startswith(("raw_rms_", "raw_f0_", "raw_speech_", "raw_person_speech_")):
        return r.get(key) is not None
    return face_ok if fv is not None else True


def _group_stats(rows: list[dict[str, Any]], keys: list[str], min_samples: int,
                 quality_min: float = 0.0) -> dict[str, Any]:
    out = {}
    for k in keys:
        filtered = [r.get(k) for r in rows if _key_quality_ok(r, k, quality_min)]
        out[k] = robust_stats(filtered, min_samples)
    return out


def rolling_baseline_summary(rows: list[dict[str, Any]], keys: list[str], window_sec: float = 30.0,
                             resolution_sec: float = 1.0) -> dict[str, Any]:
    """Efficient PTS-aware rolling baseline via 1s median bins + centered median filter.

    Stored as robust summary statistics; full per-frame rolling curves can be recomputed
    from frame_features using the same PTS window when a trigger needs them.
    """
    if not rows:
        return {}
    pts = np.array([float(r.get("pts_sec", 0.0)) for r in rows], dtype=float)
    t0 = float(pts.min())
    t1 = float(pts.max())
    n_bins = max(1, int(math.floor((t1 - t0) / resolution_sec)) + 1)
    bins = np.clip(((pts - t0) / resolution_sec).astype(int), 0, n_bins - 1)
    # Pre-group row indices by time bin once (O(n log n)) so all keys are O(n + bins).
    order = np.argsort(bins, kind="stable")
    sorted_bins = bins[order]
    starts = np.searchsorted(sorted_bins, np.arange(n_bins), side="left")
    ends = np.searchsorted(sorted_bins, np.arange(n_bins), side="right")
    bin_indices = [order[starts[b]:ends[b]] for b in range(n_bins)]
    size = max(1, int(round(window_sec / resolution_sec)))
    if size % 2 == 0:
        size += 1
    out: dict[str, Any] = {}
    for k in keys:
        vals = np.array([np.nan if r.get(k) is None else float(r.get(k)) for r in rows], dtype=float)
        if not np.isfinite(vals).any():
            continue
        bin_med = np.full(n_bins, np.nan)
        for b in range(n_bins):
            idxs = bin_indices[b]
            if idxs.size:
                seg = vals[idxs]
                seg = seg[np.isfinite(seg)]
                if seg.size:
                    bin_med[b] = float(np.median(seg))
        finite_bins = np.isfinite(bin_med)
        if not finite_bins.any():
            continue
        # Fill gaps only for filter execution using nearest finite bin; track original defined count.
        idx = np.arange(n_bins)
        filled = np.interp(idx, idx[finite_bins], bin_med[finite_bins])
        smooth = median_filter(filled, size=size, mode="nearest")
        defined = smooth[finite_bins]
        out[k] = {
            "window_sec": window_sec,
            "resolution_sec": resolution_sec,
            "n_bins": int(n_bins),
            "n_defined_bins": int(finite_bins.sum()),
            "defined_ratio": round(float(finite_bins.mean()), 4),
            "median": round(float(np.median(defined)), 6),
            "p10": round(float(np.percentile(defined, 10)), 6),
            "p90": round(float(np.percentile(defined, 90)), 6),
        }
    return out


def build_multilevel_baselines(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    s2 = cfg.get("stage2", {})
    min_samples = int(s2.get("baseline_min_samples", 8))
    quality_min = float(s2.get("baseline_min_face_quality", 0.25))
    rolling_sec = float(s2.get("rolling_window_sec", 30.0))
    raw_keys = sorted({k for r in rows for k in r.keys() if k.startswith("raw_")})

    persons = sorted({str(r.get("person_id")) for r in rows})
    shots = sorted({int(r.get("shot_id", 0)) for r in rows})
    out: dict[str, Any] = {
        "method": "robust median/MAD/p10/p90 with person/shot/speech/quality filters; reliability=min(1,n/min_samples); no zero fill",
        "min_samples": min_samples,
        "quality_min": quality_min,
        "quality_filtering": {"face": "raw_face_valid & raw_face_quality_score",
                              "flow": "raw_flow_validity>0 & face quality",
                              "pose": "raw_pose_quality", "audio": "raw key present"},
        "rolling": {"window_sec": rolling_sec, "method": "centered_median_pts_window",
                    "resolution_sec": 1.0,
                    "scope": "per person and feature; PTS-binned 1s median then centered median filter",
                    "summary_key": "rolling_baseline"},
        "features": raw_keys,
        "person_baseline": {},
        "shot_baseline": {},
        "speech_baseline": {},
        "non_speech_baseline": {},
        "rolling_baseline": {},
        "global_baseline": _group_stats(rows, raw_keys, min_samples, quality_min),
    }
    for pid in persons:
        pr = [r for r in rows if str(r.get("person_id")) == pid]
        out["person_baseline"][pid] = _group_stats(pr, raw_keys, min_samples, quality_min)
        out["rolling_baseline"][pid] = rolling_baseline_summary(pr, raw_keys, rolling_sec)
        def _ps(r: dict[str, Any]):
            v = r.get("raw_person_speech_mask")
            if v is None:
                return None
            if isinstance(v, str):
                lv = v.strip().lower()
                if lv in ("true", "1"):
                    return True
                if lv in ("false", "0"):
                    return False
                return None
            try:
                if not math.isfinite(float(v)):
                    return None
            except (TypeError, ValueError):
                return None
            return bool(v)

        speech_scope = "person" if any(_ps(r) is not None for r in pr) else "global_audio_proxy"
        speech_rows = [r for r in pr if _ps(r) is True or
                       (_ps(r) is None and r.get("raw_speech_mask_global") in (1, True))]
        nonspeech_rows = [r for r in pr if _ps(r) is False or
                          (_ps(r) is None and r.get("raw_speech_mask_global") in (0, False))]
        out["speech_baseline"][pid] = {
            "speech_scope": speech_scope,
            "stats": _group_stats(speech_rows, raw_keys, min_samples, quality_min),
        }
        out["non_speech_baseline"][pid] = {
            "speech_scope": speech_scope,
            "stats": _group_stats(nonspeech_rows, raw_keys, min_samples, quality_min),
        }
    for sid in shots:
        sr = [r for r in rows if int(r.get("shot_id", 0)) == sid]
        out["shot_baseline"][str(sid)] = _group_stats(sr, raw_keys, min_samples, quality_min)
    return out
