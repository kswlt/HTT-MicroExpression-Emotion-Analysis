"""Per-person, per-state robust baselines. Samples are real frames; low-quality frames are not hidden here."""
import json
import numpy as np

from .data import ALL_METRICS
from .config import ROOT


def _stats(values, metrics=ALL_METRICS):
    out = {}
    for k in metrics:
        v = np.asarray(values[k], dtype=float)
        z = v[np.isfinite(v)]
        if len(z) == 0:
            out[k] = None
            continue
        med = float(np.median(z))
        mad = float(np.median(np.abs(z - med)))
        scale = max(1.4826 * mad, 0.015 if k in ("smile", "press", "jaw", "browDown", "asym", "squint", "blink", "browUp", "ear", "stretch", "frown", "flow", "speed", "angular") else (2.0 if k in ("yaw", "pitch", "roll", "facePx") else 0.01))
        out[k] = {
            "median": med,
            "mad": mad,
            "scale": float(scale),
            "p10": float(np.percentile(z, 10)),
            "p90": float(np.percentile(z, 90)),
            "min": float(np.min(z)),
            "max": float(np.max(z)),
            "n": int(len(z)),
        }
    return out


def _excluded(i, windows):
    return any(a <= i < b for a, b in windows)


def _state_frames(data, spec, exclude):
    a = data.a
    valid = data.valid
    if spec["kind"] == "windows":
        idx = []
        for lo, hi in spec["windows"]:
            idx.extend(range(max(0, lo), min(data.n, hi)))
        idx = np.array([i for i in idx if valid[i]], dtype=int)
    else:
        m = valid.copy()
        if m.any():
            if "face_px_min" in spec:
                m &= np.nan_to_num(a["facePx"], nan=-1) >= spec["face_px_min"]
            if "abs_yaw_max" in spec:
                m &= np.abs(np.nan_to_num(a["yaw"], nan=999)) <= spec["abs_yaw_max"]
            if "abs_yaw_min" in spec:
                m &= np.abs(np.nan_to_num(a["yaw"], nan=0)) >= spec["abs_yaw_min"]
            if "smile_max" in spec:
                m &= np.nan_to_num(a["smile"], nan=9) <= spec["smile_max"]
            if "smile_min" in spec:
                m &= np.nan_to_num(a["smile"], nan=-1) >= spec["smile_min"]
            if "blink_max" in spec:
                m &= np.nan_to_num(a["blink"], nan=9) <= spec["blink_max"]
        if spec.get("exclude_event_windows", True):
            for lo, hi in exclude:
                m[lo:hi] = False
        idx = np.flatnonzero(m).astype(int)
    return idx


def build_baseline(data, cfg):
    a = data.a
    exclude = cfg["analysis"]["event_exclude"]
    states = {}
    for name, spec in cfg["analysis"]["baseline_states"].items():
        idx = _state_frames(data, spec, exclude)
        fallback = False
        if len(idx) < 20:
            # Record a real fallback instead of quietly pretending the state has enough samples.
            all_idx = np.flatnonzero(data.valid)
            idx = all_idx
            fallback = True
        stats = _stats({k: a[k][idx] for k in ALL_METRICS})
        for k in stats:
            if stats[k] is not None:
                stats[k]["n"] = int(np.isfinite(a[k][idx]).sum())
        states[name] = {
            "kind": spec["kind"],
            "windows": spec.get("windows"),
            "frames_n": int(len(idx)),
            "fallback": fallback,
            "note": spec.get("note", ""),
            "stats": stats,
        }
    global_idx = np.flatnonzero(data.valid)
    out = {
        "target": cfg["analysis"]["target"],
        "method": "median/MAD per state; scale=max(1.4826*MAD, metric floor); no interpolation",
        "global_valid_frames": int(len(global_idx)),
        "global_stats": _stats({k: a[k][global_idx] for k in ALL_METRICS}),
        "excluded_event_windows": exclude,
        "states": states,
        "quality": cfg["thresholds"]["quality"],
    }
    path = ROOT / cfg["analysis"]["output_dir"] / "baseline.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def robust_z(baseline, metric, value, state="stable_neutral"):
    st = baseline["states"].get(state, {}).get("stats", {}).get(metric)
    if not st or st["n"] < 20:
        st = baseline["global_stats"].get(metric)
    if not st:
        return 0.0
    return float((value - st["median"]) / max(st["scale"], 1e-6))

