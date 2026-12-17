"""Temporal action detection. Raw values stay untouched; smoothing never crosses a shot or a missing run."""
import csv
import json
import numpy as np
from scipy.signal import savgol_filter

from .baseline import robust_z
from .config import ROOT

TEMPORAL_METRICS = ["smile", "blink", "press", "jaw", "browUp", "browDown", "squint", "ear", "asym"]


def _runs(mask):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    return np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)


def smooth_signals(data, cfg):
    """Savgol smooth each metric inside same-shot contiguous valid runs; NaN elsewhere."""
    w = int(cfg["thresholds"]["smoothing"]["window"])
    p = int(cfg["thresholds"]["smoothing"]["polyorder"])
    out = {}
    for k in TEMPORAL_METRICS:
        raw = np.asarray(data.a[k], dtype=float)
        sm = np.full(data.n, np.nan)
        run_key = data.shot * 2 + data.valid.astype(int)
        for run in np.split(np.arange(data.n), np.where(np.diff(run_key) != 0)[0] + 1):
            if not data.valid[run[0]]:
                continue
            vals = raw[run]
            if len(run) >= w:
                sm[run] = savgol_filter(vals, w, p, mode="interp")
            else:
                sm[run] = vals
        out[k] = sm
    return out


def episodes(signal, data, threshold, min_frames=3, qmask=None, windows=None, merge_gap=1):
    """Return [start,end] episodes in frames (inclusive) from a high-value signal."""
    if qmask is None:
        qmask = data.qok
    m = qmask & np.isfinite(signal) & (signal >= threshold)
    if windows is not None:
        keep = np.zeros(data.n, bool)
        for a, b in windows:
            keep[a:b] = True
        m &= keep
    eps = []
    for run in _runs(m):
        # Do not let a run bridge a shot boundary; report each visible part separately.
        for part in np.split(run, np.where(np.diff(data.shot[run]) != 0)[0] + 1):
            if len(part) >= min_frames:
                eps.append([int(part[0]), int(part[-1])])
    # Merge only same-shot gaps <= merge_gap (one/two-frame dips); never merge across a cut.
    merged = []
    for e in eps:
        if merged:
            prev = merged[-1]
            if data.shot[prev[0]] == data.shot[e[0]] and qmask[prev[1]:e[0]+1].all() and np.isfinite(signal[prev[1]:e[0]+1]).all() and e[0] - prev[1] - 1 <= merge_gap:
                prev[1] = e[1]
                continue
        merged.append(e)
    return merged


def _episode_obj(signal, raw, data, e, name, baseline, offset=None, source_state="stable_neutral"):
    s, t = e
    seg = signal[s:t + 1]
    apex_rel = int(np.nanargmax(seg))
    apex = s + apex_rel
    cut_limited = (t == data.n - 1) or (data.shot[t] != data.shot[t + 1]) or (offset is not None and signal[t] >= offset)
    return {
        "name": name,
        "start": int(s), "end": int(t), "apex": int(apex),
        "start_s": round(s / data.fps, 4), "end_s": round(t / data.fps, 4), "apex_s": round(apex / data.fps, 4),
        "frames": int(t - s + 1), "duration_s": round((t - s + 1) / data.fps, 4),
        "peak": round(float(signal[apex]), 5),
        "raw_peak": round(float(np.nanmax(raw[s:t + 1])), 5),
        "shot": int(data.shot[apex]),
        "shots": sorted(set(int(x) for x in data.shot[s:t + 1])),
        "cut_limited": bool(cut_limited),
        "z_peak_vs_stable": round(robust_z(baseline, name, float(signal[apex]), source_state), 3),
    }


def detect_actions(data, baseline, cfg):
    sig = smooth_signals(data, cfg)
    th = cfg["thresholds"]
    a = data.a
    core = [(int(cfg["analysis"]["core_window"][0] * data.fps), int(cfg["analysis"]["core_window"][1] * data.fps))]
    contrast = [(int(cfg["analysis"]["contrast_window"][0] * data.fps), int(cfg["analysis"]["contrast_window"][1] * data.fps))]
    windows = core + contrast
    blinks = []
    for k, b in enumerate(episodes(sig["blink"], data, th["blink"]["onset"], th["blink"]["min_frames"], windows=windows)):
        o = _episode_obj(sig["blink"], a["blink"], data, b, "blink", baseline, offset=th["blink"]["offset"])
        o["id"] = f"B{k + 1:02d}"
        o["ear_min"] = round(float(np.nanmin(a["ear"][b[0]:b[1] + 1])), 5)
        o["smile_at_start"] = round(float(a["smile"][b[0]]), 5)
        o["smile_at_apex"] = round(float(a["smile"][o["apex"]]), 5)
        blinks.append(o)
    smiles = []
    for k, e in enumerate(episodes(sig["smile"], data, th["smile"]["onset"], th["smile"]["min_frames"], windows=windows, merge_gap=th["smile"]["merge_gap_frames"])):
        o = _episode_obj(sig["smile"], a["smile"], data, e, "smile", baseline)
        if o["peak"] < th["smile"]["apex_min"]:
            continue
        o["id"] = f"S{k + 1:02d}"
        o["apex_blink"] = round(float(a["blink"][o["apex"]]), 5)
        o["apex_ear"] = round(float(a["ear"][o["apex"]]), 5)
        o["apex_jaw"] = round(float(a["jaw"][o["apex"]]), 5)
        o["apex_press"] = round(float(a["press"][o["apex"]]), 5)
        o["apex_browDown"] = round(float(a["browDown"][o["apex"]]), 5)
        o["apex_browUp"] = round(float(a["browUp"][o["apex"]]), 5)
        o["apex_fer_happy"] = round(float(data.fer_display[o["apex"], 3] * 100), 3) if np.isfinite(data.fer_display[o["apex"], 3]) else None
        smiles.append(o)
    press = []
    for k, e in enumerate(episodes(sig["press"], data, th["press"]["strong"], 3, windows=windows)):
        o = _episode_obj(sig["press"], a["press"], data, e, "press", baseline)
        o["id"] = f"P{k + 1:02d}"
        press.append(o)
    if not cfg.get("legacy_bridge", False):
        return dict(smooth=sig,blinks=blinks,smiles=smiles,press=press,windows=dict(core=core,contrast=contrast))
    # Merge adjacent smile episodes that are separated only by a shot cut and have no time gap.
    merged_smiles = []
    for s in smiles:
        if merged_smiles:
            prev = merged_smiles[-1]
            if s["start"] == prev["end"] + 1 and s["start"] in (prev["end"] + 1,) and set(prev["shots"]) != set(s["shots"]):
                prev["end"] = s["end"]
                prev["end_s"] = s["end_s"]
                prev["frames"] = prev["end"] - prev["start"] + 1
                prev["duration_s"] = round(prev["frames"] / data.fps, 4)
                prev["shots"] = sorted(set(prev["shots"] + s["shots"]))
                prev["cut_bridged"] = True
                if s["peak"] > prev["peak"]:
                    prev.update({k: s[k] for k in ("apex", "apex_s", "peak", "raw_peak", "apex_jaw", "apex_press", "apex_browDown", "apex_browUp", "apex_fer_happy", "apex_blink", "apex_ear")})
                continue
        merged_smiles.append(s)
    return {"smooth": sig, "blinks": blinks, "smiles": merged_smiles, "press": press, "windows": {"core": core, "contrast": contrast}}


def write_temporal_features(data, baseline, cfg, temporal):
    out = ROOT / cfg["analysis"]["output_dir"]
    sig = temporal["smooth"]
    a = data.a
    cols = ["frame", "time_s", "shot", "quality", "in_core", "in_contrast", "state"]
    for k in TEMPORAL_METRICS:
        cols += [f"{k}_raw", f"{k}_smooth", f"{k}_z_stable"]
    c0, c1 = [int(x * data.fps) for x in cfg["analysis"]["core_window"]]
    k0, k1 = [int(x * data.fps) for x in cfg["analysis"]["contrast_window"]]
    with open(out / "temporal_features.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(data.n):
            row = [i, round(i / data.fps, 4), int(data.shot[i]), data.quality_label(i), int(c0 <= i < c1), int(k0 <= i < k1), _state_of(data, i)]
            for k in TEMPORAL_METRICS:
                raw = float(a[k][i]) if np.isfinite(a[k][i]) else ""
                sm = float(sig[k][i]) if np.isfinite(sig[k][i]) else ""
                z = round(robust_z(baseline, k, float(sig[k][i])), 3) if np.isfinite(sig[k][i]) else ""
                row += [round(raw, 5) if raw != "" else "", round(sm, 5) if sm != "" else "", z]
            w.writerow(row)
    return {"features_csv": str(out / "temporal_features.csv"), "rows": data.n}


def _state_of(data, i):
    cfg = data.cfg
    states = cfg["analysis"]["baseline_states"]
    for name in ("big_laugh", "head_down"):
        sp = states[name]
        if any(lo <= i < hi for lo, hi in sp["windows"]):
            return name
    if data.qok[i] and abs(data.yaw[i]) > 30:
        return "profile"
    if data.qok[i] and abs(data.yaw[i]) <= 15:
        return "frontal"
    return "other"
