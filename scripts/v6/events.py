"""Stage2 logic: unsmoothed delta/vel Onset-Apex-Offset spikes, speech weighting, mismatch and merging."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks


def _valid_run_ranges(usable: np.ndarray, shot_ids: np.ndarray):
    n = len(usable)
    i = 0
    while i < n:
        if not usable[i]:
            i += 1
            continue
        sid = shot_ids[i]
        j = i
        while j + 1 < n and usable[j + 1] and shot_ids[j + 1] == sid:
            j += 1
        yield i, j
        i = j + 1


def compute_after_speech_mask(speech_mask: np.ndarray, fps: float, pause_sec: float) -> np.ndarray:
    """True on non-speech frames shortly after speech ended (post-speech pause window)."""
    n = len(speech_mask)
    out = np.zeros(n, dtype=bool)
    window = max(1, int(round(pause_sec * fps)))
    last_speech = -10 ** 9
    for i in range(n):
        if speech_mask[i]:
            last_speech = i
        else:
            out[i] = bool(last_speech >= 0 and (i - last_speech) <= window)
    return out


def _macro_columns(data: dict[str, Any], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    classes = list(cfg.get("hsemotion", {}).get("classes") or
                   ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"])
    out = {}
    for c in classes:
        col = f"macro_{c}_prob"
        if col in data:
            out[c] = np.asarray(data[col], dtype=float)
    return out


def macro_context_for_range(data: dict[str, Any], cfg: dict[str, Any],
                            start: int, end: int) -> dict[str, Any]:
    n = int(data.get("n", len(data.get("shot_id", data.get("time_sec", [])))))
    a, b = max(0, int(start)), min(n - 1, int(end))
    cols = _macro_columns(data, cfg)
    classes = list(cols.keys())
    if not cols or b < a:
        return {"top1": None, "top1_prob": None, "distribution": {}, "n_frames": 0}
    valid = np.asarray(data.get("valid", np.ones(n, dtype=bool)), dtype=bool)
    idx = np.arange(a, b + 1)
    idx_valid = idx[valid[idx]]
    if idx_valid.size == 0:
        idx_valid = idx
    mat = np.column_stack([cols[c][idx_valid] for c in classes])
    finite = np.isfinite(mat).all(axis=1)
    if not finite.any():
        return {"top1": None, "top1_prob": None, "distribution": {}, "n_frames": 0}
    mat = mat[finite]
    med = np.median(mat, axis=0)
    total = float(med.sum())
    if total > 0:
        med = med / total
    names = [c.lower() for c in classes]
    j = int(np.argmax(med))
    return {
        "top1": names[j],
        "top1_prob": round(float(med[j]), 4),
        "distribution": {names[k]: round(float(med[k]), 4) for k in range(len(names))},
        "n_frames": int(len(mat)),
        "method": "window_median_valid_frames",
    }


def compute_mismatch(macro_ctx: dict[str, Any], spikes: list[dict[str, Any]],
                     cfg: dict[str, Any]) -> bool:
    mm = cfg.get("triggers", {}).get("mismatch", {})
    labels = {str(x).lower() for x in mm.get("macro_labels", ["neutral", "happiness"])}
    min_prob = float(mm.get("min_macro_prob", 0.40))
    micro = set(mm.get("micro_metrics", ["browDown", "press", "frown", "stretch", "squint"]))
    top = macro_ctx.get("top1")
    prob = macro_ctx.get("top1_prob")
    if top not in labels or prob is None or prob < min_prob:
        return False
    return any(sp["metric"] in micro for sp in spikes)


def detect_spikes(data: dict[str, Any], cfg: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    tr = cfg.get("triggers", {})
    delta_thr = tr.get("delta_thresholds", {})
    vel_thr = tr.get("velocity_thresholds", {})
    upper = set(tr.get("upper_metrics", ["browDown", "browUp", "browGap", "squint", "blink", "ear"]))
    lower = set(tr.get("lower_metrics", ["smile", "press", "stretch", "frown", "jaw", "asym", "lipGap"]))
    sp_cfg = tr.get("spike", {})
    min_rise = int(sp_cfg.get("min_rise_frames", 2))
    min_fall = int(sp_cfg.get("min_fall_frames", 2))
    min_dur_ms = float(sp_cfg.get("min_duration_ms", 80))
    max_dur_ms = float(sp_cfg.get("max_duration_ms", 3500))
    base_frac = float(sp_cfg.get("base_fraction", 0.20))
    min_promo_ratio = float(sp_cfg.get("min_peak_prominence_ratio", 0.45))
    min_peak_frames = int(sp_cfg.get("min_peak_frames", 2))
    w_cfg = tr.get("weights", {})
    after_speech_sec = float(tr.get("after_speech_pause_sec", 0.60))

    n = int(data.get("n", len(data.get("shot_id", data.get("time_sec", [])))))
    if n == 0:
        return []
    valid = np.asarray(data.get("valid", np.ones(n, dtype=bool)), dtype=bool)
    shot_ids = np.asarray(data.get("shot_id", np.zeros(n, dtype=int)), dtype=int)
    speech = np.asarray(data.get("speech_mask", np.zeros(n, dtype=bool)), dtype=bool)
    after_speech = compute_after_speech_mask(speech, fps, after_speech_sec)
    time_sec = np.asarray(data.get("time_sec", np.arange(n) / fps), dtype=float)

    spikes: list[dict[str, Any]] = []
    for metric in sorted(upper | lower):
        if metric not in delta_thr or metric not in vel_thr:
            continue
        dkey, vkey = f"delta_{metric}", f"vel_{metric}"
        if dkey not in data or vkey not in data:
            continue
        delta = np.asarray(data[dkey], dtype=float)
        vel = np.asarray(data[vkey], dtype=float)
        dt = float(delta_thr[metric])
        vt = float(vel_thr[metric])
        usable = valid & (shot_ids >= 0) & np.isfinite(delta) & np.isfinite(vel)
        absd = np.abs(delta)
        absv = np.abs(vel)
        region = "upper" if metric in upper else "lower"

        for run_a, run_b in _valid_run_ranges(usable, shot_ids):
            seg = absd[run_a:run_b + 1]
            vseg = absv[run_a:run_b + 1]
            if seg.size < max(3, min_rise + min_fall - 1):
                continue
            peaks, _ = find_peaks(seg, height=dt, prominence=dt * min_promo_ratio)
            vpeaks, _ = find_peaks(vseg, height=vt)
            candidates = sorted(set(int(p) for p in peaks) | set(int(p) for p in vpeaks))
            seen_apex: set[int] = set()
            for p_rel in candidates:
                apex_global = run_a + p_rel
                # For a velocity peak, snap to the local absolute-delta apex nearby.
                if p_rel not in peaks:
                    lo = max(0, p_rel - 2)
                    hi = min(seg.size - 1, p_rel + 2)
                    local_abs = seg[lo:hi + 1]
                    if local_abs.size == 0 or not np.isfinite(local_abs).any():
                        continue
                    apex_rel = lo + int(np.nanargmax(local_abs))
                    apex_global = run_a + apex_rel
                    p_rel = apex_rel
                if apex_global in seen_apex:
                    continue
                seen_apex.add(apex_global)
                peak_abs = float(absd[apex_global])
                if not np.isfinite(peak_abs) or peak_abs < dt:
                    continue
                base_thr = base_frac * peak_abs
                # Walk back to onset while the spike rises and stays above base threshold.
                j = apex_global
                while j - 1 >= run_a and absd[j - 1] > base_thr and absd[j - 1] <= absd[j] * 1.15 + 1e-12:
                    j -= 1
                onset = j
                # Walk forward to offset while the spike decays and stays above base threshold.
                k = apex_global
                while k + 1 <= run_b and absd[k + 1] > base_thr and absd[k + 1] <= absd[k] * 1.15 + 1e-12:
                    k += 1
                offset = k
                # Require a complete return to baseline inside the same valid shot run.
                if offset + 1 > run_b or absd[offset + 1] > base_thr:
                    continue
                rise_frames = apex_global - onset + 1
                fall_frames = offset - apex_global + 1
                if rise_frames < min_rise or fall_frames < min_fall:
                    continue
                dur_frames = offset - onset + 1
                dur_ms = dur_frames / fps * 1000.0
                if dur_ms < min_dur_ms or dur_ms > max_dur_ms:
                    continue
                peak_frames = int(np.sum(absd[onset:offset + 1] >= 0.8 * peak_abs))
                if peak_frames < min_peak_frames:
                    continue
                peak_vel_abs = float(np.nanmax(absv[onset:offset + 1]))
                if peak_vel_abs < vt:
                    continue
                # Weight by speech state and region.
                speaking = bool(speech[apex_global])
                post_speech = bool(after_speech[apex_global])
                if speaking:
                    weight = float(w_cfg.get("upper_speaking" if region == "upper" else "lower_speaking", 1.0))
                elif post_speech:
                    weight = float(w_cfg.get("upper_after_speech" if region == "upper" else "lower_after_speech", 1.0))
                else:
                    weight = float(w_cfg.get("upper_default" if region == "upper" else "lower_default", 1.0))
                amp_score = peak_abs / max(dt, 1e-9)
                vel_score = peak_vel_abs / max(vt, 1e-9)
                base_score = float((0.60 * amp_score + 0.40 * vel_score) * weight)
                vel_apex_rel = int(np.nanargmax(absv[onset:offset + 1]))
                vel_apex = onset + vel_apex_rel
                spikes.append({
                    "metric": metric,
                    "region": region,
                    "direction": "increase" if delta[apex_global] >= 0 else "decrease",
                    "onset": int(onset),
                    "apex": int(apex_global),
                    "offset": int(offset),
                    "onset_time_sec": round(float(time_sec[onset]), 4),
                    "apex_time_sec": round(float(time_sec[apex_global]), 4),
                    "offset_time_sec": round(float(time_sec[offset]), 4),
                    "duration_ms": round(float(dur_ms), 1),
                    "delta_peak": round(float(delta[apex_global]), 5),
                    "delta_peak_abs": round(peak_abs, 5),
                    "velocity_peak": round(float(vel[vel_apex]), 5),
                    "velocity_peak_abs": round(peak_vel_abs, 5),
                    "velocity_peak_time_sec": round(float(time_sec[vel_apex]), 4),
                    "threshold_delta": dt,
                    "threshold_velocity": vt,
                    "is_speaking_at_apex": speaking,
                    "is_after_speech_pause": post_speech,
                    "speech_weight": round(weight, 3),
                    "base_score": round(base_score, 4),
                    "shot_id": int(shot_ids[apex_global]),
                })
    spikes.sort(key=lambda x: (x["onset"], x["metric"]))
    return spikes


def _clip_window(core_start: int, core_end: int, apex: int, n: int, fps: float,
                 cfg: dict[str, Any]) -> tuple[int, int, float, float]:
    tr = cfg.get("triggers", {})
    pad_b = float(tr.get("pad_before_sec", 2.5))
    pad_a = float(tr.get("pad_after_sec", 2.5))
    min_sec = float(tr.get("clip_min_sec", 5.0))
    max_sec = float(tr.get("clip_max_sec", 10.0))
    duration = n / fps
    start = max(0.0, core_start / fps - pad_b)
    end = min(duration, (core_end + 1) / fps + pad_a)
    # Enforce minimum clip length by expanding around the window, clamped to the video.
    if end - start < min_sec:
        need = min_sec - (end - start)
        start = max(0.0, start - need / 2.0)
        end = min(duration, end + need / 2.0)
        if end - start < min_sec:
            if start <= 0.0:
                end = min(duration, start + min_sec)
            elif end >= duration:
                start = max(0.0, end - min_sec)
    # Enforce maximum clip length, centered on the apex when possible.
    if end - start > max_sec:
        center = apex / fps
        start = max(0.0, center - max_sec / 2.0)
        end = min(duration, start + max_sec)
        if end - start < min(max_sec, duration):
            start = max(0.0, end - max_sec)
    start_f = int(max(0, np.floor(start * fps)))
    end_f = int(min(n, np.ceil(end * fps)))
    if end_f <= start_f:
        end_f = min(n, start_f + 1)
    return start_f, end_f, start_f / fps, end_f / fps


def group_events(spikes: list[dict[str, Any]], data: dict[str, Any],
                 cfg: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    if not spikes:
        return []
    tr = cfg.get("triggers", {})
    w_cfg = tr.get("weights", {})
    gap_sec = float(tr.get("merge_gap_sec", 3.0))
    gap_frames = gap_sec * fps
    n = int(data.get("n", len(data.get("shot_id", data.get("time_sec", [])))))
    time_sec = np.asarray(data.get("time_sec", np.arange(n) / fps), dtype=float)
    shot_ids = np.asarray(data.get("shot_id", np.zeros(n, dtype=int)), dtype=int)
    speech = np.asarray(data.get("speech_mask", np.zeros(n, dtype=bool)), dtype=bool)
    valid = np.asarray(data.get("valid", np.ones(n, dtype=bool)), dtype=bool)
    quality = np.asarray(data.get("quality_score", valid.astype(float)), dtype=float)

    ordered = sorted(spikes, key=lambda s: (s["onset"], s["offset"]))
    groups: list[list[dict[str, Any]]] = []
    for sp in ordered:
        if groups:
            cur = groups[-1]
            cur_end = max(x["offset"] for x in cur)
            if (sp["onset"] - cur_end) < gap_frames:
                cur.append(sp)
                continue
        groups.append([sp])

    events: list[dict[str, Any]] = []
    for idx, group in enumerate(groups, 1):
        core_start = min(x["onset"] for x in group)
        core_end = max(x["offset"] for x in group)
        apex_spike = max(group, key=lambda s: (s["base_score"], s["delta_peak_abs"]))
        apex = int(apex_spike["apex"])
        macro_ctx = macro_context_for_range(data, cfg, core_start, core_end)
        mismatch = compute_mismatch(macro_ctx, group, cfg)
        best_score = max(float(x["base_score"]) for x in group)
        if mismatch:
            best_score *= float(w_cfg.get("mismatch_boost", 1.60))
        clip_start_f, clip_end_f, clip_start_s, clip_end_s = _clip_window(
            core_start, core_end, apex, n, fps, cfg,
        )
        core_valid = valid[core_start:core_end + 1]
        face_quality = float(np.nanmean(quality[core_start:core_end + 1][core_valid])) if core_valid.any() else 0.0
        if not np.isfinite(face_quality):
            face_quality = 0.0
        triggered_peaks = []
        for x in sorted(group, key=lambda s: (-s["base_score"], s["onset"])):
            triggered_peaks.append({
                "metric": x["metric"],
                "region": x["region"],
                "direction": x["direction"],
                "onset_time_sec": x["onset_time_sec"],
                "apex_time_sec": x["apex_time_sec"],
                "offset_time_sec": x["offset_time_sec"],
                "duration_ms": x["duration_ms"],
                "delta_peak": x["delta_peak"],
                "velocity_peak": x["velocity_peak"],
                "is_speaking_at_apex": x["is_speaking_at_apex"],
                "is_after_speech_pause": x["is_after_speech_pause"],
                "speech_weight": x["speech_weight"],
                "base_score": x["base_score"],
            })
        eid = f"evt_{idx:03d}"
        events.append({
            "index": idx,
            "event_id": eid,
            "shot_id": int(shot_ids[apex]),
            "shots_in_window": sorted(set(int(x) for x in shot_ids[core_start:core_end + 1] if x >= 0)),
            "time_range_sec": [round(float(clip_start_s), 3), round(float(clip_end_s), 3)],
            "spike_time_range_sec": [round(float(time_sec[core_start]), 3), round(float(time_sec[core_end]), 3)],
            "apex_time_sec": round(float(time_sec[apex]), 4),
            "duration_ms": round(float((core_end - core_start + 1) / fps * 1000.0), 1),
            "clip_duration_ms": round(float((clip_end_f - clip_start_f) / fps * 1000.0), 1),
            "is_speaking_at_apex": bool(speech[apex]),
            "macro_context_hsemotion": macro_ctx,
            "triggered_peaks": triggered_peaks,
            "mismatch_flag": bool(mismatch),
            "face_quality_score": round(face_quality, 4),
            "event_score": round(best_score, 4),
            "_core_start_frame": int(core_start),
            "_core_end_frame": int(core_end),
            "_apex_frame": int(apex),
            "_clip_start_frame": int(clip_start_f),
            "_clip_end_frame": int(clip_end_f),
        })
    events.sort(key=lambda e: e["apex_time_sec"])
    # Re-index by chronological apex time so filenames/report ordering align with timestamps.
    for k, ev in enumerate(events, 1):
        ev["index"] = k
        ev["event_id"] = f"evt_{k:03d}"
    return events
