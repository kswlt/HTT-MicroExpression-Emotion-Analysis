"""Shared trigger helpers: PTS-based delta/velocity spikes with incomplete/multi-peak support."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from ...core.schemas import AtomicEvent, EvidenceRef


def group_rows_by_person(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r.get("person_id", "unknown")), []).append(r)
    for pid in groups:
        groups[pid].sort(key=lambda r: (float(r.get("pts_sec", 0.0)), int(r.get("frame_index", 0))))
    return groups


def global_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_frame: dict[int, dict[str, Any]] = {}
    for r in rows:
        fi = int(r.get("frame_index", 0))
        if fi not in by_frame or str(r.get("person_id")) == "unknown":
            by_frame[fi] = r
    return [by_frame[k] for k in sorted(by_frame)]


def _as_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None if v is None else (1.0 if v else 0.0)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def get_baseline(baselines: dict[str, Any], pid: str, shot_id: int, key: str,
                 prefer_nonspeech: bool = True) -> dict[str, Any]:
    candidates = []
    if prefer_nonspeech:
        ns = baselines.get("non_speech_baseline", {}).get(pid, {}).get("stats", {}).get(key)
        if ns and ns.get("median") is not None:
            candidates.append(ns)
    pb = baselines.get("person_baseline", {}).get(pid, {}).get(key)
    if pb and pb.get("median") is not None:
        candidates.append(pb)
    sb = baselines.get("shot_baseline", {}).get(str(shot_id), {}).get(key)
    if sb and sb.get("median") is not None:
        candidates.append(sb)
    gb = baselines.get("global_baseline", {}).get(key)
    if gb and gb.get("median") is not None:
        candidates.append(gb)
    if not candidates:
        return {"median": None, "scale": None, "reliability": 0.0, "n": 0}
    # Prefer highest reliability among with n>=min? Person baseline usually most specific; use first.
    return candidates[0]


def baseline_signal(rows: list[dict[str, Any]], key: str, baselines: dict[str, Any]) -> tuple[list[float | None], list[float | None], list[float | None], dict[str, Any]]:
    pts = [float(r.get("pts_sec", 0.0)) for r in rows]
    raw = [_as_float(r.get(key)) for r in rows]
    pid = str(rows[0].get("person_id", "unknown")) if rows else "unknown"
    shot = int(rows[0].get("shot_id", 0)) if rows else 0
    st = get_baseline(baselines, pid, shot, key)
    med = st.get("median")
    if med is None:
        # Derived feature (e.g. blendshape composite) or global feature not in stored baseline:
        # compute a robust local baseline and keep its reliability explicit.
        vals = [v for v in raw if v is not None]
        if len(vals) >= 4:
            arr = np.asarray(vals, dtype=float)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            st = {"median": med, "mad": mad, "scale": max(1.4826 * mad, 1e-6),
                  "p10": float(np.percentile(arr, 10)), "p90": float(np.percentile(arr, 90)),
                  "n": len(vals), "sufficient": len(vals) >= 8,
                  "reliability": round(min(1.0, len(vals) / 8.0), 4),
                  "source": "derived_series_local_median"}
    delta = [None if (v is None or med is None) else v - float(med) for v in raw]
    vel: list[float | None] = [None] * len(rows)
    for i in range(1, len(rows)):
        if (delta[i] is None or delta[i - 1] is None):
            continue
        same_shot = int(rows[i].get("shot_id", 0)) == int(rows[i - 1].get("shot_id", 0))
        consecutive = int(rows[i].get("frame_index", 0)) == int(rows[i - 1].get("frame_index", 0)) + 1
        dt = pts[i] - pts[i - 1]
        if same_shot and consecutive and dt > 1e-6:
            vel[i] = (delta[i] - delta[i - 1]) / dt
    return delta, vel, raw, st


def _runs(rows: list[dict[str, Any]], vals: list[float | None]) -> list[tuple[int, int]]:
    out = []
    n = len(rows)
    i = 0
    while i < n:
        if vals[i] is None:
            i += 1
            continue
        shot = int(rows[i].get("shot_id", 0))
        j = i
        while (j + 1 < n and vals[j + 1] is not None
               and int(rows[j + 1].get("shot_id", 0)) == shot
               and int(rows[j + 1].get("frame_index", 0)) == int(rows[j].get("frame_index", 0)) + 1):
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(text))[:60]


def detect_spikes_on_series(rows: list[dict[str, Any]], key: str, baselines: dict[str, Any],
                            *, detector_id: str, modality: str, event_type: str,
                            delta_thr: float, vel_thr: float, cfg: dict[str, Any],
                            min_duration_ms: float = 60.0, max_duration_ms: float | None = 5000.0,
                            min_prominence_ratio: float = 0.4, base_fraction: float = 0.2,
                            quality_key: str | None = None, feature_refs: list[str] | None = None,
                            evidence_refs: list[EvidenceRef] | None = None,
                            direction_abs: bool = False) -> list[AtomicEvent]:
    if not rows:
        return []
    pts = [float(r.get("pts_sec", 0.0)) for r in rows]
    delta, vel, raw, st = baseline_signal(rows, key, baselines)
    if st.get("median") is None:
        return []
    usable = [i for i in range(len(rows)) if delta[i] is not None]
    if not usable:
        return []
    y = np.array([abs(delta[i]) if delta[i] is not None else 0.0 for i in range(len(rows))], dtype=float)
    vabs = np.array([abs(vel[i]) if vel[i] is not None else 0.0 for i in range(len(rows))], dtype=float)
    event_objs: list[AtomicEvent] = []
    used_event_ids: set[str] = set()
    tr_cfg = cfg.get("triggers", {})
    quality_min = float(tr_cfg.get("quality_min_face", 0.25))
    for run_a, run_b in _runs(rows, delta):
        seg = y[run_a:run_b + 1]
        if seg.size == 0 or float(seg.max()) < delta_thr:
            continue
        peaks, _ = find_peaks(seg, height=delta_thr, prominence=delta_thr * min_prominence_ratio)
        if peaks.size == 0 and seg.size > 0 and seg.max() >= delta_thr:
            # Incomplete boundary peak (e.g. event starts/ends at shot edge).
            p = int(np.argmax(seg))
            peaks = np.array([p])
        peaks = sorted(set(int(p) for p in peaks) | ({int(np.argmax(seg))} if seg.max() >= delta_thr and peaks.size == 0 else set()))
        made = set()
        for p_rel in sorted(peaks):
            apex = run_a + p_rel
            if apex in made:
                continue
            made.add(apex)
            peak_abs = float(y[apex])
            if peak_abs < delta_thr:
                continue
            base_thr = base_fraction * peak_abs
            j = apex
            while j - 1 >= run_a and y[j - 1] > base_thr and y[j - 1] <= y[j] * 1.15 + 1e-12:
                j -= 1
            onset = j
            k = apex
            while k + 1 <= run_b and y[k + 1] > base_thr and y[k + 1] <= y[k] * 1.15 + 1e-12:
                k += 1
            offset = k
            complete = (onset > run_a or (onset == 0 and y[onset] <= base_thr)) and (offset < run_b or (offset == run_b and y[offset] <= base_thr))
            # Complete only when values actually return to baseline on both sides within valid run.
            left_return = onset > run_a and y[onset - 1] <= base_thr
            right_return = offset < run_b and y[offset + 1] <= base_thr
            complete = bool(left_return and right_return)
            if offset == onset:
                # single frame candidate: allowed but flagged incomplete/short
                complete = False
            dur_ms = (pts[offset] - pts[onset]) * 1000.0 if offset >= onset else 0.0
            if dur_ms < min_duration_ms:
                # keep a single-frame ultra-short event only if peak is substantial? Filter noise as required.
                continue
            if max_duration_ms is not None and dur_ms > max_duration_ms:
                continue
            peak_vel = float(np.max(vabs[onset:offset + 1])) if offset >= onset else 0.0
            if peak_vel < vel_thr:
                continue
            # Multi-peak check: more than one local maximum above base threshold in event interval.
            inner = y[onset:offset + 1]
            mp_peaks = find_peaks(inner, height=base_thr)[0]
            multi_peak = len(mp_peaks) > 1
            truncated = bool(not complete and (not left_return or not right_return))
            # Quality over event window.
            qvals = []
            for qidx in range(onset, offset + 1):
                qk = quality_key
                if qk:
                    qv = _as_float(rows[qidx].get(qk))
                    if qv is not None:
                        qvals.append(qv)
            q_score = float(np.mean(qvals)) if qvals else None
            eid_base = (f"at_{_slug(detector_id)}_{_slug(rows[onset].get('person_id', 'unknown'))}_"
                        f"{int(rows[onset].get('frame_index', 0)):06d}_"
                        f"{int(rows[apex].get('frame_index', apex)):06d}_{_slug(event_type)}")
            eid = eid_base
            suffix = 2
            while eid in used_event_ids:
                eid = f"{eid_base}_{suffix}"
                suffix += 1
            used_event_ids.add(eid)
            amp_factor = min(5.0, peak_abs / max(delta_thr, 1e-9))
            vel_factor = min(5.0, peak_vel / max(vel_thr, 1e-9))
            dur_factor = min(3.0, math.log1p(max(dur_ms, 0.0) / 100.0))
            quality_factor = 1.0 if q_score is None else max(0.0, min(1.0, float(q_score)))
            candidate_score = round((0.45 * amp_factor + 0.35 * vel_factor + 0.20 * dur_factor) * (0.5 + 0.5 * quality_factor), 4)
            features = {
                "metric": key,
                "delta_peak": round(float(delta[apex]), 6) if delta[apex] is not None else None,
                "delta_peak_abs": round(peak_abs, 6),
                "velocity_peak": round(float(vel[apex]), 6) if vel[apex] is not None else None,
                "velocity_peak_abs": round(peak_vel, 6),
                "raw_peak": round(float(raw[apex]), 6) if raw[apex] is not None else None,
                "baseline_median": st.get("median"),
                "baseline_scale": st.get("scale"),
                "baseline_reliability": st.get("reliability"),
                "baseline_n": st.get("n"),
                "duration_ms": round(float(dur_ms), 2),
                "complete_shape": complete,
                "multi_peak": bool(multi_peak),
                "truncated": truncated,
                "threshold_delta": delta_thr,
                "threshold_velocity": vel_thr,
                "speaking_during_event": rows[apex].get("raw_speech_mask_global"),
                "quality_threshold": quality_min,
                "quality_low": bool(q_score is not None and q_score < quality_min),
                "candidate_score": candidate_score,
                "candidate_score_components": {
                    "amplitude": round(amp_factor, 4), "velocity": round(vel_factor, 4),
                    "duration": round(dur_factor, 4), "quality": round(quality_factor, 4),
                },
            }
            ev = AtomicEvent(
                event_id=eid,
                person_id=str(rows[onset].get("person_id", "unknown")),
                shot_id=int(rows[apex].get("shot_id", 0)),
                modality=modality,
                event_type=event_type,
                onset_sec=round(pts[onset], 6),
                apex_sec=round(pts[apex], 6),
                offset_sec=round(pts[offset], 6),
                detector_id=detector_id,
                onset_frame=int(rows[onset].get("frame_index", onset)),
                apex_frame=int(rows[apex].get("frame_index", apex)),
                offset_frame=int(rows[offset].get("frame_index", offset)),
                complete_shape=complete,
                multi_peak=bool(multi_peak),
                truncated_by_occlusion=bool(truncated),
                speaking_during_event=rows[apex].get("raw_speech_mask_global"),
                feature_refs=list(feature_refs or ["stage1/frame_features"]),
                quality_score=None if q_score is None else round(q_score, 4),
                evidence_refs=list(evidence_refs or []),
                features=features,
                metadata={"detector_series_key": key, "trigger_version": "2.0"},
            ).validate()
            event_objs.append(ev)
    event_objs.sort(key=lambda e: -float((e.features or {}).get("candidate_score", 0.0)))
    return event_objs
