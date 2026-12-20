"""Nine independent Stage2 triggers. Single modalities may emit events without face motion."""
from __future__ import annotations

import copy
import re
from typing import Any

import numpy as np

from ...core.interfaces.trigger import Trigger, TriggerContext
from ...core.schemas import AtomicEvent, EdgeRelation
from .common import (baseline_signal, detect_spikes_on_series, get_baseline, global_rows,
                     group_rows_by_person)


def _slug(text: Any) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(text))
    return s[:60] or "x"


def _avg_keys(row: dict[str, Any], keys: list[str]) -> float | None:
    vals = []
    for k in keys:
        v = row.get(k)
        if v is None:
            continue
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            continue
    return sum(vals) / len(vals) if vals else None


_FACE_DERIVED = {
    "browDown": ["raw_bs_browDownLeft", "raw_bs_browDownRight"],
    "browUp": ["raw_bs_browInnerUp", "raw_bs_browOuterUpLeft", "raw_bs_browOuterUpRight"],
    "blink": ["raw_bs_eyeBlinkLeft", "raw_bs_eyeBlinkRight"],
    "squint": ["raw_bs_eyeSquintLeft", "raw_bs_eyeSquintRight"],
    "smile": ["raw_bs_mouthSmileLeft", "raw_bs_mouthSmileRight"],
    "press": ["raw_bs_mouthPressLeft", "raw_bs_mouthPressRight"],
    "frown": ["raw_bs_mouthFrownLeft", "raw_bs_mouthFrownRight"],
    "stretch": ["raw_bs_mouthStretchLeft", "raw_bs_mouthStretchRight"],
    "jaw": ["raw_bs_jawOpen"],
}


def _row_quality_key(rows: list[dict[str, Any]]) -> str | None:
    if any(r.get("raw_face_quality_score") is not None for r in rows):
        return "raw_face_quality_score"
    return None


class FaceMotionTrigger(Trigger):
    name = "face_motion"
    modality = "face_motion"
    detector_id = "face_motion.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("face", {})
        self.enabled = bool(t.get("enabled", True))
        self.metrics = t.get("metrics") or {
            "browDown": {"delta": 0.06, "vel": 0.15},
            "browUp": {"delta": 0.09, "vel": 0.22},
            "blink": {"delta": 0.16, "vel": 0.35},
            "squint": {"delta": 0.08, "vel": 0.18},
            "smile": {"delta": 0.10, "vel": 0.22},
            "press": {"delta": 0.10, "vel": 0.22},
            "frown": {"delta": 0.08, "vel": 0.18},
            "stretch": {"delta": 0.08, "vel": 0.18},
            "jaw": {"delta": 0.08, "vel": 0.18},
        }
        self.min_dur = float(t.get("min_duration_ms", 30.0))
        self.max_dur = float(t.get("max_duration_ms", 4000.0))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = context.features.get("rows", [])
        baselines = context.baselines or {}
        events: list[AtomicEvent] = []
        for pid, pr in group_rows_by_person(rows).items():
            if not any(k.startswith("raw_bs_") and pr_i.get(k) is not None for pr_i in pr for k in _FACE_DERIVED.get("browDown", [])):
                # Also detect generic presence of any raw_bs_ column.
                if not any(str(k).startswith("raw_bs_") and pr_i.get(k) is not None for pr_i in pr for k in pr_i.keys()):
                    continue
            for metric, sources in _FACE_DERIVED.items():
                if metric not in self.metrics:
                    continue
                thr = self.metrics[metric]
                derived_rows = []
                for r in pr:
                    nr = dict(r)
                    nr[f"raw_fm_{metric}"] = _avg_keys(r, sources)
                    derived_rows.append(nr)
                if not any(r.get(f"raw_fm_{metric}") is not None for r in derived_rows):
                    continue
                events.extend(detect_spikes_on_series(
                    derived_rows, f"raw_fm_{metric}", baselines,
                    detector_id=self.detector_id, modality=self.modality, event_type=f"face_{metric}",
                    delta_thr=float(thr.get("delta", 0.08)), vel_thr=float(thr.get("vel", 0.2)),
                    cfg=self.cfg, min_duration_ms=self.min_dur, max_duration_ms=self.max_dur,
                    quality_key=_row_quality_key(derived_rows),
                    feature_refs=["stage1/frame_features"],
                ))
        return events


class OpticalFlowTrigger(Trigger):
    name = "optical_flow"
    modality = "optical_flow"
    detector_id = "optical_flow.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("optical_flow", {})
        self.enabled = bool(t.get("enabled", True))
        self.metrics = t.get("metrics") or {
            "raw_flow_motion_mean": {"delta": 0.04, "vel": 0.12},
            "raw_flow_motion_max": {"delta": 0.15, "vel": 0.40},
            "raw_flow_symmetry_abs": {"delta": 0.15, "vel": 0.35},
        }
        self.min_dur = float(t.get("min_duration_ms", 30.0))
        self.max_dur = float(t.get("max_duration_ms", 4000.0))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = context.features.get("rows", [])
        baselines = context.baselines or {}
        events: list[AtomicEvent] = []
        for metric, thr in self.metrics.items():
            for pid, pr in group_rows_by_person(rows).items():
                if not any(r.get(metric) is not None for r in pr):
                    continue
                events.extend(detect_spikes_on_series(
                    pr, metric, baselines,
                    detector_id=self.detector_id, modality=self.modality, event_type=f"flow_{metric.replace('raw_', '')}",
                    delta_thr=float(thr.get("delta", 0.05)), vel_thr=float(thr.get("vel", 0.15)),
                    cfg=self.cfg, min_duration_ms=self.min_dur, max_duration_ms=self.max_dur,
                    quality_key=_row_quality_key(pr),
                    feature_refs=["stage1/frame_features"],
                ))
        return events


class HeadMotionTrigger(Trigger):
    name = "head_motion"
    modality = "head_motion"
    detector_id = "head_motion.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("head", {})
        self.enabled = bool(t.get("enabled", True))
        self.metrics = t.get("metrics") or {
            "raw_face_yaw": {"delta": 8.0, "vel": 25.0},
            "raw_face_pitch": {"delta": 6.0, "vel": 20.0},
            "raw_face_roll": {"delta": 6.0, "vel": 20.0},
        }
        self.min_dur = float(t.get("min_duration_ms", 40.0))
        self.max_dur = float(t.get("max_duration_ms", 5000.0))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = context.features.get("rows", [])
        baselines = context.baselines or {}
        events: list[AtomicEvent] = []
        for metric, thr in self.metrics.items():
            for pid, pr in group_rows_by_person(rows).items():
                if not any(r.get(metric) is not None for r in pr):
                    continue
                events.extend(detect_spikes_on_series(
                    pr, metric, baselines,
                    detector_id=self.detector_id, modality=self.modality,
                    event_type=f"head_{metric.replace('raw_face_', '')}",
                    delta_thr=float(thr.get("delta", 8.0)), vel_thr=float(thr.get("vel", 25.0)),
                    cfg=self.cfg, min_duration_ms=self.min_dur, max_duration_ms=self.max_dur,
                    quality_key=_row_quality_key(pr),
                    feature_refs=["stage1/frame_features"],
                ))
        return events


class BodyPoseTrigger(Trigger):
    name = "body_pose"
    modality = "body_pose"
    detector_id = "body_pose.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("pose", {})
        self.enabled = bool(t.get("enabled", True))
        self.metrics = t.get("metrics") or {
            "raw_pose_torso_lean_deg": {"delta": 6.0, "vel": 18.0},
            "raw_pose_shoulder_raise": {"delta": 0.05, "vel": 0.15},
        }
        self.min_dur = float(t.get("min_duration_ms", 60.0))
        self.max_dur = float(t.get("max_duration_ms", 5000.0))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = context.features.get("rows", [])
        baselines = context.baselines or {}
        events: list[AtomicEvent] = []
        for metric, thr in self.metrics.items():
            for pid, pr in group_rows_by_person(rows).items():
                if not any(r.get(metric) is not None for r in pr):
                    continue
                events.extend(detect_spikes_on_series(
                    pr, metric, baselines,
                    detector_id=self.detector_id, modality=self.modality,
                    event_type=f"pose_{metric.replace('raw_pose_', '')}",
                    delta_thr=float(thr.get("delta", 6.0)), vel_thr=float(thr.get("vel", 18.0)),
                    cfg=self.cfg, min_duration_ms=self.min_dur, max_duration_ms=self.max_dur,
                    quality_key="raw_pose_quality",
                    feature_refs=["stage1/frame_features", "stage1/pose_observations"],
                ))
        return events


class GestureTrigger(Trigger):
    name = "gesture"
    modality = "gesture"
    detector_id = "gesture.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("gesture", {})
        self.enabled = bool(t.get("enabled", True))
        self.speed_thr = float(t.get("motion_speed_delta", 3.0))
        self.speed_vel = float(t.get("motion_speed_vel", 8.0))
        self.touch_enabled = bool(t.get("face_touch_transitions", True))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = context.features.get("rows", [])
        baselines = context.baselines or {}
        events: list[AtomicEvent] = []
        for pid, pr in group_rows_by_person(rows).items():
            if any(r.get("raw_hand_motion_speed_max") is not None for r in pr):
                events.extend(detect_spikes_on_series(
                    pr, "raw_hand_motion_speed_max", baselines,
                    detector_id=self.detector_id, modality=self.modality,
                    event_type="gesture_motion_speed",
                    delta_thr=self.speed_thr, vel_thr=self.speed_vel, cfg=self.cfg,
                    min_duration_ms=30.0, max_duration_ms=5000.0,
                    quality_key=None,
                    feature_refs=["stage1/frame_features", "stage1/hand_observations"],
                ))
            if self.touch_enabled:
                touch = [1 if r.get("raw_hand_touching_face") in (1, True) else 0 for r in pr]
                i = 0
                while i < len(pr):
                    if touch[i]:
                        j = i
                        while j + 1 < len(pr) and touch[j + 1]:
                            j += 1
                        onset_row, apex_row, offset_row = pr[i], pr[i], pr[j]
                        complete = i > 0 and j + 1 < len(pr)
                        pts_o = float(onset_row.get("pts_sec", 0.0))
                        pts_a = float(apex_row.get("pts_sec", 0.0))
                        pts_e = float(offset_row.get("pts_sec", 0.0))
                        events.append(AtomicEvent(
                            event_id=f"at_gesture_{pid}_{int(onset_row.get('frame_index', 0)):06d}_face_touch",
                            person_id=pid, shot_id=int(onset_row.get("shot_id", 0)),
                            modality=self.modality, event_type="gesture_face_touch",
                            detector_id=self.detector_id, onset_sec=pts_o, apex_sec=pts_a, offset_sec=pts_e,
                            onset_frame=int(onset_row.get("frame_index", 0)),
                            apex_frame=int(apex_row.get("frame_index", 0)),
                            offset_frame=int(offset_row.get("frame_index", 0)),
                            complete_shape=complete, multi_peak=False,
                            truncated_by_occlusion=not complete,
                            speaking_during_event=apex_row.get("raw_speech_mask_global"),
                            feature_refs=["stage1/frame_features", "stage1/hand_observations"],
                            quality_score=None,
                            features={"duration_ms": round((pts_e - pts_o) * 1000.0, 2),
                                      "touching_face": True},
                            metadata={"trigger_version": "2.0"},
                        ).validate())
                        i = j + 1
                    else:
                        i += 1
        return events


class AudioChangeTrigger(Trigger):
    name = "audio_change"
    modality = "audio"
    detector_id = "audio_change.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("audio", {})
        self.enabled = bool(t.get("enabled", True))
        self.metrics = t.get("metrics") or {
            "raw_rms_db": {"delta": 6.0, "vel": 20.0},
            "raw_f0_hz": {"delta": 25.0, "vel": 80.0},
        }

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = global_rows(context.features.get("rows", []))
        if not rows:
            return []
        # Mark global audio as explicitly unknown speaker.
        gr = []
        for r in rows:
            nr = dict(r)
            nr["person_id"] = "unknown"
            gr.append(nr)
        baselines = context.baselines or {}
        events: list[AtomicEvent] = []
        for metric, thr in self.metrics.items():
            if not any(r.get(metric) is not None for r in gr):
                continue
            events.extend(detect_spikes_on_series(
                gr, metric, baselines,
                detector_id=self.detector_id, modality=self.modality,
                event_type=f"audio_{metric.replace('raw_', '')}",
                delta_thr=float(thr.get("delta", 6.0)), vel_thr=float(thr.get("vel", 20.0)),
                cfg=self.cfg, min_duration_ms=40.0, max_duration_ms=5000.0,
                quality_key=None, feature_refs=["stage1/audio_features"],
            ))
        return events


class SpeechPauseTrigger(Trigger):
    name = "speech_pause"
    modality = "speech"
    detector_id = "speech_pause.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("speech", {})
        self.enabled = bool(t.get("enabled", True))
        self.min_pause = float(t.get("min_pause_sec", 0.25))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        rows = global_rows(context.features.get("rows", []))
        if not rows:
            return []
        mask = []
        for r in rows:
            v = r.get("raw_speech_mask_global")
            mask.append(None if v is None else int(v))
        if all(v is None for v in mask):
            return []
        events: list[AtomicEvent] = []
        n = len(rows)
        i = 0
        while i < n:
            if mask[i] != 0:
                i += 1
                continue
            j = i
            while j + 1 < n and mask[j + 1] == 0:
                j += 1
            prev_speech = i > 0 and mask[i - 1] == 1
            next_speech = j + 1 < n and mask[j + 1] == 1
            if prev_speech:
                t0 = float(rows[i].get("pts_sec", 0.0))
                t1 = float(rows[j + 1].get("pts_sec", 0.0)) if j + 1 < n else float(rows[j].get("pts_sec", 0.0))
                dur = t1 - t0
                if dur >= self.min_pause:
                    events.append(AtomicEvent(
                        event_id=f"at_speech_pause_unknown_{int(rows[i].get('frame_index', 0)):06d}",
                        person_id="unknown", shot_id=int(rows[i].get("shot_id", 0)),
                        modality=self.modality, event_type="speech_pause",
                        detector_id=self.detector_id, onset_sec=round(t0, 6), apex_sec=round(t0, 6), offset_sec=round(t1, 6),
                        onset_frame=int(rows[i].get("frame_index", 0)),
                        apex_frame=int(rows[i].get("frame_index", 0)),
                        offset_frame=int(rows[j].get("frame_index", 0)),
                        complete_shape=bool(next_speech), multi_peak=False,
                        truncated_by_occlusion=False,
                        speaking_during_event=False,
                        feature_refs=["stage1/audio_features", "stage1/frame_features"],
                        quality_score=None,
                        features={"duration_ms": round(dur * 1000.0, 2),
                                  "after_speech": True, "bounded_by_speech": bool(next_speech)},
                        metadata={"trigger_version": "2.0"}).validate())
            i = j + 1
        return events


class DialogueTrigger(Trigger):
    name = "dialogue"
    modality = "dialogue"
    detector_id = "dialogue.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("dialogue", {})
        self.enabled = bool(t.get("enabled", True))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        transcript = context.features.get("transcript") or context.metadata.get("transcript") or []
        events: list[AtomicEvent] = []
        for seg in transcript:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            sid = str(seg.get("segment_id", f"seg_{len(events)+1}"))
            is_q = bool(re.search(r"[?？]|吗|呢|什么|怎么|为什么|是否", text))
            start = float(seg.get("start_sec", 0.0))
            end = float(seg.get("end_sec", start))
            events.append(AtomicEvent(
                event_id=f"at_dialogue_{sid}",
                person_id="unknown", shot_id=0, modality=self.modality,
                event_type="dialogue_question" if is_q else "dialogue_turn",
                detector_id=self.detector_id, onset_sec=start, apex_sec=None, offset_sec=end,
                complete_shape=True, multi_peak=False, truncated_by_occlusion=False,
                feature_refs=["stage1/transcript"],
                quality_score=seg.get("confidence"),
                features={"text": text, "speaker_id": seg.get("speaker_id", "unknown"),
                          "is_question": is_q,
                          "person_speech_assignments": seg.get("person_speech_assignments", {})},
                metadata={"trigger_version": "2.0"}).validate())
        return events


class InteractionTrigger(Trigger):
    name = "interaction"
    modality = "interaction"
    detector_id = "interaction.v1"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        t = cfg.get("triggers", {}).get("interaction", {})
        self.enabled = bool(t.get("enabled", True))
        self.window_sec = float(t.get("window_sec", 2.0))
        self.response_window_sec = float(t.get("response_window_sec", 5.0))

    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        if not self.enabled:
            return []
        prior = context.features.get("prior_events", [])
        if not prior:
            return []
        events: list[AtomicEvent] = []
        seen = set()
        # Cross-person co-occurrence aggregated per person-pair and time bucket to avoid O(n^2) explosion.
        buckets: dict[int, dict[str, list[AtomicEvent]]] = {}
        for e in prior:
            if e.modality == "interaction" or e.person_id in ("unknown", "interaction"):
                continue
            b = int(max(0.0, e.onset_sec) // max(self.window_sec, 1e-6))
            buckets.setdefault(b, {}).setdefault(e.person_id, []).append(e)
        for bucket_idx in sorted(buckets):
            by_person = buckets[bucket_idx]
            persons = sorted(by_person)
            for pi in range(len(persons)):
                for pj in range(pi + 1, len(persons)):
                    p1, p2 = persons[pi], persons[pj]
                    ev1 = sorted(by_person[p1], key=lambda e: e.onset_sec)
                    ev2 = sorted(by_person[p2], key=lambda e: e.onset_sec)
                    # Only emit when at least one pair actually falls within the interaction window.
                    pairs = []
                    for a in ev1:
                        a_end = a.offset_sec if a.offset_sec is not None else (a.apex_sec if a.apex_sec is not None else a.onset_sec)
                        for b_ev in ev2:
                            b_end = b_ev.offset_sec if b_ev.offset_sec is not None else (b_ev.apex_sec if b_ev.apex_sec is not None else b_ev.onset_sec)
                            gap = max(0.0, max(a.onset_sec, b_ev.onset_sec) - min(a_end, b_end))
                            overlap = max(0.0, min(a_end, b_end) - max(a.onset_sec, b_ev.onset_sec))
                            if overlap > 0 or gap <= self.window_sec:
                                pairs.append((a, b_ev, overlap, gap, a_end, b_end))
                    if not pairs:
                        continue
                    a0, b0, max_overlap, min_gap, _, _ = max(
                        pairs, key=lambda x: (x[2], -x[3]))
                    all_a = [x[0] for x in pairs]
                    all_b = [x[1] for x in pairs]
                    onset = min(e.onset_sec for e in all_a + all_b)
                    offset = max((e.offset_sec if e.offset_sec is not None else (e.apex_sec or e.onset_sec))
                                 for e in all_a + all_b)
                    apex_vals = [e.apex_sec for e in (a0, b0) if e.apex_sec is not None]
                    apex = max(apex_vals) if apex_vals else onset
                    sample_ids = sorted({e.event_id for e in all_a[:3] + all_b[:3]})
                    key = ("co", p1, p2, bucket_idx)
                    if key in seen:
                        continue
                    seen.add(key)
                    quality_vals = [q for q in ([e.quality_score for e in all_a + all_b]) if q is not None]
                    events.append(AtomicEvent(
                        event_id=f"at_interaction_co_{_slug(p1)}_{_slug(p2)}_{bucket_idx:06d}",
                        person_id="interaction", shot_id=b0.shot_id,
                        modality=self.modality, event_type="interaction_co_occurrence",
                        detector_id=self.detector_id, onset_sec=round(onset, 6),
                        apex_sec=round(apex, 6), offset_sec=round(offset, 6),
                        complete_shape=True, multi_peak=False, truncated_by_occlusion=False,
                        feature_refs=["stage2/atomic_events"],
                        quality_score=min(quality_vals) if quality_vals else 0.0,
                        features={"event_ids": sample_ids,
                                  "event_count_person_1": len(ev1),
                                  "event_count_person_2": len(ev2),
                                  "persons": [p1, p2],
                                  "bucket_sec": round(bucket_idx * self.window_sec, 3),
                                  "overlap_sec": round(max_overlap, 3),
                                  "gap_sec": round(min_gap, 3),
                                  "relation": EdgeRelation.CO_OCCUR.value},
                        metadata={"trigger_version": "2.0", "time_justification":
                                  f"bucket={bucket_idx} window={self.window_sec:.2f}s overlap={max_overlap:.3f}s gap={min_gap:.3f}s",
                                  "aggregated_per_person_pair_bucket": True}).validate())
        # Dialogue question -> later person response candidate (no causal claim).
        questions = [e for e in prior if e.modality == "dialogue" and e.event_type == "dialogue_question"]
        candidates = [e for e in prior if e.modality not in ("dialogue", "interaction") and e.person_id not in ("unknown", "interaction")]
        for q in questions:
            for c in candidates:
                delta_t = c.onset_sec - (q.offset_sec if q.offset_sec is not None else q.onset_sec)
                if 0.0 <= delta_t <= self.response_window_sec:
                    key = ("resp", q.event_id, c.event_id)
                    if key in seen:
                        continue
                    seen.add(key)
                    events.append(AtomicEvent(
                        event_id=f"at_interaction_resp_{len(events)+1:04d}",
                        person_id=c.person_id, shot_id=c.shot_id,
                        modality=self.modality, event_type="interaction_response_candidate",
                        detector_id=self.detector_id, onset_sec=min(q.onset_sec, c.onset_sec),
                        apex_sec=c.apex_sec or c.onset_sec,
                        offset_sec=max(c.offset_sec or c.onset_sec, q.offset_sec or q.onset_sec),
                        complete_shape=True, multi_peak=False, truncated_by_occlusion=False,
                        feature_refs=["stage2/atomic_events"],
                        quality_score=c.quality_score,
                        features={"question_event_id": q.event_id, "response_event_id": c.event_id,
                                  "delay_sec": round(delta_t, 3),
                                  "relation": EdgeRelation.RESPONSE_CANDIDATE.value},
                        metadata={"trigger_version": "2.0",
                                  "note": "temporal candidate only; not a causal claim"}).validate())
        return events


def all_triggers(cfg: dict[str, Any]) -> list[Trigger]:
    return [FaceMotionTrigger(cfg), OpticalFlowTrigger(cfg), HeadMotionTrigger(cfg),
            BodyPoseTrigger(cfg), GestureTrigger(cfg), AudioChangeTrigger(cfg),
            SpeechPauseTrigger(cfg), DialogueTrigger(cfg), InteractionTrigger(cfg)]
