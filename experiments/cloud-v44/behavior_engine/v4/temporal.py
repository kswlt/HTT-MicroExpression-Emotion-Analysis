"""V4 evidence candidates from measured, person-aligned observations.

These are observable movement candidates, not FACS labels or mental states.
Thresholds are configurable screening defaults, not a trained classifier.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Signal:
    kind: str
    fields: tuple[str, ...]
    enter: float
    exit: float
    min_s: float
    max_s: float
    gate: str = "face"
    absolute: bool = False


DEFAULT_SIGNALS = (
    Signal("brief_eye_closure", ("raw_bs_eyeBlinkLeft", "raw_bs_eyeBlinkRight"), .45, .24, .04, .42),
    Signal("sustained_eye_closure", ("raw_bs_eyeBlinkLeft", "raw_bs_eyeBlinkRight"), .45, .24, .43, 4),
    Signal("mouth_corner_raise", ("raw_bs_mouthSmileLeft", "raw_bs_mouthSmileRight"), .36, .19, .12, 12),
    Signal("lip_press_candidate", ("raw_bs_mouthPressLeft", "raw_bs_mouthPressRight"), .40, .22, .12, 5),
    Signal("head_yaw_excursion", ("raw_face_yaw",), 18, 12, .08, 10, absolute=True),
    Signal("torso_lateral_lean_candidate", ("raw_pose_torso_lean_deg",), 10, 7, .12, 10, "pose", True),
    Signal("projected_wrist_spread_candidate", ("raw_pose_arm_span_ratio",), 1.7, 1.45, .12, 10, "pose"),
)


def number(x):
    return float(x) if type(x) in (int, float) and math.isfinite(x) else None


def _person_speech(row):
    val = row.get("raw_person_speech_mask")
    if type(val) in (int, bool) and val in (0, 1):
        return "speaking" if val else "not_speaking"
    return "unknown"


def _read(row, signal, min_quality):
    if row.get("observation_status", "detected") not in {"detected", "reacquired"}:
        return None
    if signal.gate == "face":
        if row.get("raw_face_valid") != 1 or row.get("raw_face_occluded") == 1:
            return None
        quality = number(row.get("raw_face_quality_score"))
    else:
        quality = number(row.get("raw_pose_quality"))
    if quality is None or quality < min_quality:
        return None
    vals = [number(row.get(name)) for name in signal.fields]
    if any(v is None for v in vals):
        return None
    # Bilateral eye/mouth cues must pass on both sides. Missing is never zero.
    if signal.fields[0].startswith("raw_bs_") and not all(0 <= v <= 1 for v in vals):
        return None
    v = min(vals)
    return abs(v) if signal.absolute else v


def analyze(rows, *, signals=DEFAULT_SIGNALS, min_quality=.55, max_gap_s=.13, max_head_deg_s=95):
    groups = defaultdict(list)
    rejected = 0
    for row in rows:
        pid, shot, frame = row.get("person_id"), row.get("shot_id"), row.get("frame_index")
        ts = number(row.get("pts_sec"))
        if not isinstance(pid, str) or not pid or type(shot) is not int or type(frame) is not int or frame < 0 or ts is None or ts < 0:
            rejected += 1
            continue
        groups[(pid, shot)].append((ts, frame, row))
    events = []
    rankings = defaultdict(int)
    for (pid, shot), track in sorted(groups.items()):
        track.sort(key=lambda entry: (entry[0], entry[1]))
        for sig in signals:
            segment = []
            previous = None

            def close(right_censored):
                if not segment:
                    return
                start, last = segment[0], segment[-1]
                duration = last[0] - start[0]
                if sig.min_s - 1e-6 <= duration <= sig.max_s + 1e-6:
                    peak = max(segment, key=lambda pair: pair[2])
                    speech = sorted({_person_speech(v[3]) for v in segment})
                    events.append({
                        "actor_id": pid, "shot_id": shot, "kind": sig.kind,
                        "start_s": start[0], "peak_s": peak[0], "end_s": last[0],
                        "observed_duration_s": round(duration, 6),
                        "source_frames": [start[1], peak[1], last[1]],
                        "peak_observation": peak[2], "source_fields": list(sig.fields),
                        "person_speech_states": speech, "right_censored": right_censored,
                        "status": "observable_candidate",
                        "possible_speech_confound": sig.kind == "lip_press_candidate" and speech != ["not_speaking"],
                    })
                segment.clear()

            for ts, frame, row in track:
                v = _read(row, sig, min_quality)
                if previous is not None:
                    dt = ts - previous[0]
                    if dt <= 0 or dt > max_gap_s or frame <= previous[1]:
                        close(True)
                    elif sig.gate == "face" and sig.kind != "head_yaw_excursion":
                        a = number(row.get("raw_face_yaw"))
                        b = number(previous[2].get("raw_face_yaw"))
                        if a is not None and b is not None and abs(a-b)/dt > max_head_deg_s:
                            v = None
                            rankings["head_motion_filtered_signal_frames"] += 1
                if v is None:
                    close(True)
                elif len(segment) and v <= sig.exit:
                    close(False)
                elif len(segment) or v >= sig.enter:
                    segment.append((ts, frame, v, row))
                previous = (ts, frame, row)
            close(True)
    events.sort(key=lambda e: (e["start_s"], e["actor_id"], e["kind"]))
    for i, e in enumerate(events, 1):
        e["event_id"] = f"v4_obs_{i:06d}"
    return events, {"tracks": len(groups), "rejected_rows": rejected, **rankings}


def temporal_links(events, *, max_delay_s=1.0, max_links=10000):
    """Create time relations only; never infer contact, targets or causality."""
    from collections import deque
    active = deque()
    links = []
    for cur in sorted(events, key=lambda e: e["start_s"]):
        active = deque(p for p in active if cur["start_s"] - p["end_s"] <= max_delay_s)
        for prev in active:
            if prev["actor_id"] == cur["actor_id"] or prev["shot_id"] != cur["shot_id"]:
                continue
            gap = cur["start_s"] - prev["end_s"]
            links.append({
                "participant_ids": [prev["actor_id"], cur["actor_id"]],
                "related_event_ids": [prev["event_id"], cur["event_id"]],
                "relation": "overlap" if gap < 0 else "later_start",
                "interval_s": [min(prev["start_s"], cur["start_s"]), max(prev["end_s"], cur["end_s"])],
                "gap_s": round(gap, 6), "status": "temporal_association_only",
                "uncertainty": "No target attribution, contact or causal inference.",
            })
            if len(links) >= max_links:
                return links, True
        active.append(cur)
    return links, False
