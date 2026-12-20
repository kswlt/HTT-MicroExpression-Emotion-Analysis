"""Kinematic episode detection, not neural action classification or intent inference."""

import math
import statistics
from collections import Counter, defaultdict


def _num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _truth(x):
    return x is True or str(x).lower() in {"1", "1.0", "true"}


def _point(points, key):
    p = points.get(key) or ()
    if len(p) < 4:
        return None
    x, y, q = map(_num, (p[0], p[1], p[3]))
    return (x, y) if x is not None and y is not None and q is not None and q >= .60 else None


def _wrist(row, side):
    p = row.get("keypoints") or {}
    left, right, wrist, elbow = (_point(p, name) for name in
        ("left_shoulder", "right_shoulder", side + "_wrist", side + "_elbow"))
    if not all(x is not None for x in (left, right, wrist, elbow)):
        return None
    scale = math.dist(left, right)
    if scale < 24:
        return None
    shoulder = left if side == "left" else right
    # Project into the torso's up axis rather than the camera's vertical axis.
    ux, uy = (right[1] - left[1]) / scale, (left[0] - right[0]) / scale
    if abs(uy) < .65 or math.dist(wrist, shoulder) > 2 * scale:
        return None
    # Require plausible adjoining upper-arm and forearm lengths; coincident or
    # transposed pose points otherwise pass the wrist-to-shoulder range gate.
    for a, b in ((shoulder, elbow), (elbow, wrist)):
        if not .12 <= math.dist(a, b)/scale <= 1.65:
            return None
    if uy > 0:
        ux, uy = -ux, -uy
    return ((wrist[0]-shoulder[0])*ux + (wrist[1]-shoulder[1])*uy)/scale


def _head(row, axis):
    if row.get("observation_status", "detected") not in {"detected", "reacquired"}:
        return None
    def val(field):
        return _num(row.get("raw_face_" + field))
    value, quality, size, other, roll = (val(n) for n in (
        axis, "quality_score", "px", "yaw" if axis == "pitch" else "pitch", "roll"))
    if (not _truth(row.get("raw_face_valid")) or _truth(row.get("raw_face_occluded"))
            or None in (value, quality, size, other, roll)):
        return None
    if quality < .60 or size < 48 or abs(other) > 25 or abs(roll) > 25 or abs(value) > 55:
        return None
    return value


def _episodes(samples, *, start_delta, peak_delta, end_delta, name, evidence, direction):
    """Require a stable reference, a sustained departure and a sustained return."""
    pre, active, output = [], [], []
    reference = None
    returning = []
    for t, frame, value in samples:
        if reference is None:
            pre = [p for p in pre if t-p[0] <= .32]
            if len(pre) >= 2 and t-pre[0][0] >= .12:
                base = statistics.median(p[2] for p in pre)
                if (max(p[2] for p in pre)-min(p[2] for p in pre) <= end_delta
                        and direction*(value-base) >= start_delta):
                    reference = base
                    active = [(t, frame, value)]
            pre.append((t, frame, value))
            continue
        delta = direction*(value-reference)
        active.append((t, frame, value))
        if t-active[0][0] > 1.65 or delta < -end_delta:
            pre, active, returning, reference = [(t, frame, value)], [], [], None
            continue
        if abs(value-reference) <= end_delta:
            returning.append((t, frame, value))
        else:
            returning.clear()
        if len(returning) < 2 or t-returning[0][0] < .05:
            continue
        start, end = active[0], returning[0]
        excursion = [p for p in active if p[0] < end[0]]
        peak = max(excursion, key=lambda p: direction*(p[2]-reference))
        highest = direction*(peak[2]-reference)
        if (highest >= peak_delta and len(excursion) >= 3 and .16 <= end[0]-start[0]
                and sum(direction*(p[2]-reference) >= start_delta for p in excursion) >= 3):
            output.append({"kind": name, "start_s": start[0],
                           "peak_s": peak[0], "end_s": end[0],
                           "source_frames": [start[1], peak[1], end[1]],
                           "source_fields": evidence, "source": "temporal_kinematics",
                           "reference": round(reference, 3), "peak_observation": round(highest, 3),
                           "observed_samples": len(excursion), "status": "observable_candidate",
                           "observed_duration_s": round(end[0]-start[0], 6), "right_censored": False})
        pre, active, returning, reference = list(returning), [], [], None
    return output


def semantic_events(face_rows, pose_rows):
    """Return episodes plus counts; valid observed samples are never imputed across gaps."""
    controls = Counter()
    events = []
    features = [
        (face_rows, "head_pitch_return_candidate", lambda r: _head(r, "pitch"),
         5., 10., 3., ["raw_face_pitch", "raw_face_quality_score"], (1, -1)),
        (face_rows, "head_turn_return_candidate", lambda r: _head(r, "yaw"),
         6., 13., 4., ["raw_face_yaw", "raw_face_quality_score"], (1, -1)),
    ]
    for side in ("left", "right"):
        features.append((pose_rows, side + "_arm_raise_return_candidate", lambda r, s=side: _wrist(r, s),
                         .18, .35, .12, [side+"_wrist", side+"_elbow", "left_shoulder", "right_shoulder"], (1,)))
    for rows, name, getter, begin, peak, end, evidence, directions in features:
        groups = defaultdict(list)
        for row in rows:
            t = _num(row.get("pts_sec"))
            frame = _num(row.get("frame_index"))
            person, shot = row.get("person_id"), row.get("shot_id")
            if (t is None or t < 0 or frame is None or frame < 0 or not frame.is_integer()
                    or not isinstance(person, str) or not person or person == "unknown" or shot is None):
                continue
            groups[(person, shot)].append((t, int(frame), getter(row)))
        for (person, shot), entries in groups.items():
            good = []
            last_t, last_frame = float("-inf"), -1
            for t, frame, value in sorted(entries, key=lambda r: (r[0], r[1])) + [(math.inf, -1, None)]:
                if value is None or not (0 < t-last_t <= .17 and frame > last_frame):
                    for direction in directions:
                        for event in _episodes(good, start_delta=begin, peak_delta=peak, end_delta=end,
                                               name=name, evidence=evidence, direction=direction):
                            event.update(actor_id=person, shot_id=shot, direction=direction)
                            events.append(event)
                    good = []
                if value is not None:
                    good.append((t, frame, value))
                    controls[name+"_valid"] += 1
                elif frame >= 0:
                    controls[name+"_rejected"] += 1
                last_t, last_frame = t, frame
    events.sort(key=lambda e: (e["start_s"], str(e["actor_id"]), e["kind"]))
    return events, dict(controls)
