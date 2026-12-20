"""Audit pose-quality gate effects against an immutable V3 feature run."""
import argparse
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def event_signature(event):
    return (event["id"], event["person_id"], event["metric"], event["onset"],
            event["apex"], event["offset"], event["onset_sec"], event["apex_sec"],
            event["offset_sec"], event["role"])


def compare(old_root, new_root):
    old_root, new_root = Path(old_root), Path(new_root)
    old_pose = {r["frame"]: r for r in rows(old_root / "body/pose.jsonl")}
    new_pose = {r["frame"]: r for r in rows(new_root / "body/pose.jsonl")}
    old_features = {r["frame"]: r for r in rows(old_root / "stage1/features.jsonl")}
    new_features = {r["frame"]: r for r in rows(new_root / "stage1/features.jsonl")}
    old_events = rows(old_root / "stage2/atomic_events.jsonl")
    new_events = rows(new_root / "stage2/atomic_events.jsonl")
    if old_pose.keys() != new_pose.keys() or old_features.keys() != new_features.keys():
        raise ValueError("frame coverage changed")
    flags = [r for r in new_pose.values() if r.get("pose_quality_flags")]
    null_counts = {}
    affected = []
    for frame, after in new_pose.items():
        before = old_pose[frame]
        for side in ("left", "right"):
            key = f"{side}_elbow"
            old_value = before.get("pose", {}).get(key)
            new_value = after.get("pose", {}).get(key)
            flag = f"{key}_implausible_2d_angle"
            if old_value is not None:
                null_counts.setdefault(side, {"old_valid": 0, "new_valid": 0, "gated": 0})["old_valid"] += 1
            if new_value is not None:
                null_counts.setdefault(side, {"old_valid": 0, "new_valid": 0, "gated": 0})["new_valid"] += 1
            if flag in after.get("pose_quality_flags", []):
                if old_value is None or new_value is not None:
                    raise ValueError(f"bad gate state at frame {frame}")
                null_counts[side]["gated"] += 1
                affected.append({"frame": frame, "pts": after["pts"], "side": side,
                                 "old_angle_deg": old_value, "new_value": new_value,
                                 "flag": flag})
    preserved = ("valid", "hand_speed", "hands", "voice", "speaker", "person_speech")
    for frame in old_features:
        for field in preserved:
            if old_features[frame].get(field) != new_features[frame].get(field):
                raise ValueError(f"unintended Stage1 field change: frame {frame} {field}")
    if [event_signature(e) for e in old_events] != [event_signature(e) for e in new_events]:
        raise ValueError("event IDs, time boundaries or roles changed")
    return {
        "scope": "2D elbow angle quality gate; not a behavior accuracy benchmark",
        "frames": len(old_features), "events_old": len(old_events), "events_new": len(new_events),
        "event_ids_boundaries_roles_unchanged": True,
        "identity_and_speech_tags_unchanged": True,
        "face_valid_frame_count_old": sum(r["valid"] for r in old_features.values()),
        "face_valid_frame_count_new": sum(r["valid"] for r in new_features.values()),
        "hand_speed_sample_count_old": sum(r["hand_speed"] is not None for r in old_features.values()),
        "hand_speed_sample_count_new": sum(r["hand_speed"] is not None for r in new_features.values()),
        "elbow_angle_coverage": null_counts,
        "gate_flag_frames": len(flags), "gated_examples": affected,
        "accuracy_status": "unverified: no frame-level human ground truth",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = compare(args.baseline, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
