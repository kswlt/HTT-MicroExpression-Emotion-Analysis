"""Compare V3 Stage2 atomic identity/boundaries and role semantics (not accuracy)."""
import argparse
import json
from collections import Counter
from pathlib import Path


def load(path):
    return {row["id"]: row for row in (json.loads(line) for line in Path(path).open())}


def compare(baseline, candidate):
    old, new = load(baseline), load(candidate)
    if old.keys() != new.keys():
        raise ValueError("atomic event IDs changed")
    allowed = {"role"}
    changed = []
    for event_id, before in old.items():
        after = new[event_id]
        for key in before.keys() | after.keys():
            if before.get(key) != after.get(key):
                if key not in allowed or before.get("metric") not in {"left_proximity", "right_proximity"}:
                    raise ValueError(f"unexpected field change: {event_id} {key}")
                changed.append({"id": event_id, "metric": before["metric"],
                                "old_role": before["role"], "new_role": after["role"],
                                "onset_sec": after["onset_sec"], "apex_sec": after["apex_sec"],
                                "offset_sec": after["offset_sec"], "complete": after["complete"]})
    for item in changed:
        if item["old_role"] != "candidate" or item["new_role"] != "context":
            raise ValueError(f"unexpected role transition: {item}")
    return {
        "scope": "Stage2 semantic role audit; not an accuracy benchmark",
        "event_count_baseline": len(old), "event_count_candidate": len(new),
        "event_ids_identical": True, "onset_apex_offset_identical": True,
        "role_counts_baseline": dict(Counter(row["role"] for row in old.values())),
        "role_counts_candidate": dict(Counter(row["role"] for row in new.values())),
        "changed_roles_only": changed,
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
