#!/usr/bin/env python3
"""Compare semantic JSONL outputs from two Huang runs, ignoring provenance hashes."""
import argparse
import json
from pathlib import Path


FILES = (
    "face/observations.jsonl", "body/pose.jsonl", "body/hands.jsonl",
    "macro/predictions.jsonl", "motion/flow.jsonl", "peers/context.jsonl",
    "audio/frames.jsonl", "audio/speech_intervals.jsonl", "audio/transcript.jsonl",
    "stage1/features.jsonl", "stage2/atomic_events.jsonl", "stage2/clusters.jsonl",
    "stage3/assessments.jsonl", "stage3/edges.jsonl",
)


def normalize(value):
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items() if k != "version"}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


def read_rows(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def compare(left, right):
    left, right = Path(left), Path(right)
    reports = {}
    for rel in FILES:
        a, b = read_rows(left / rel), read_rows(right / rel)
        na, nb = normalize(a), normalize(b)
        diff = []
        if len(na) == len(nb):
            for i, (ra, rb) in enumerate(zip(na, nb)):
                if ra != rb:
                    diff.append(i)
                    if len(diff) >= 10:
                        break
        reports[rel] = {"left_rows": len(a), "right_rows": len(b),
                        "equal_ignoring_version": na == nb,
                        "first_differing_row_indices": diff}
    return {"scope": "semantic replay comparison; ignores per-run version hashes and is not accuracy validation",
            "left": str(left), "right": str(right), "files": reports,
            "all_equal_ignoring_version": all(v["equal_ignoring_version"] for v in reports.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = compare(a.left, a.right)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"all_equal_ignoring_version": result["all_equal_ignoring_version"],
                      "files": result["files"]}, ensure_ascii=False, indent=2))
    if not result["all_equal_ignoring_version"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
