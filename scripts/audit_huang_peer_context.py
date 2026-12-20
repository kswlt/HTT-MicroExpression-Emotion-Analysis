#!/usr/bin/env python3
"""Summarize sparse non-target face coverage without inventing peer identities."""
import argparse
import json
from pathlib import Path


def audit(path, start, end, output):
    rows = [json.loads(line) for line in Path(path).open() if line.strip()]
    selected = [r for r in rows if start <= r["pts"] <= end]
    if not selected:
        raise ValueError("no peer samples in requested interval")
    counts = [len(r.get("others") or []) for r in selected]
    result = {
        "scope": "per-frame non-target face detection coverage; no cross-frame identity or speaker inference",
        "input": str(path),
        "source_time_interval": [start, end],
        "sample_count": len(selected),
        "sample_step_seconds_median": sorted(
            b["pts"] - a["pts"] for a, b in zip(selected, selected[1:])
        )[len(selected[1:]) // 2] if len(selected) > 1 else None,
        "frames_with_at_least_one_peer": sum(c >= 1 for c in counts),
        "frames_with_two_or_more_peers": sum(c >= 2 for c in counts),
        "peer_count_histogram": {str(c): counts.count(c) for c in sorted(set(counts))},
        "samples": [
            {
                "pts": r["pts"],
                "peer_boxes_left_to_right": [
                    {"box": p["box"], "lip_gap": p.get("lip_gap")}
                    for p in sorted(r.get("others") or [], key=lambda p: p["box"][0])
                ],
            }
            for r in selected
        ],
        "interpretation": "These are independent per-frame detections sorted by x position, not stable person IDs. Missing faces and sparse sampling prevent continuous multi-person active-speaker verification.",
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("peers_jsonl")
    parser.add_argument("start", type=float)
    parser.add_argument("end", type=float)
    parser.add_argument("output")
    args = parser.parse_args()
    result = audit(args.peers_jsonl, args.start, args.end, args.output)
    print(json.dumps({k: result[k] for k in (
        "source_time_interval", "sample_count", "frames_with_at_least_one_peer",
        "frames_with_two_or_more_peers", "peer_count_histogram",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
