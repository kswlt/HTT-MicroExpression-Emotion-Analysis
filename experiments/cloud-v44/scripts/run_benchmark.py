#!/usr/bin/env python3
"""Benchmark helper: evaluate prediction/ground-truth JSON or run a synthetic smoke check."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavior_engine.benchmarks import ablation_configs, evaluate_predictions
from behavior_engine.core.config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Behavior Engine V2 benchmark")
    ap.add_argument("--pred", help="predictions JSON")
    ap.add_argument("--gt", help="ground truth JSON")
    ap.add_argument("--ablation", action="store_true", help="list ablation configs")
    args = ap.parse_args(argv)
    if args.ablation:
        cfg = load_config()
        print(json.dumps([{"level": name, "trigger_enabled": {k: v.get("enabled") for k, v in c["triggers"].items() if isinstance(v, dict)},
                           "reasoning": {k: c["reasoning"].get(k) for k in ("local_llm_enabled", "local_vlm_enabled", "codex_review_enabled")}}
                          for name, c in ablation_configs(cfg)], ensure_ascii=False, indent=2))
        return 0
    if args.pred and args.gt:
        pred = json.loads(Path(args.pred).read_text(encoding="utf-8"))
        gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
        print(json.dumps(evaluate_predictions(pred, gt), ensure_ascii=False, indent=2))
        return 0
    # Synthetic smoke check.
    pred = {"duration_sec": 60.0, "atomic_events": [
        {"event_id": "p1", "onset_sec": 9.9, "apex_sec": 10.05, "offset_sec": 10.2},
        {"event_id": "p2", "onset_sec": 20.0, "apex_sec": 20.1, "offset_sec": 20.2}],
        "assessments": [{"label": "candidate", "explanation": "visible brow motion"}]}
    gt = {"duration_sec": 60.0, "atomic_events": [
        {"event_id": "g1", "onset_sec": 10.0, "apex_sec": 10.1, "offset_sec": 10.3}],
        "assessments": [{"label": "candidate", "explanation": "visible brow motion"}],
        "missed_negative_sample_checked": True}
    print(json.dumps(evaluate_predictions(pred, gt), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
