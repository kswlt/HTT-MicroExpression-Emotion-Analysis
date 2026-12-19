#!/usr/bin/env python3
"""Stage 3: reason over evidence packages with GPT-6.3 Astra (standard or Batch API).

Reads outputs/<video_name>/events/event_*.json and writes:
  outputs/<video_name>/astra_results/result_*.json
  outputs/<video_name>/astra_results/requests_batch_*.jsonl (Batch mode)
  outputs/<video_name>/astra_results/batch_*.json (Batch mode)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v6.astra import run_stage3
from scripts.v6.config import load_yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3: GPT-6.3 Astra event reasoning")
    ap.add_argument("video", help="input video path or video_name with existing events/")
    ap.add_argument("--config", default=None, help="path to pipeline.yaml")
    ap.add_argument("--output-root", default=None, help="override output root")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--batch", action="store_true", help="force Batch API")
    mode.add_argument("--standard", action="store_true", help="force standard API")
    ap.add_argument("--dry-run", action="store_true", help="offline: write request manifest and placeholder results")
    ap.add_argument("--force", action="store_true", help="overwrite existing result_*.json")
    ap.add_argument("--skip-existing", action="store_true", help="skip events that already have result_*.json")
    ap.add_argument("--no-wait", action="store_true", help="Batch only: submit and return without polling")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    use_batch = True if args.batch else (False if args.standard else None)
    results = run_stage3(
        args.video, cfg, out_root=args.output_root, use_batch=use_batch,
        dry_run=args.dry_run, force=args.force, skip_existing=args.skip_existing,
        wait=not args.no_wait,
    )
    ok = sum(1 for r in results if r.get("status") in ("ok", "dry_run"))
    err = sum(1 for r in results if r.get("status") not in ("ok", "dry_run"))
    print(f"[stage3] results written: ok={ok}, non-ok={err}", flush=True)
    return 0 if err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
