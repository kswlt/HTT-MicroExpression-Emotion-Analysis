#!/usr/bin/env python3
"""Stage 4: aggregate Astra results and events into a timestamp-indexed Markdown report.md."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v6.config import load_yaml
from scripts.v6.report import run_stage4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4: build Markdown review report")
    ap.add_argument("video", help="input video path or video_name with existing events/astra_results")
    ap.add_argument("--config", default=None, help="path to pipeline.yaml")
    ap.add_argument("--output-root", default=None, help="override output root")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    path = run_stage4(args.video, cfg, out_root=args.output_root)
    print(f"[stage4] wrote {path}", flush=True)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
