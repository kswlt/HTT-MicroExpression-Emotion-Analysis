#!/usr/bin/env python3
"""Run targeted body pose / hand gesture extraction for the focused person."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavior_engine.core.config import load_config
from behavior_engine.stage1.pose.target_body import extract_target_body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Targeted body/hand extraction")
    ap.add_argument("video")
    ap.add_argument("--config", default=None)
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    manifest = extract_target_body(args.video, cfg, output_root=args.output_root,
                                   config_path=args.config, force=args.force)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
