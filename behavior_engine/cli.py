"""Minimal CLI for Behavior Engine V2.0 protocol bootstrap and legacy import."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core.config import config_sha256, ensure_cloud_disabled, load_config
from .adapters.legacy_v6 import import_v6_outputs


def cmd_validate_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_cloud_disabled(cfg)
    print(json.dumps({"ok": True, "config_sha256": config_sha256(cfg),
                      "reasoning": cfg.get("reasoning", {})}, ensure_ascii=False, indent=2))
    return 0


def cmd_import_v6(args: argparse.Namespace) -> int:
    legacy_dir = Path(args.legacy_dir) if args.legacy_dir else (
        Path(args.output_root) / args.video_name
    )
    dest = Path(args.dest) if args.dest else None
    summary = import_v6_outputs(legacy_dir, dest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="behavior_engine.cli")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-config", help="validate V2 config and confirm cloud APIs are disabled")
    p.add_argument("--config", default=None)
    p.set_defaults(func=cmd_validate_config)

    p = sub.add_parser("import-v6", help="convert legacy v6 outputs into V2 protocol artifacts")
    p.add_argument("video_name")
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--legacy-dir", default=None)
    p.add_argument("--dest", default=None)
    p.set_defaults(func=cmd_import_v6)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
