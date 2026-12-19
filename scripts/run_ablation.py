#!/usr/bin/env python3
"""Run ablation levels on a local video and save per-level summaries under outputs/<video>/v2/ablation/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavior_engine.benchmarks import ablation_configs, summarize_negative_sampling
from behavior_engine.core.config import load_config
from behavior_engine.core.io import write_json
from behavior_engine.pipeline_runner import run_pipeline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Behavior Engine V2 ablation runner")
    ap.add_argument("video")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--levels", default="", help="comma separated subset of ablation levels")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    base = load_config(args.config)
    levels = [x.strip() for x in args.levels.split(",") if x.strip()] or None
    results = []
    for name, cfg in ablation_configs(base):
        if levels and name not in levels:
            continue
        out_root = Path(args.output_root) / "_ablation" / name
        r = run_pipeline(args.video, cfg, output_root=out_root, force=True)
        entry = {"level": name, "ok": r.get("ok"), "error": r.get("error"),
                 "elapsed_sec": r.get("elapsed_sec"), "output_root": str(out_root),
                 "routes": (r.get("stages", {}).get("stage3", {}).get("manifest", {})
                            .get("metadata", {}).get("routes"))}
        if r.get("timeline"):
            tl = json.loads(Path(r["timeline"]).read_text(encoding="utf-8"))
            entry["counts"] = {"clusters": len(tl.get("event_clusters", [])),
                               "atomic_events": len(tl.get("atomic_events", []))}
            entry["negative_sampling"] = summarize_negative_sampling(tl)
        results.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    out = Path(args.output_root) / "_ablation" / "ablation_summary.json"
    write_json(out, {"video": str(Path(args.video).resolve()), "levels": results})
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
