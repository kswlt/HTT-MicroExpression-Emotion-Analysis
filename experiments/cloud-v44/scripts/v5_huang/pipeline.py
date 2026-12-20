"""V5 Huang pipeline: analyze -> (audio) -> evidence/consistency -> render -> validate."""
import argparse
import json
import subprocess
import sys

from .config import ROOT, load_all, out_dir
from .data import HuangData
from .baseline import build_baseline
from .temporal import detect_actions, write_temporal_features
from .storyboard import build_storyboard
from .analysis import build_smile_events, build_events
from .evidence import write_tables, write_evidence
from .checks import run_consistency, run_validation


def analyze(cfg):
    out = out_dir(cfg)
    data = HuangData(cfg)
    baseline = build_baseline(data, cfg)
    temporal = detect_actions(data, baseline, cfg)
    write_temporal_features(data, baseline, cfg, temporal)
    timeline = build_storyboard(cfg)
    if not (out / "audio_features.csv").exists() or not (out / "dialogue_alignment.json").exists():
        print("audio: missing, running", flush=True)
        subprocess.run([sys.executable, "-m", "scripts.v5_huang.audio_analysis"], check=True, cwd=str(ROOT))
    audio_summary = json.loads((out / "audio_summary.json").read_text(encoding="utf-8"))
    smiles = build_smile_events(data, temporal, baseline, cfg)
    events = build_events(data, temporal, smiles, baseline, cfg, audio_summary=audio_summary)
    write_tables(data, cfg)
    write_evidence(data, cfg, timeline, events)
    checks = run_consistency(cfg, data, timeline, events, smiles, baseline)
    print("analysis", json.dumps({"events": len(events), "frames": timeline["total_frames"], "duration_s": timeline["duration_s"],
                                  "smiles": len(smiles), "consistency": {k: checks[k] for k in ("passed", "warn", "failed")}}, ensure_ascii=False))
    return {"data": data, "baseline": baseline, "temporal": temporal, "timeline": timeline, "smiles": smiles, "events": events, "checks": checks}


def render(cfg):
    from .renderer import Renderer
    r = Renderer(cfg)
    path = r.render()
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="V5 Huang Tingting short rework")
    ap.add_argument("step", nargs="?", default="all", choices=["analyze", "render", "validate", "all"])
    a = ap.parse_args(argv)
    cfg = load_all()
    if a.step in ("analyze", "all"):
        analyze(cfg)
    if a.step in ("render", "all"):
        render(cfg)
    if a.step in ("validate", "all"):
        rep = run_validation(cfg)
        print("validation", json.dumps(rep["summary"], ensure_ascii=False))
        for c in rep["checks"]:
            if c["status"] != "pass":
                print(c["status"], c["id"], c["evidence"])
        if rep["summary"]["fail"]:
            sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

