"""V5 analysis -> storyboard -> audio -> render -> validation."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .baseline import build_baseline
from .config import ROOT, load_all, out_dir
from .consistency import run_checks
from .data import V5Data
from .event_ranking import rank_events
from .evidence import write_evidence, write_tables
from .interpretation import build_events
from .smile_analysis import build_smile_events
from .storyboard import attach_copy, build_storyboard
from .temporal import detect_actions, write_temporal_features
from .validation import run_validation


def analyze(cfg):
    # Audio and model audit are independent cached modules; compute them if a clean clone lacks outputs.
    out = out_dir(cfg)
    if not (out / "audio_features.csv").exists() and (ROOT / "scripts/v5/audio_analysis.py").exists():
        print("audio_analysis: missing audio_features.csv, running", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/v5/audio_analysis.py")], check=True, cwd=str(ROOT))
    if not (out / "model_audit.md").exists() and (ROOT / "scripts/v5/model_audit.py").exists():
        print("model_audit: missing report, running", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/v5/model_audit.py")], check=True, cwd=str(ROOT))
    data = V5Data(cfg)
    baseline = build_baseline(data, cfg)
    temporal = detect_actions(data, baseline, cfg)
    write_temporal_features(data, baseline, cfg, temporal)
    smile_events = build_smile_events(data, temporal, baseline, cfg)
    events = build_events(data, temporal, smile_events, baseline, cfg)
    ranking = rank_events(events, smile_events, data, cfg)
    timeline = build_storyboard(data, events, cfg)
    events = attach_copy(events, timeline, cfg)
    tables = write_tables(data, baseline, temporal, cfg, timeline, events)
    evidence = write_evidence(data, temporal, cfg, timeline, events)
    checks = run_checks(data, cfg, baseline, temporal, smile_events, events, timeline, ranking)
    print("analysis", json.dumps({"events": len(events), "frames": timeline["total_frames"], "duration_s": timeline["duration_s"],
                                  "consistency": {k: checks[k] for k in ("passed", "warn", "failed")}}, ensure_ascii=False))
    return {"data": data, "baseline": baseline, "temporal": temporal, "smile_events": smile_events,
            "events": events, "ranking": ranking, "timeline": timeline, "tables": tables, "evidence": evidence, "checks": checks}


def render(cfg):
    from .audio_mix import mix_audio
    from .renderer import Renderer
    timeline = json.loads((out_dir(cfg) / "timeline.json").read_text(encoding="utf-8"))
    audio = mix_audio(timeline, cfg)
    print("audio", json.dumps(audio, ensure_ascii=False))
    r = Renderer(cfg)
    path = r.render()
    return {"audio": audio, "video": path}


def main(argv=None):
    ap = argparse.ArgumentParser(description="V5 Li Yitong test edit")
    ap.add_argument("step", nargs="?", default="all", choices=["analyze", "render", "validate", "all"])
    ap.add_argument("--no-video", action="store_true", help="validation: do not require rendered video")
    ap.add_argument("--legacy",action="store_true",help="reproduce archived V5 only")
    a = ap.parse_args(argv)
    if not a.legacy:
        from .cut51 import run
        from .portrait import config
        from .check51 import verify
        if a.step in ("analyze","all"):
            from .hse54 import run as infer_hse
            infer_hse()
            run(False)
        if a.step in ("validate","all"): verify()
        if a.step in ("render","all") and not a.no_video: render(config())
        if a.step in ("validate","all"):
            from .verify51 import verify_edit
            verify_edit(not a.no_video)
        return 0
    cfg = load_all()
    cfg["legacy_bridge"] = True # archived edit only
    if a.step in ("analyze", "all"):
        analyze(cfg)
    if a.step in ("render", "all"):
        render(cfg)
    if a.step in ("validate", "all"):
        rep = run_validation(cfg, require_video=not a.no_video)
        print("validation", json.dumps(rep["summary"], ensure_ascii=False))
        for c in rep["checks"]:
            if c["status"] != "pass":
                print(c["status"], c["id"], c["evidence"])
        if rep["summary"]["fail"]:
            sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
