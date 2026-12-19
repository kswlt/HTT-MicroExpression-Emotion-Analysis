#!/usr/bin/env python3
"""Stage 2: trigger Onset-Apex-Offset spikes on unsmoothed delta/vel and pack evidence clips.

Reads outputs/<video_name>/stage1/frame_metrics.csv and writes:
  outputs/<video_name>/events/clip_XXX.mp4
  outputs/<video_name>/events/oao_strip_XXX.jpg
  outputs/<video_name>/events/event_XXX.json
  outputs/<video_name>/events/events_index.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v6.config import load_yaml, output_dir, read_json, stage_dir, write_json
from scripts.v6.events import detect_spikes, group_events
from scripts.v6.features import read_frame_metrics_csv
from scripts.v6.media import clip_video, make_oao_strip


def _bboxes_from_data(data: dict) -> dict[int, tuple[float, float, float, float] | None]:
    n = data["n"]
    out: dict[int, tuple[float, float, float, float] | None] = {}
    keys = ["face_bbox_x0", "face_bbox_y0", "face_bbox_x1", "face_bbox_y1"]
    if not all(k in data for k in keys):
        return out
    vals = [data[k] for k in keys]
    for i in range(n):
        t = tuple(float(v[i]) for v in vals)
        out[i] = t if all(np.isfinite(x) for x in t) else None
    return out


def run_stage2(video_or_name: str | Path, cfg: dict | None = None, *,
               config_path: str | Path | None = None,
               out_root: str | Path | None = None) -> Path:
    if cfg is None:
        cfg = load_yaml(config_path)
    p = Path(video_or_name)
    video_name = p.stem if p.is_file() else p.name
    out = output_dir(cfg, video_name, out_root)
    s1 = out / "stage1"
    manifest_path = s1 / "manifest.json"
    metrics_path = s1 / "frame_metrics.csv"
    if not metrics_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"stage1 outputs missing under {s1}; run stage1_cv_extract.py first")
    manifest = read_json(manifest_path)
    fps = float(manifest["fps"])
    source = Path(manifest["source_path"])
    if not source.is_file():
        raise FileNotFoundError(f"source video missing: {source}")

    data = read_frame_metrics_csv(metrics_path)
    data["shot_id"] = data["shot_id"].astype(int)
    data["valid"] = data["valid"] > 0
    data["speech_mask"] = data["speech_mask"] > 0
    n = data["n"]
    if n == 0:
        raise RuntimeError("frame_metrics.csv is empty")

    spikes = detect_spikes(data, cfg, fps)
    events = group_events(spikes, data, cfg, fps)
    ev_dir = stage_dir(out, "events")
    # Clean old generated evidence files to avoid stale events from a previous scan.
    for old in list(ev_dir.glob("event_*.json")) + list(ev_dir.glob("clip_*.mp4")) + list(ev_dir.glob("oao_strip_*.jpg")):
        try:
            old.unlink()
        except OSError:
            pass

    bboxes = _bboxes_from_data(data)
    time_sec = np.asarray(data["time_sec"], dtype=float)
    index_entries = []
    for ev in events:
        idx = int(ev["index"])
        core_start = int(ev["_core_start_frame"])
        core_end = int(ev["_core_end_frame"])
        apex = int(ev["_apex_frame"])
        clip_start_f = int(ev["_clip_start_frame"])
        clip_end_f = int(ev["_clip_end_frame"])
        clip_start_s = clip_start_f / fps
        clip_dur_s = (clip_end_f - clip_start_f) / fps
        clip_name = f"clip_{idx:03d}.mp4"
        strip_name = f"oao_strip_{idx:03d}.jpg"
        event_name = f"event_{idx:03d}.json"
        clip_video(source, clip_start_s, clip_dur_s, ev_dir / clip_name)
        frames = {"onset": core_start, "apex": apex, "offset": core_end}
        times = {"onset": float(time_sec[core_start]), "apex": float(time_sec[apex]),
                 "offset": float(time_sec[core_end])}
        make_oao_strip(source, frames, bboxes, times, ev_dir / strip_name)

        clean = {k: v for k, v in ev.items() if not str(k).startswith("_")}
        clean["files"] = {
            "clip": f"events/{clip_name}",
            "oao_strip": f"events/{strip_name}",
            "event": f"events/{event_name}",
        }
        clean["source_video"] = str(source)
        clean["fps"] = fps
        write_json(ev_dir / event_name, clean)
        index_entries.append({
            "event_id": clean["event_id"],
            "shot_id": clean["shot_id"],
            "time_range_sec": clean["time_range_sec"],
            "apex_time_sec": clean["apex_time_sec"],
            "duration_ms": clean["duration_ms"],
            "is_speaking_at_apex": clean["is_speaking_at_apex"],
            "mismatch_flag": clean["mismatch_flag"],
            "macro_top1": clean["macro_context_hsemotion"].get("top1"),
            "face_quality_score": clean["face_quality_score"],
            "event_score": clean["event_score"],
            "file": f"events/{event_name}",
            "clip": f"events/{clip_name}",
            "oao_strip": f"events/{strip_name}",
        })

    write_json(ev_dir / "events_index.json", {
        "video_name": video_name,
        "fps": fps,
        "n_frames": n,
        "spikes_detected": len(spikes),
        "events_count": len(index_entries),
        "events": index_entries,
    })
    print(f"[stage2] wrote {len(index_entries)} events under {ev_dir} "
          f"(spikes={len(spikes)})", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2: trigger OAO spikes and pack evidence")
    ap.add_argument("video", help="input video path or video_name with existing stage1 outputs")
    ap.add_argument("--config", default=None, help="path to pipeline.yaml")
    ap.add_argument("--output-root", default=None, help="override output root")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    out = run_stage2(args.video, cfg, config_path=args.config, out_root=args.output_root)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
