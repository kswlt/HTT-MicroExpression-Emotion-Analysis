"""Stage4 timeline/observations/assessments/rejected_events JSON builders."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...core.io import read_json, read_jsonl, write_json


def _load_jsonl(path: Path) -> list[Any]:
    return read_jsonl(path) if path.is_file() else []


def _sample_curve(rows: list[dict[str, Any]], keys: list[str], max_points: int = 400) -> dict[str, Any]:
    if not rows:
        return {"times": [], "series": {}}
    by_frame: dict[int, dict[str, Any]] = {}
    for r in rows:
        fi = int(r.get("frame_index", 0))
        if fi not in by_frame or str(r.get("person_id")) == "unknown":
            by_frame[fi] = r
    ordered = [by_frame[k] for k in sorted(by_frame)]
    step = max(1, math.ceil(len(ordered) / max_points))
    sampled = ordered[::step]
    times = [round(float(r.get("pts_sec", 0.0)), 4) for r in sampled]
    series = {}
    for k in keys:
        vals = []
        for r in sampled:
            v = r.get(k)
            if v is None:
                vals.append(None)
            else:
                try:
                    f = float(v)
                    vals.append(round(f, 5) if math.isfinite(f) else None)
                except (TypeError, ValueError):
                    vals.append(None)
        if any(v is not None for v in vals):
            series[k] = vals
    return {"times": times, "series": series, "sampled_step": step, "total_frames": len(ordered)}


def build_timeline_artifacts(v2_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    s1, s2, s3, s4 = (v2_root / "stage1", v2_root / "stage2", v2_root / "stage3", v2_root / "stage4")
    s4.mkdir(parents=True, exist_ok=True)
    video_meta = read_json(s1 / "video_meta.json") if (s1 / "video_meta.json").is_file() else {}
    shots = read_json(s1 / "shots.json") if (s1 / "shots.json").is_file() else []
    tracks = _load_jsonl(s1 / "person_tracks.jsonl")
    transcript = _load_jsonl(s1 / "transcript.jsonl")
    rows = []
    for p in (s1 / "frame_features.jsonl", s1 / "frame_features.parquet"):
        if p.is_file():
            if p.suffix == ".parquet":
                try:
                    import pyarrow.parquet as pq
                    rows = pq.read_table(p).to_pylist()
                except Exception:
                    continue
            else:
                rows = read_jsonl(p)
            break
    atomic = _load_jsonl(s2 / "atomic_events.jsonl")
    clusters = _load_jsonl(s2 / "event_clusters.jsonl")
    packs = _load_jsonl(s2 / "evidence_packs.jsonl")
    contexts = _load_jsonl(s2 / "context_bundles.jsonl")
    graph = read_json(s2 / "temporal_event_graph.json") if (s2 / "temporal_event_graph.json").is_file() else None
    outputs = _load_jsonl(s3 / "reasoner_outputs.jsonl")
    routing = _load_jsonl(s3 / "routing_decisions.jsonl")
    observations = _load_jsonl(s3 / "observations.jsonl")
    assessments = _load_jsonl(s3 / "assessments.jsonl")
    rejected_stage3 = _load_jsonl(s3 / "rejected_events.jsonl")

    # Review queue comparison: pending local rule result vs completed imported external result.
    queue_dir = v2_root / "review_queue"
    review_tasks = []
    comparison = []
    for p in sorted((queue_dir / "pending").glob("*.json")):
        try:
            t = read_json(p)
            review_tasks.append({"task_id": t.get("task_id"), "event_id": t.get("event_id"),
                                 "status": "pending", "path": str(p.relative_to(v2_root))})
            vp = s3 / "codex_imported" / f"{t.get('task_id')}.validated.json"
            if vp.is_file():
                val = read_json(vp)
                comparison.append({"task_id": t.get("task_id"), "event_id": t.get("event_id"),
                                   "local_analysis_result": t.get("local_analysis_result"),
                                   "external_result": val.get("result")})
        except Exception:
            continue
    for p in sorted((queue_dir / "rejected").glob("*.errors.json")):
        try:
            err = read_json(p)
            review_tasks.append({"task_id": p.name.replace(".errors.json", ""), "status": "rejected",
                                 "errors": err.get("errors"), "path": str(p.relative_to(v2_root))})
        except Exception:
            continue

    # Rejected events = artifact/rejected assessments (preserve all fields per config).
    rejected_map = {x.get("cluster_id") + "|" + (x.get("assessment", {}).get("label") or ""): x for x in rejected_stage3}
    for a in assessments:
        if a.get("status") in ("artifact", "rejected"):
            key = str(a.get("cluster_id")) + "|" + str(a.get("label") or "")
            rejected_map.setdefault(key, {"cluster_id": a.get("cluster_id"), "reasoner_id": a.get("reasoner_id"),
                                          "assessment": a, "time_range": None})
    rejected_events = list(rejected_map.values())

    # Curves for HTML: face blendshapes/flow/audio summarized on real PTS axis.
    curve_keys = ["raw_flow_motion_mean", "raw_flow_motion_max", "raw_bs_browDownLeft",
                  "raw_bs_browDownRight", "raw_bs_mouthSmileLeft", "raw_bs_mouthSmileRight",
                  "raw_bs_eyeBlinkLeft", "raw_bs_eyeBlinkRight", "raw_bs_mouthPressLeft",
                  "raw_bs_mouthPressRight", "raw_face_quality_score", "raw_rms_db", "raw_f0_hz",
                  "raw_speech_mask_global", "raw_hand_motion_speed_max"]
    curves = _sample_curve(rows, curve_keys)
    # Audio curve separately if present.
    audio_rows = _load_jsonl(s1 / "audio_features.jsonl")
    audio_curve = _sample_curve(audio_rows, ["rms_db", "f0_hz", "speech_prob"], max_points=500)
    # Pose overlay frames: sample keypoints at ~4fps max 200 frames.
    pose_rows = _load_jsonl(s1 / "pose_observations.jsonl")
    pose_frames = []
    if pose_rows:
        step = max(1, len(pose_rows) // 200)
        for po in pose_rows[::step]:
            pose_frames.append({"pts_sec": po.get("pts_sec"), "person_id": po.get("person_id"),
                                "keypoints": po.get("keypoints"), "shot_id": po.get("shot_id")})

    # Person lanes: tracks plus event spans.
    person_lanes: dict[str, dict[str, Any]] = {}
    for t in tracks:
        pid = str(t.get("person_id"))
        person_lanes.setdefault(pid, {"person_id": pid, "shot_id": t.get("shot_id"),
                                      "time_range": t.get("time_range"), "bbox": t.get("bbox"),
                                      "frames_count": (t.get("metadata") or {}).get("frames_count"),
                                      "events": []})
    for c in clusters:
        cid = c.get("cluster_id")
        for aid in c.get("atomic_event_ids", []):
            ev = next((e for e in atomic if e.get("event_id") == aid), None)
            if not ev:
                continue
            pid = str(ev.get("person_id", "unknown"))
            person_lanes.setdefault(pid, {"person_id": pid, "shot_id": ev.get("shot_id"),
                                          "time_range": None, "bbox": None, "frames_count": None, "events": []})
            person_lanes[pid]["events"].append({"event_id": aid, "cluster_id": cid,
                                                "modality": ev.get("modality"), "event_type": ev.get("event_type"),
                                                "onset_sec": ev.get("onset_sec"), "apex_sec": ev.get("apex_sec"),
                                                "offset_sec": ev.get("offset_sec")})

    from ...benchmarks.negative import summarize_negative_sampling
    duration = float(video_meta.get("duration_sec") or 0.0)
    negative_sampling = summarize_negative_sampling(
        {"video_meta": {"duration_sec": duration}, "event_clusters": clusters},
        n=5, window_sec=5.0, seed=0)
    timeline = {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "video_name": v2_root.parent.name,
        "timebase": "real_pts_seconds",
        "video_meta": video_meta,
        "shots": shots,
        "persons": tracks,
        "person_lanes": list(person_lanes.values()),
        "transcript": transcript,
        "atomic_events": atomic,
        "event_clusters": clusters,
        "evidence_packs": packs,
        "context_bundles": contexts,
        "temporal_event_graph": graph,
        "reasoner_outputs": outputs,
        "routing_decisions": routing,
        "observations": observations,
        "assessments": assessments,
        "rejected_events": rejected_events,
        "review_queue": review_tasks,
        "review_comparisons": comparison,
        "curves": curves,
        "audio_curve": audio_curve,
        "pose_frames": pose_frames,
        "negative_sampling": negative_sampling,
        "status_legend": ["confirmed", "probable", "uncertain", "artifact", "rejected"],
        "no_causal_claims": True,
        "no_psychological_probability": True,
    }
    write_json(s4 / "timeline.json", timeline)
    write_json(s4 / "observations.json", {"schema_version": "2.0", "observations": observations})
    write_json(s4 / "assessments.json", {"schema_version": "2.0", "assessments": assessments})
    write_json(s4 / "rejected_events.json", {"schema_version": "2.0", "rejected_events": rejected_events})
    return timeline
