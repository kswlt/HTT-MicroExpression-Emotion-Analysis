"""Offline, read-only ingestion of existing Stage 1 frame feature artifacts."""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from .delivery import build_review

from .temporal import DEFAULT_SIGNALS, analyze, temporal_links


def main(argv=None):
    p = argparse.ArgumentParser(prog="behavior-engine v4-observations")
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path, help="a new directory; never replace existing outputs")
    p.add_argument("--video", type=Path, help="same source video that produced the feature table")
    p.add_argument("--archive", action="store_true", help="source has baked-in/historical overlays")
    p.add_argument("--whisper-dir", type=Path, help="operator-provided local CTranslate2 model")
    p.add_argument("--asr-device", choices=("cpu", "cuda"), help="strict Whisper device (default: cpu)")
    p.add_argument("--asr-compute-type", choices=("int8", "int8_float16"),
                   help="Whisper compute type; CPU int8 or CUDA int8_float16 (default chosen by device)")
    p.add_argument("--silero", action="store_true", help="run local Silero and show global speech only")
    p.add_argument("--no-render", action="store_true", help="retain the HTML, JSON and evidence frames")
    p.add_argument("--language", default="zh")
    p.add_argument("--libreface-arch", type=Path, help="trusted upstream RepVGG.py from pinned checkout")
    p.add_argument("--libreface-weights", type=Path, help="verified upstream DISFA intensity checkpoint")
    p.add_argument("--au-device", choices=("cpu", "cuda"), help="strict LibreFace device (default: cpu)")
    p.add_argument("--au-stride", default=8, type=int)
    p.add_argument("--au-threads", default=3, type=int, help="CPU threads for the actual AU forward")
    p.add_argument("--au-window", action="append", nargs=2, type=float, default=[],
                   metavar=("START_PTS", "END_PTS"), help="restrict AU measurements to these half-open source PTS windows")
    p.add_argument("--au-audit", action="store_true", help="record measured and unmeasured Stage 1 rows with reasons")
    p.add_argument("--whole-pose", type=Path, help="source-matched full-picture pose archive from pose_heavy")
    args = p.parse_args(argv)
    if (args.libreface_arch or args.libreface_weights) and not (args.libreface_arch and args.libreface_weights and args.video):
        p.error("LibreFace requires --video, --libreface-arch and --libreface-weights")
    if (args.au_audit or args.au_window or args.au_device) and not args.libreface_arch:
        p.error("--au-audit/--au-window/--au-device require a LibreFace run")
    if (args.asr_device or args.asr_compute_type) and not args.whisper_dir:
        p.error("--asr-device/--asr-compute-type require --whisper-dir")
    if args.whisper_dir:
        from .audio import asr_mode
        try:
            args.asr_compute_type = asr_mode(args.asr_device or "cpu", args.asr_compute_type)
        except ValueError as exc:
            p.error(str(exc))
    src, out = args.features.resolve(), args.out.absolute()
    payload = src.read_bytes()
    if args.video:
        stage_manifest = json.loads(src.with_name("manifest.json").read_text(encoding="utf-8"))
        proof = stage_manifest.get("data_version", {}).get("source_sha256")
        with args.video.open("rb") as f:
            if not proof or hashlib.file_digest(f, "sha256").hexdigest() != proof:
                raise ValueError("video does not match the Stage 1 source")
    elif args.silero or args.whisper_dir or args.whole_pose:
        p.error("--video is required for audio analysis")
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("feature input must be JSONL objects")
    events, checks = analyze(rows)
    whole_pose_meta = None
    body_tracks = {}
    pair_geometry = []
    ambiguous = 0
    pose_file, hand_file = (src.with_name(f) for f in ("pose_observations.jsonl","hand_observations.jsonl"))
    if pose_file.is_file() and hand_file.is_file():
        from .body import hand_tracks, approach_events, paired_projection
        parse = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        pose = parse(pose_file)
        body_tracks, ambiguous = hand_tracks(pose, parse(hand_file))
        pair_geometry = paired_projection(pose)
        events += approach_events(body_tracks)
        from .pose_actions import pose_motion
        if not args.whole_pose:
            events += pose_motion(pose)
    if args.whole_pose:
        from .pose_actions import pose_motion
        from .body import paired_projection
        artifact=args.whole_pose.read_bytes()
        whole_pose_meta=json.loads(args.whole_pose.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        if (whole_pose_meta.get("source_sha256")!=proof or
                whole_pose_meta.get("observation_sha256")!=hashlib.sha256(artifact).hexdigest()):
            raise ValueError("whole-picture pose has a different source or unverified measurement file")
        pose=[json.loads(line) for line in artifact.splitlines() if line.strip()]
        pair_geometry=paired_projection(pose)
        extra_events=pose_motion(pose)
        for event in extra_events:
            event["identity_scope"]="whole_picture_pose_within_shot_only"
        events+=extra_events
    events.sort(key=lambda e:(e["start_s"],e["actor_id"],e["kind"]))
    for i,e in enumerate(events,1):
        e["event_id"]=f"v4_obs_{i:06d}"
    if args.whole_pose:
        # The supplemental pose tracker is not reconciled with prior facial track
        # IDs. Do not form a cross-person edge between these two namespaces.
        links,capped=temporal_links([e for e in events if not e.get("identity_scope")])
        second,truncated=temporal_links([e for e in events if e.get("identity_scope")])
        for link in second:
            link["identity_scope"]="whole_picture_pose_within_shot_only"
        links+=second
        capped=capped or truncated
    else:
        links, capped = temporal_links(events)
    audio_meta, speech, segments = None, [], []
    if args.silero or args.whisper_dir:
        from .audio import analyze_audio, contextualize
        speech, segments, audio_meta = analyze_audio(
            args.video, args.whisper_dir, language=args.language,
            device=args.asr_device or "cpu", compute_type=args.asr_compute_type,
        )
        contextualize(events, speech, segments)
    result = {"schema": "4.0-bootstrap", "input_sha256": hashlib.sha256(payload).hexdigest(),
              "events": len(events), "links": len(links), "links_capped": capped,
              "paired_projection_rows":len(pair_geometry), "row_count": len(rows), "diagnostics": {**checks, "unassociated_hand_samples":ambiguous, "verified_hand_tracks":len(body_tracks)}, "signals": [asdict(s) for s in DEFAULT_SIGNALS],
              "requires_validation": True, "cloud_used": False}
    out.mkdir(parents=True, exist_ok=False)
    if args.libreface_arch:
        from .au import predict
        au_audit = [] if args.au_audit else None
        au, result["face_au"] = predict(args.video, rows, src.with_name("face_landmarks.npz"),
                                       args.libreface_weights, args.libreface_arch,
                                       stride=args.au_stride, device=args.au_device or "cpu", cpu_threads=args.au_threads, audit=au_audit,
                                       pts_windows=args.au_window)
        result["face_au"]["source_sha256"] = proof
        if au_audit is not None:
            audit_file = out / "face_au_availability.jsonl"
            with audit_file.open("x", encoding="utf-8") as f:
                for record in au_audit:
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            result["face_au"]["availability"] = {
                "file": audit_file.name,
                "sha256": hashlib.sha256(audit_file.read_bytes()).hexdigest(),
                "scope": "stage1_observation_rows_only; no inferred tracks between rows",
            }
        from bisect import bisect_left, bisect_right
        from collections import defaultdict
        by_track = defaultdict(list)
        for observation in au:
            by_track[(observation["actor_id"], observation["shot_id"])].append(observation)
        for track in by_track.values():
            track.sort(key=lambda o: o["pts_sec"])
        clocks = {key: [o["pts_sec"] for o in track] for key, track in by_track.items()}
        for event in events:
            key = event["actor_id"], event["shot_id"]
            clock = clocks.get(key, ())
            subset = by_track.get(key, ())[bisect_left(clock, event["start_s"]):bisect_right(clock, event["end_s"])]
            event["au_support"] = {"status": "sampled_model_output" if subset else "not_observed",
                                   "source_frames": [o["source_frame"] for o in subset]}
            if subset:
                event["au_support"]["peak_intensities_0_to_5"] = {
                    k: max(o["intensity_0_to_5"][k] for o in subset) for k in subset[0]["intensity_0_to_5"]
                }
        au_file = out / "face_au.jsonl"
        with au_file.open("x", encoding="utf-8") as f:
            for r in au:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        result["face_au"]["output_sha256"] = hashlib.sha256(au_file.read_bytes()).hexdigest()
    # An interrupted run intentionally lacks manifest.json and cannot be mistaken for a complete run.
    for file, data in (("observations.jsonl", events), ("interaction_timing.jsonl", links),
                       ("global_speech.jsonl", speech), ("audio_turns.jsonl", segments),
                       ("hand_tracks.jsonl", [r for track in body_tracks.values() for r in track]),
                       ("paired_projection.jsonl", pair_geometry)):
        with (out / file).open("x", encoding="utf-8") as f:
            for record in data:
                f.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
    if audio_meta is not None:
        result["audio"] = audio_meta
    if whole_pose_meta is not None:
        result["whole_picture_pose"] = whole_pose_meta
    if args.video:
        result["preview"] = build_review(args.video, out, already_rendered=args.archive, render=not args.no_render)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        Path(f.name).rename(out / "manifest.json")
    print(json.dumps(result, indent=2))
    return 0
