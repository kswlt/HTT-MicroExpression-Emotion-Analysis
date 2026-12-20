"""Measure face-only Stage 1 rows in explicit windows on the original PTS clock."""
from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

import cv2 as cv
import numpy as np

from ..core.config import load_config
from ..stage1.face.mediapipe_backend import MediaPipeFaceBackend
from ..stage1.video import ShotDetectorV2, probe_video


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--window", type=float, nargs=2, action="append", required=True)
    args = p.parse_args(argv)
    spans = sorted(args.window)
    if any(not 0 <= s < e < float("inf") or (i and s < spans[i-1][1])
           for i, (s, e) in enumerate(spans)):
        p.error("windows must be finite, positive-length, nonoverlapping half-open PTS ranges")
    proof = json.loads(args.provenance.read_text())
    meta = probe_video(args.video, include_frames=True)
    pts = [f.pts_sec for f in meta.frames]
    if (meta.source_sha256 != proof.get("derived_sha256") or meta.metadata.get("time_source") != "ffprobe_pts"
            or not pts or any(b <= a for a, b in zip(pts, pts[1:]))):
        raise ValueError("expected matching derived archive SHA and a strict actual PTS clock")
    config = load_config()
    backend = MediaPipeFaceBackend(config)
    if not backend.available:
        raise RuntimeError(f"MediaPipe unavailable: {backend.reason}")
    cap = cv.VideoCapture(str(args.video))
    rows, landmarks, frames = [], {}, []
    window = None
    shot_id = 0
    shot_detector = None
    shot_start = None
    try:
        for i, t in enumerate(pts):
            if t >= spans[-1][1]:
                break
            if not cap.grab():
                raise ValueError("video decode ended before a requested frame")
            w = next((j for j, (s, e) in enumerate(spans) if s <= t < e), None)
            if w is None:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("could not retrieve requested frame")
            if w != window:
                window = w
                shot_detector = ShotDetectorV2(config)
                shot_id += 1
                shot_start = i
            score = shot_detector.score(frame)
            if i - shot_start >= shot_detector.min_shot_frames and score >= shot_detector.threshold:
                shot_id += 1
                shot_start = i
            detections, _ = backend.analyze(frame, i, t, [], shot_id)
            frames.append({"source_frame":i, "pts_sec":t, "shot_id":shot_id, "faces":len(detections)})
            for face in detections:
                local_id = f"scoped_{face.person_id}"
                bbox = face.metadata["bbox"]
                row = {"frame_index":i, "pts_sec":t, "shot_id":shot_id,
                       "person_id":local_id, "observation_status":"detected",
                       "raw_face_valid":int(face.valid), "raw_face_quality_score":face.quality_score,
                       "raw_face_occluded":int(face.occluded), "raw_face_yaw":face.yaw,
                       "raw_face_pitch":face.pitch, "raw_face_roll":face.roll}
                row.update({f"bbox_{k}":v for k,v in zip(("x0","y0","x1","y1"),bbox)})
                row.update({f"raw_bs_{k}":v for k,v in face.blendshapes.items()})
                rows.append(row)
                landmarks[f"{local_id}__{i}"] = backend.landmark_buffer[f"{face.person_id}__{i}"]
    finally:
        cap.release()
        backend.close()
    if not rows:
        raise ValueError("no actual face observations in requested windows")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("frame_features.jsonl",rows),("requested_frames.jsonl",frames)):
        (args.out/name).write_text("\n".join(json.dumps(row,allow_nan=False) for row in data)+"\n")
    np.savez_compressed(args.out/"face_landmarks.npz",**landmarks)
    shots = []
    for sid, batch in groupby(frames, key=lambda row: row["shot_id"]):
        members = list(batch)
        start = members[0]["pts_sec"]
        scope_end = next(e for s,e in spans if s <= start < e)
        next_frame = members[-1]["source_frame"] + 1
        end = min(scope_end, pts[next_frame]) if next_frame < len(pts) else scope_end
        shots.append({"shot_id":sid,"time_range":{"start_sec":start,"end_sec":end}})
    (args.out/"shots.json").write_text(json.dumps(shots,indent=2)+"\n")
    manifest = {"status":"completed","stage":"scoped_face_only_stage1",
                "data_version":{"source_sha256":meta.source_sha256},
                "scope":"isolated MediaPipe full-picture face tracks; no prior-ID or body assignment",
                "pts_windows_half_open":spans,"clock":meta.metadata.get("time_source"),
                "requested_frames":len(frames),"feature_rows":len(rows)}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
