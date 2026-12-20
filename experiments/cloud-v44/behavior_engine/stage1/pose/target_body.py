"""Targeted body / hand gesture extraction for the continuous target person.

Uses target_focus.jsonl bboxes to crop an upper-body track around the target person
and runs MediaPipe Pose + Hands on strided frames, then persists target_body.jsonl
with explicit per-frame carry-forward (observed flag) for UI/report visualization.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ...core.config import config_sha256, load_config
from ...core.io import read_json, write_json, write_jsonl
from ...core.schemas import FaceObservation
from ..hands import HandsPerceiver
from . import PosePerceiver

BODY_FIELDS = [
    "torso_lean_deg", "shoulder_raise", "head_turn_deg", "arm_span_ratio",
    "hands_to_torso_ratio", "arms_folded_hint", "left_elbow", "right_elbow",
    "hand_count", "hand_touching_face", "hand_motion_speed_max",
]


def extract_target_body(video_path: str | Path, cfg: dict[str, Any] | None = None, *,
                        output_root: str | Path = "outputs", config_path: str | Path | None = None,
                        force: bool = False, progress: bool = True) -> dict[str, Any]:
    src = Path(video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(str(video_path))
    cfg = cfg or load_config(config_path)
    bcfg = cfg.get("target_body", {})
    if not bcfg.get("enabled", True):
        raise ValueError("target_body.enabled is false")
    video_name = src.stem
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    s1 = v2_root / "stage1"
    meta = read_json(s1 / "video_meta.json")
    target_path = s1 / "target_focus.jsonl"
    if not target_path.is_file():
        raise FileNotFoundError(f"target_focus.jsonl missing; run run_target_focus.py first: {target_path}")
    fps = float(meta.get("fps_nominal") or 25.0)
    n_frames = int(meta.get("frame_count") or meta.get("frame_count") or len(meta.get("frames") or []))
    frames_meta = meta.get("frames") or []
    if frames_meta:
        pts = np.array([float(f.get("pts_sec", i / fps)) for i, f in enumerate(frames_meta[:n_frames])], dtype=float)
    else:
        pts = np.arange(n_frames, dtype=float) / fps
    stride = max(1, int(bcfg.get("frame_stride", 5)))
    body_expand = dict(bcfg.get("upper_body_expand", {"x": 2.2, "y_top": 0.3, "y_bottom": 4.0}))
    fingerprint = hashlib.sha256(json.dumps({
        "source": meta.get("source_sha256"), "config": config_sha256(cfg),
        "stride": stride, "expand": body_expand, "n_frames": n_frames,
    }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    out_path = s1 / "target_body.jsonl"
    manifest_path = s1 / "target_body_manifest.json"
    if not force and out_path.is_file() and manifest_path.is_file():
        try:
            old = read_json(manifest_path)
            if old.get("fingerprint") == fingerprint:
                print(f"[target_body] cache hit: {out_path}", flush=True)
                return old
        except Exception:
            pass
    # Load target focus rows for bbox and pts.
    target_rows: list[dict[str, Any]] = []
    with target_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                target_rows.append(json.loads(line))
    if len(target_rows) < n_frames:
        n_frames = len(target_rows)
        pts = pts[:n_frames]
    pose = PosePerceiver(cfg)
    hands = HandsPerceiver(cfg)
    if pose.backend is None or hands.backend is None:
        print(f"[target_body] backends unavailable pose={pose.info()} hands={hands.info()}", flush=True)
    obs_by_frame: dict[int, dict[str, Any]] = {}
    cap = cv.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"cannot open {src}")
    t0 = time.time()
    pose_hits = 0
    hand_hits = 0
    touch_frames = 0
    try:
        for fi in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if fi % stride != 0:
                continue
            row = target_rows[fi]
            if row.get("bbox_x0") is None:
                continue
            bx0, by0, bx1, by1 = [float(row[k]) for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1")]
            bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)
            cx = (bx0 + bx1) / 2.0
            h, w = frame.shape[:2]
            ub = (
                max(0.0, cx - bw * float(body_expand.get("x", 2.2))),
                max(0.0, by0 - bh * float(body_expand.get("y_top", 0.3))),
                min(float(w), cx + bw * float(body_expand.get("x", 2.2))),
                min(float(h), by1 + bh * float(body_expand.get("y_bottom", 4.0))),
            )
            t = float(pts[fi]) if fi < len(pts) else fi / fps
            tracks = [{"person_id": "target_focus", "track_id": 1, "shot_id": 0,
                       "frame_index": fi, "pts_sec": t, "bbox": ub,
                       "tracking_confidence": 1.0, "source": "target_body"}]
            rec: dict[str, Any] = {"frame_index": fi, "pts_sec": round(t, 6),
                                   "observed": 1, **{k: None for k in BODY_FIELDS}}
            try:
                pos = pose.process(frame, fi, t, tracks, 0)
            except Exception:
                pos = []
            if pos:
                po = pos[0]
                pose_hits += 1
                rec.update({
                    "torso_lean_deg": po.torso_lean_deg,
                    "shoulder_raise": po.shoulder_raise,
                    "head_turn_deg": po.head_turn_deg,
                    "arm_span_ratio": po.arm_span_ratio,
                    "hands_to_torso_ratio": po.hands_to_torso_ratio,
                    "arms_folded_hint": (1 if (po.metadata or {}).get("arms_folded_hint") else 0)
                    if (po.metadata or {}).get("arms_folded_hint") is not None else None,
                    "left_elbow": po.joint_angles.get("left_elbow"),
                    "right_elbow": po.joint_angles.get("right_elbow"),
                })
            face_obs = FaceObservation(
                frame_index=fi, pts_sec=t, person_id="target_focus", shot_id=0,
                valid=True, metadata={"bbox": [bx0, by0, bx1, by1]}).validate()
            try:
                hs = hands.process(frame, fi, t, tracks, [face_obs], 0)
            except Exception:
                hs = []
            if hs:
                hand_hits += 1
                speeds = [h.motion_speed for h in hs if h.motion_speed is not None]
                touching = any(bool(h.touching_face) for h in hs)
                rec.update({
                    "hand_count": len(hs),
                    "hand_touching_face": int(touching),
                    "hand_motion_speed_max": max(speeds) if speeds else None,
                })
                if touching:
                    touch_frames += 1
            else:
                rec["hand_count"] = 0
                rec["hand_touching_face"] = 0
            obs_by_frame[fi] = rec
            if progress and ((fi // stride) + 1) % 500 == 0:
                print(f"[target_body] sampled frame {fi}/{n_frames}, pose={pose_hits}, hands={hand_hits}, elapsed={time.time()-t0:.1f}s", flush=True)
    finally:
        cap.release()
        pose.close()
        hands.close()
    # Carry forward to every frame (explicit observed flag).
    rows = []
    last: dict[str, Any] = {k: None for k in BODY_FIELDS}
    for fi in range(n_frames):
        if fi in obs_by_frame:
            obs = obs_by_frame[fi]
            for k in BODY_FIELDS:
                if obs.get(k) is not None:
                    last[k] = obs[k]
                else:
                    obs[k] = last[k]
            rows.append(obs)
        else:
            rows.append({"frame_index": fi,
                         "pts_sec": round(float(pts[fi]), 6) if fi < len(pts) else round(fi / fps, 6),
                         "observed": 0, **{k: last.get(k) for k in BODY_FIELDS}})
    write_jsonl(out_path, rows)
    manifest = {
        "stage": "target_body", "fingerprint": fingerprint, "video_name": video_name,
        "source_path": str(src), "n_frames": len(rows), "fps": fps, "frame_stride": stride,
        "pose": pose.info(), "hands": hands.info(),
        "stats": {
            "samples": len(obs_by_frame), "pose_hits": pose_hits, "hand_hits": hand_hits,
            "touch_samples": touch_frames,
            "pose_hit_rate": round(pose_hits / max(len(obs_by_frame), 1), 4),
            "hand_hit_rate": round(hand_hits / max(len(obs_by_frame), 1), 4),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "output": "stage1/target_body.jsonl",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(manifest_path, manifest)
    print(f"[target_body] wrote {out_path}: pose_hits={pose_hits}/{len(obs_by_frame)}, hands={hand_hits}/{len(obs_by_frame)}, elapsed={manifest['stats']['elapsed_sec']}s", flush=True)
    return manifest
