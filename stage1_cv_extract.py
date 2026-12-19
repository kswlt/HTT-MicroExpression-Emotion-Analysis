#!/usr/bin/env python3
"""Stage 1: local CV full scan with shot reset, quality gate, dual-track features, speech mask and HSEmotion macro context.

Outputs (under outputs/<video_name>/stage1/):
  frame_metrics.csv, baseline.json, shots.json, manifest.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v6.config import (load_yaml, output_dir, resolve_path, sha256_file, stage_dir,
                              stable_json_sha, write_json)
from scripts.v6.features import (TRACKED_METRICS, compute_baselines, compute_dual_track,
                                 fmt_float, quality_gate)
from scripts.v6.hsemotion import HSEmotionB2
from scripts.v6.media import ShotDetector, ffprobe_video, load_manual_shots
from scripts.v6.speech import compute_speech_mask


def _blur_score(face_gray: np.ndarray) -> float:
    if face_gray is None or face_gray.size == 0:
        return float("nan")
    return float(cv.Laplacian(face_gray, cv.CV_64F).var())


def _face_crop_for_blur(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    pad = 0.15 * max(x1 - x0, y1 - y0, 1.0)
    xa, ya = int(max(0, x0 - pad)), int(max(0, y0 - pad))
    xb, yb = int(min(w, x1 + pad)), int(min(h, y1 + pad))
    if xb <= xa or yb <= ya:
        return frame
    return frame[ya:yb, xa:xb]


def _landmarker_setup():
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import scripts.extract as legacy_extract
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is required for stage1 landmark extraction. "
            "Install requirements.txt / requirements-v5.txt in the project environment."
        ) from exc
    model_path = ROOT / "models" / "face_landmarker.task"
    if not model_path.is_file():
        raise FileNotFoundError(f"face landmarker model missing: {model_path}")
    model_bytes = model_path.read_bytes()
    opt = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.4,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    detector = vision.FaceLandmarker.create_from_options(opt)
    return mp, detector, legacy_extract, model_bytes


def run_stage1(video: str | Path, cfg: dict[str, Any], *, out_root: str | Path | None = None,
               manual_shots: str | Path | None = None, force: bool = False,
               no_hsemotion: bool = False) -> Path:
    src = Path(video).resolve()
    if not src.is_file():
        raise FileNotFoundError(video)
    if no_hsemotion:
        cfg = json.loads(json.dumps(cfg))
        cfg.setdefault("hsemotion", {})["enabled"] = False
    video_name = src.stem
    out = output_dir(cfg, video_name, out_root)
    s1 = stage_dir(out, "stage1")
    manifest_path = s1 / "manifest.json"
    source_sha = sha256_file(src)
    if (cfg.get("pipeline", {}).get("cache_stage1", True) and not force
            and manifest_path.is_file() and (s1 / "frame_metrics.csv").is_file()):
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("source_sha256") == source_sha and old.get("config_sha256") == stable_json_sha(cfg):
                print(f"[stage1] cache hit: {s1} (use --force to rescan)", flush=True)
                return out
        except Exception:
            pass

    meta = ffprobe_video(src)
    fps = float(meta["fps"])
    print(f"[stage1] {src.name}: {meta['width']}x{meta['height']} {fps:g} fps", flush=True)
    mp, detector, legacy_extract, lm_model_bytes = _landmarker_setup()
    hse = None
    if cfg.get("hsemotion", {}).get("enabled", True):
        hse = HSEmotionB2(cfg)
        print(f"[stage1] HSEmotion B2 model: {hse.path}", flush=True)

    cap = cv.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {src}")
    shot_detector = ShotDetector(cfg)
    min_shot_frames = int(cfg.get("shots", {}).get("min_shot_frames", 6))
    shot_threshold = float(cfg.get("shots", {}).get("threshold", 0.34))
    shots_enabled = bool(cfg.get("shots", {}).get("enabled", True))

    rows_metrics: list[dict[str, float]] = []
    shot_ids: list[int] = []
    detected: list[bool] = []
    bboxes: list[tuple[float, float, float, float] | None] = []
    blurs: list[float] = []
    hse_probs: list[np.ndarray | None] = []
    cut_scores: list[tuple[int, float]] = []

    shot_id = 0 if shots_enabled else 0
    shot_first_frame = 0
    prev = None
    last_shot_for_prev = 0
    frame_idx = 0
    t0 = time.time()

    with detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if shots_enabled:
                score = shot_detector.score(frame)
                if (frame_idx > 0 and score >= shot_threshold
                        and frame_idx - shot_first_frame >= min_shot_frames):
                    shot_id += 1
                    shot_first_frame = frame_idx
                    cut_scores.append((frame_idx, round(float(score), 4)))
            else:
                score = 0.0
            if shot_id != last_shot_for_prev:
                prev = None
                last_shot_for_prev = shot_id

            h, w = frame.shape[:2]
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            row: dict[str, float] = {k: float("nan") for k in TRACKED_METRICS}
            bbox = None
            blur = float("nan")
            probs = None
            is_detected = bool(result.face_landmarks)
            if is_detected:
                lm = result.face_landmarks[0]
                lm_arr = np.array([(v.x * w, v.y * h, v.z * w) for v in lm], dtype=np.float32)
                R = result.facial_transformation_matrixes[0][:3, :3].astype(float)
                bs = {k.category_name: k.score for k in result.face_blendshapes[0]}
                if len(bs) != 52:
                    is_detected = False
                    prev = None
                else:
                    x0, y0 = np.nanmin(lm_arr[:, :2], axis=0)
                    x1, y1 = np.nanmax(lm_arr[:, :2], axis=0)
                    bbox = (float(x0), float(y0), float(x1), float(y1))
                    face_crop = _face_crop_for_blur(frame, bbox)
                    gray_face = cv.cvtColor(face_crop, cv.COLOR_BGR2GRAY)
                    blur = _blur_score(gray_face)
                    vals, prev = legacy_extract.metrics(bs, lm_arr[:, :2], R, frame, prev, fps)
                    for k in TRACKED_METRICS:
                        if k in vals and vals[k] is not None:
                            row[k] = float(vals[k])
                    # Preserve the legacy preview for comparable geometry checks.
                    row["smile"] = row.get("smile", float("nan"))
                    if hse is not None:
                        try:
                            probs = hse.infer_frame(frame, lm_arr)
                        except Exception as exc:
                            print(f"[stage1] HSEmotion inference failed at frame {frame_idx}: {exc}", flush=True)
                            raise
            else:
                prev = None

            rows_metrics.append(row)
            shot_ids.append(int(shot_id))
            detected.append(is_detected)
            bboxes.append(bbox)
            blurs.append(blur)
            hse_probs.append(probs)
            frame_idx += 1
            if frame_idx % 200 == 0:
                elapsed = time.time() - t0
                print(f"[stage1] {frame_idx} frames processed ({elapsed:.1f}s)", flush=True)
    cap.release()
    n = frame_idx
    if n == 0:
        raise RuntimeError("no frames decoded")
    duration_sec = n / fps
    print(f"[stage1] done decoding: {n} frames, {duration_sec:.2f}s, {shot_id + 1} shots", flush=True)

    shot_arr = np.asarray(shot_ids, dtype=int)
    if manual_shots:
        manual = load_manual_shots(manual_shots, n)
        # Convert to frame indices; manual shots override automatic cut results.
        shot_arr = np.full(n, -1, dtype=int)
        for i, sh in enumerate(manual):
            shot_arr[sh["start_frame"]:sh["end_frame"]] = i
        shot_ids = shot_arr.tolist()
        for sh in manual:
            sh["start_sec"] = round(sh["start_frame"] / fps, 4)
            sh["end_sec"] = round(sh["end_frame"] / fps, 4)
        shots_list = manual
    else:
        shots_list = []
        for sid in sorted(set(shot_ids)):
            idx = np.flatnonzero(shot_arr == sid)
            if idx.size == 0:
                continue
            shots_list.append({
                "shot_id": int(sid),
                "start_frame": int(idx[0]),
                "end_frame": int(idx[-1] + 1),
                "start_sec": round(float(idx[0]) / fps, 4),
                "end_sec": round(float(idx[-1] + 1) / fps, 4),
                "source": "auto",
            })
        for frame_no, sc in cut_scores:
            for sh in shots_list:
                if sh["start_frame"] == frame_no:
                    sh["cut_score"] = sc
                    break
    write_json(s1 / "shots.json", {"fps": fps, "n_frames": n, "shots": shots_list})

    raw: dict[str, np.ndarray] = {}
    for k in TRACKED_METRICS:
        raw[k] = np.array([r.get(k, float("nan")) for r in rows_metrics], dtype=float)

    # Face quality gate: missing box / large profile / blur / small face are invalid.
    valid, quality_score, reasons = quality_gate(
        raw.get("yaw", np.full(n, np.nan)),
        raw.get("facePx", np.full(n, np.nan)),
        np.asarray(blurs, dtype=float),
        np.asarray(detected, dtype=bool),
        cfg,
    )
    off_shot = shot_arr < 0
    if off_shot.any():
        for i in np.flatnonzero(off_shot & valid):
            valid[i] = False
            quality_score[i] = 0.0
            reasons[i] = "off_shot"

    # Speech mask: audio VAD first, mouth-open fallback.
    speech_mask, speech_source, speech_detail = compute_speech_mask(
        str(src), n, fps, cfg, shots=shot_arr, fallback_metrics=raw,
    )

    baselines = compute_baselines(raw, shot_arr, valid, speech_mask, TRACKED_METRICS, cfg)
    write_json(s1 / "baseline.json", baselines)
    dual = compute_dual_track(raw, shot_arr, valid, baselines, TRACKED_METRICS, cfg, fps)

    hse_classes = (hse.classes if hse is not None else
                   list(cfg.get("hsemotion", {}).get("classes") or
                        ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]))
    hse_arr = np.full((n, len(hse_classes)), np.nan, dtype=float)
    for i, p in enumerate(hse_probs):
        if p is not None and len(p) == len(hse_classes):
            hse_arr[i] = p
    macro_top1 = []
    for i in range(n):
        if np.isfinite(hse_arr[i]).all():
            macro_top1.append(hse_classes[int(np.argmax(hse_arr[i]))].capitalize())
        else:
            macro_top1.append("")

    # Write frame_metrics.csv.
    cols = ["frame", "time_sec", "shot_id", "valid", "quality_score", "invalid_reason",
            "detected", "blur_laplacian", "face_px", "yaw", "pitch", "roll",
            "face_bbox_x0", "face_bbox_y0", "face_bbox_x1", "face_bbox_y1",
            "speech_mask", "speech_source"]
    for k in TRACKED_METRICS:
        cols += [f"raw_{k}", f"delta_{k}", f"vel_{k}", f"smooth_{k}"]
    for c in hse_classes:
        cols.append(f"macro_{c}_prob")
    cols.append("macro_top1")
    metrics_path = s1 / "frame_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for i in range(n):
            bbox = bboxes[i] or (float("nan"),) * 4
            row = [
                i, f"{i / fps:.6f}", int(shot_arr[i]), int(valid[i]),
                f"{quality_score[i]:.4f}", reasons[i], int(detected[i]),
                fmt_float(blurs[i]), fmt_float(raw["facePx"][i]), fmt_float(raw["yaw"][i]),
                fmt_float(raw["pitch"][i]), fmt_float(raw["roll"][i]),
                fmt_float(bbox[0], 3), fmt_float(bbox[1], 3), fmt_float(bbox[2], 3), fmt_float(bbox[3], 3),
                int(speech_mask[i]), speech_source,
            ]
            for k in TRACKED_METRICS:
                row += [fmt_float(dual["raw"][k][i]), fmt_float(dual["delta"][k][i]),
                        fmt_float(dual["vel"][k][i]), fmt_float(dual["smooth"][k][i])]
            for j in range(len(hse_classes)):
                row.append(fmt_float(hse_arr[i, j], 8))
            row.append(macro_top1[i])
            writer.writerow(row)

    manifest = {
        "stage": "stage1_cv_extract",
        "video_name": video_name,
        "source_path": str(src),
        "source_sha256": source_sha,
        "config_sha256": stable_json_sha(cfg),
        "fps": fps,
        "n_frames": n,
        "duration_sec": round(duration_sec, 4),
        "width": meta["width"],
        "height": meta["height"],
        "has_audio": meta["has_audio"],
        "shots_count": len(shots_list),
        "manual_shots": str(Path(manual_shots).resolve()) if manual_shots else None,
        "valid_frames": int(valid.sum()),
        "invalid_frames": int((~valid).sum()),
        "invalid_reasons": {r: reasons.count(r) for r in sorted(set(reasons))},
        "speech_mask": {"source": speech_source, **speech_detail},
        "hsemotion": hse.model_info() if hse is not None else {"enabled": False},
        "landmarker_sha256": __import__("hashlib").sha256(lm_model_bytes).hexdigest(),
        "metrics": TRACKED_METRICS,
        "outputs": {
            "frame_metrics": "stage1/frame_metrics.csv",
            "baseline": "stage1/baseline.json",
            "shots": "stage1/shots.json",
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(manifest_path, manifest)
    print(f"[stage1] wrote {metrics_path} ({n} rows), valid={int(valid.sum())}/{n}, "
          f"shots={len(shots_list)}, speech={speech_source}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 1: local CV full scan")
    ap.add_argument("video", help="input video file")
    ap.add_argument("--config", default=None, help="path to pipeline.yaml")
    ap.add_argument("--output-root", default=None, help="override output root (default outputs/)")
    ap.add_argument("--shots", default=None, help="optional manual shots JSON override")
    ap.add_argument("--force", action="store_true", help="ignore stage1 cache and rescan")
    ap.add_argument("--no-hsemotion", action="store_true", help="disable HSEmotion B2 inference")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    out = run_stage1(args.video, cfg, out_root=args.output_root, manual_shots=args.shots,
                     force=args.force, no_hsemotion=args.no_hsemotion)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
