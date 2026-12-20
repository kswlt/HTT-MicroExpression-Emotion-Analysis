#!/usr/bin/env python3
"""Adaptive head-pose crop & reacquisition tracker for mild profile faces.

Run with the existing MediaPipe environment (no new model):
  PYTHONPATH=. <main-venv>/bin/python experiments/side_profile/track_adaptive.py \
      --video "$SOURCE" --baseline-root ../kh-duo/outputs/duo --out outputs/side_profile/tracking

Key changes vs the V3 fixed-ROI tracker:
- Track geometry even when yaw/pitch exceeds the old quality gate; quality is
  recorded separately and never used to fabricate measurements.
- Head-pose adaptive crop around predicted head center/scale after yaw/pitch.
- Previous-box and wider fallback crops with identity/seat checks.
- Second independent crop retained for AU repeatability checks on all baseline
  failed frames plus a deterministic control sample.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from behavior_engine.stage1.face.mediapipe_backend import _quality
from experiments.side_profile.common import ROOT, SEATS, WINDOWS, geometry, landmark_box, read_jsonl


def _crop_and_scale(frame: np.ndarray, rect: tuple[float, float, float, float],
                    target_side: float = 520.0):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect
    x0 = int(max(0, min(w - 2, round(x0))))
    y0 = int(max(0, min(h - 2, round(y0))))
    x1 = int(max(x0 + 2, min(w, round(x1))))
    y1 = int(max(y0 + 2, min(h, round(y1))))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None, (x0, y0, x1, y1), 1.0
    side = max(x1 - x0, y1 - y0)
    scale = float(np.clip(target_side / max(side, 1), 1.0, 2.4))
    if abs(scale - 1.0) > 0.02:
        crop = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    return crop, (x0, y0, x1, y1), scale


def _parse_lm(result: Any, rect_px: tuple[int, int, int, int]) -> np.ndarray | None:
    if not result.face_landmarks:
        return None
    x0, y0, x1, y1 = rect_px
    lm = result.face_landmarks[0]
    arr = np.array([(x0 + p.x * (x1 - x0), y0 + p.y * (y1 - y0), p.z * (x1 - x0))
                    for p in lm], dtype=np.float32)
    if arr.shape != (478, 3) or not np.isfinite(arr).all():
        return None
    return arr


def _euler(result: Any) -> tuple[float | None, float | None, float | None]:
    try:
        m = result.facial_transformation_matrixes[0][:3, :3]
        pitch, yaw, roll = Rotation.from_matrix(np.asarray(m, dtype=float)).as_euler("xyz", degrees=True)
        return float(pitch), float(yaw), float(roll)
    except Exception:
        return None, None, None


def _identity_ok(lm: np.ndarray, w: int, h: int, seat: list[float],
                 last: dict[str, Any] | None, missing_streak: int) -> tuple[bool, str]:
    x0, y0, x1, y1 = landmark_box(lm)
    width, height = x1 - x0, y1 - y0
    if width < 12 or height < 12:
        return False, "tiny_geometry"
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    if not (seat[0] * w <= cx <= seat[1] * w):
        return False, "outside_seat"
    aspect = width / max(height, 1)
    if not (0.25 <= aspect <= 1.9):
        return False, "geometry_aspect"
    if last is not None and missing_streak < 30:
        lx0, ly0, lx1, ly1 = last["box"]
        lcx, lcy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
        lsize = max(lx1 - lx0, ly1 - ly0, 1.0)
        size = max(width, height, 1.0)
        dist = math.hypot(cx - lcx, cy - lcy)
        if dist > max(0.90 * lsize, 0.35 * size):
            return False, "identity_center_jump"
        if not (0.45 <= size / lsize <= 2.2):
            return False, "identity_scale_jump"
    return True, "ok"


def _adaptive_rect(last: dict[str, Any], w: int, h: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = last["box"]
    size = max(x1 - x0, y1 - y0, 1.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    yaw = float(last.get("yaw") or 0.0)
    pitch = float(last.get("pitch") or 0.0)
    # Shift crop center in the direction of the head turn and enlarge for foreshortening.
    cx += size * math.sin(math.radians(yaw)) * 0.20
    cy += size * math.sin(math.radians(pitch)) * 0.12
    side = size * (1.9 + 0.35 * min(1.0, max(abs(yaw), abs(pitch)) / 45.0))
    rect = (cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0)
    return rect


def process_seat(video: Path, seat_id: str, baseline_root: Path | None, out_dir: Path,
                 detector, mp, progress: bool = True) -> dict[str, Any]:
    seat_cfg = SEATS[seat_id]
    roi = seat_cfg["roi"]
    seat = seat_cfg["seat"]

    # Baseline rows to choose the repeatability/control subset, not to alter detection.
    need_alt: set[tuple[int, int]] = set()
    baseline_reason: dict[tuple[int, int], str] = {}
    if baseline_root is not None:
        base = baseline_root / seat_id
        face_path = base / "face" / "observations.jsonl"
        au_path = base / "deep" / "au.jsonl"
        face_rows = read_jsonl(face_path) if face_path.is_file() else []
        au_rows = read_jsonl(au_path) if au_path.is_file() else []
        face_ok = {(r["window"], r["frame"]): (r["state"] in ("detected", "redetected") and bool(r.get("quality_ok")))
                   for r in face_rows}
        au_ok = {(r["window"], r["frame"]): bool(r.get("intensity")) for r in au_rows}
        for r in face_rows:
            key = (r["window"], r["frame"])
            why = []
            if not face_ok.get(key, False):
                why.append("face:" + ",".join(r.get("reason") or []))
            if au_path.is_file() and r["window"] in {x[0] for x in au_ok}:
                if not au_ok.get(key, False):
                    why.append("au_missing")
            if why:
                need_alt.add(key)
                baseline_reason[key] = "|".join(why)
        # Deterministic control sample for reliability/retention checks.
        all_keys = sorted(face_ok)
        for idx, key in enumerate(all_keys):
            if idx % 8 == 0:
                need_alt.add(key)
                baseline_reason.setdefault(key, "control_sample")

    rows: list[dict[str, Any]] = []
    points = []
    alt_points = []
    alt_meta = []
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(str(video))
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    seat_rect_px = (roi[0] * w, roi[1] * h, roi[2] * w, roi[3] * h)
    wide_rect_px = (roi[0] * w - 0.03 * w, roi[1] * h - 0.03 * h,
                    roi[2] * w + 0.03 * w, roi[3] * h + 0.03 * h)
    t0 = time.time()
    local_index = 0
    for window, (lo, hi) in enumerate(WINDOWS):
        cap.set(cv.CAP_PROP_POS_FRAMES, lo)
        last: dict[str, Any] | None = None
        missing_streak = 0
        for frame_idx in range(lo, hi):
            ok, frame = cap.read()
            if not ok:
                raise IOError(frame_idx)
            row: dict[str, Any] = {
                "person_id": seat_id, "window": window, "frame": frame_idx,
                "pts": frame_idx / 25.0, "local_index": local_index,
                "state": "missing", "reasons": ["no_face"], "attempts": 0,
                "used_crop": None, "box": None, "yaw": None, "pitch": None, "roll": None,
                "blur": None, "geometry": {}, "baseline_compatible_ok": False,
                "baseline_face_reason": baseline_reason.get((window, frame_idx)),
                "need_alt": (window, frame_idx) in need_alt,
            }
            candidates: list[tuple[str, tuple[float, float, float, float]]] = [("seat_roi", seat_rect_px)]
            if last is not None:
                candidates.append(("pose_adaptive", _adaptive_rect(last, w, h)))
                lx0, ly0, lx1, ly1 = last["box"]
                pad = 0.45 * max(lx1 - lx0, ly1 - ly0)
                candidates.append(("prev_expanded", (lx0 - pad, ly0 - pad, lx1 + pad, ly1 + pad)))
            candidates.append(("wide_roi", wide_rect_px))
            accepted = None
            last_reason = "no_face"
            for ci, (cname, rect) in enumerate(candidates):
                crop, rect_px, scale = _crop_and_scale(frame, rect)
                if crop is None:
                    continue
                row["attempts"] += 1
                rgb = cv.cvtColor(crop, cv.COLOR_BGR2RGB)
                res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                lm = _parse_lm(res, rect_px)
                if lm is None:
                    last_reason = "no_face"
                    continue
                id_ok, why = _identity_ok(lm, w, h, seat, last, missing_streak)
                if not id_ok:
                    last_reason = why
                    continue
                pitch, yaw, roll = _euler(res)
                x0, y0, x1, y1 = landmark_box(lm)
                g = geometry(lm)
                box = [x0, y0, x1, y1]
                tile = frame[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))]
                blur = float(cv.Laplacian(cv.cvtColor(tile, cv.COLOR_BGR2GRAY), cv.CV_64F).var()) if tile.size else 0.0
                # Record baseline-equivalent quality without discarding profile geometry.
                q = 0.0
                q_reasons = []
                if yaw is not None and abs(yaw) <= 35.0 and max(x1 - x0, y1 - y0) >= 60.0 and blur >= 35.0 and 0.45 < (x1 - x0) / max(y1 - y0, 1.0) < 1.5:
                    q = 1.0
                else:
                    if yaw is not None and abs(yaw) > 35.0:
                        q_reasons.append("large_profile")
                    if max(x1 - x0, y1 - y0) < 60.0:
                        q_reasons.append("small_face")
                    if blur < 35.0:
                        q_reasons.append("blur")
                    if not (0.45 < (x1 - x0) / max(y1 - y0, 1.0) < 1.5):
                        q_reasons.append("aspect")
                row.update({
                    "state": "detected" if ci == 0 else "redetected",
                    "reasons": ["ok"] if q else (q_reasons or ["profile_geometry_only"]),
                    "used_crop": cname,
                    "box": box,
                    "yaw": None if yaw is None else round(yaw, 3),
                    "pitch": None if pitch is None else round(pitch, 3),
                    "roll": None if roll is None else round(roll, 3),
                    "blur": round(blur, 3),
                    "geometry": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()},
                    "baseline_compatible_ok": bool(q),
                    "crop_rect": list(rect_px),
                    "crop_scale": round(scale, 3),
                })
                last = {"box": box, "yaw": yaw, "pitch": pitch, "roll": roll}
                missing_streak = 0
                accepted = (lm, box, yaw, pitch, roll, g, res, frame)
                break
            if accepted is None:
                row["reasons"] = [last_reason]
                missing_streak += 1
                points.append(np.full((478, 3), np.nan, dtype=np.float32))
                alt_points.append(np.full((478, 3), np.nan, dtype=np.float32))
                alt_meta.append({"window": window, "frame": frame_idx, "alt_detected": False})
                rows.append(row)
                local_index += 1
                continue
            lm, box, yaw, pitch, roll, g, _, _ = accepted
            points.append(lm.astype(np.float32))
            # Second independent detection for repeatability check on selected frames.
            alt_row = {"window": window, "frame": frame_idx, "alt_detected": False, "alt_agree": False}
            if (window, frame_idx) in need_alt:
                if row["used_crop"] == "seat_roi":
                    alt_rect = _adaptive_rect(last, w, h)
                    alt_name = "pose_adaptive"
                else:
                    alt_rect = seat_rect_px
                    alt_name = "seat_roi"
                alt_row["alt_crop"] = alt_name
                crop2, rect2, scale2 = _crop_and_scale(frame, alt_rect)
                if crop2 is not None:
                    res2 = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                    data=cv.cvtColor(crop2, cv.COLOR_BGR2RGB)))
                    lm2 = _parse_lm(res2, rect2)
                    if lm2 is not None:
                        x20, y20, x21, y21 = landmark_box(lm2)
                        cx1, cy1 = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                        cx2, cy2 = (x20 + x21) / 2, (y20 + y21) / 2
                        size1 = max(box[2] - box[0], box[3] - box[1], 1.0)
                        size2 = max(x21 - x20, y21 - y20, 1.0)
                        g2 = geometry(lm2)
                        alt_ok = (seat[0] * w <= cx2 <= seat[1] * w
                                  and math.hypot(cx2 - cx1, cy2 - cy1) <= 0.40 * max(size1, size2)
                                  and 0.55 <= size2 / size1 <= 1.8)
                        agree = bool(alt_ok and abs(g2["eye_l_ratio"] - g["eye_l_ratio"]) < 0.05
                                     and abs(g2["eye_r_ratio"] - g["eye_r_ratio"]) < 0.05
                                     and abs(g2["mouth_ratio"] - g["mouth_ratio"]) < 0.05)
                        alt_row.update({"alt_detected": bool(alt_ok), "alt_agree": agree,
                                        "alt_box": [x20, y20, x21, y21],
                                        "alt_geometry": g2})
                        if alt_ok:
                            alt_points.append(lm2.astype(np.float32))
                        else:
                            alt_points.append(np.full((478, 3), np.nan, dtype=np.float32))
                    else:
                        alt_points.append(np.full((478, 3), np.nan, dtype=np.float32))
                else:
                    alt_points.append(np.full((478, 3), np.nan, dtype=np.float32))
            else:
                alt_points.append(np.full((478, 3), np.nan, dtype=np.float32))
            alt_meta.append(alt_row)
            rows.append(row)
            local_index += 1
            if progress and local_index % 500 == 0:
                det = sum(1 for r in rows if r["state"] in ("detected", "redetected"))
                print(f"[track] {seat_id} {local_index} frames, detected={det}, elapsed={time.time()-t0:.1f}s", flush=True)
    cap.release()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save JSONL and point arrays.
    with (out_dir / f"{seat_id}_adaptive_face.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    np.save(out_dir / f"{seat_id}_adaptive_points.npy", np.stack(points))
    np.save(out_dir / f"{seat_id}_adaptive_alt_points.npy", np.stack(alt_points))
    with (out_dir / f"{seat_id}_adaptive_alt_meta.jsonl").open("w", encoding="utf-8") as f:
        for r in alt_meta:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    detected = sum(1 for r in rows if r["state"] in ("detected", "redetected"))
    summary = {"person_id": seat_id, "frames": len(rows), "detected": detected,
               "coverage": round(detected / max(len(rows), 1), 5),
               "elapsed_sec": round(time.time() - t0, 2),
               "alt_checked": sum(1 for x in alt_meta if "alt_crop" in x),
               "alt_detected": sum(1 for x in alt_meta if x.get("alt_detected")),
               "alt_agree": sum(1 for x in alt_meta if x.get("alt_agree"))}
    print(f"[track] {seat_id} done: {summary}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Adaptive side-profile face tracker experiment")
    ap.add_argument("--video", required=True)
    ap.add_argument("--baseline-root", default="../kh-duo/outputs/duo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seats", default="huang,li")
    ap.add_argument("--model", default=str(ROOT / "models" / "face_landmarker.task"))
    args = ap.parse_args(argv)
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
        num_faces=1, min_face_detection_confidence=0.15, min_face_presence_confidence=0.20,
        output_face_blendshapes=False, output_facial_transformation_matrixes=True,
    )
    out_dir = Path(args.out)
    video = Path(args.video).resolve()
    baseline_root = Path(args.baseline_root).resolve() if args.baseline_root else None
    summaries = {}
    for seat_id in [x.strip() for x in args.seats.split(",") if x.strip()]:
        with vision.FaceLandmarker.create_from_options(opts) as detector:
            summaries[seat_id] = process_seat(video, seat_id, baseline_root, out_dir, detector, mp)
    (out_dir / "tracking_summary.json").write_text(
        json.dumps({"seats": summaries, "model": str(model_path),
                    "source": str(video), "windows": WINDOWS}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
