"""Targeted, continuous single-person face extraction (ROI crop + upscaling + reacquisition).

Addresses wide-shot recognition dropouts: crop the configured target ROI, upscale, lower
MediaPipe detection thresholds, track the previous bbox for reacquisition, and persist a
per-frame target_focus.jsonl for UI/report rendering. Missing detections are explicit
(`detected=false`), never fabricated as zero measurements.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from ...core.config import config_sha256, load_config
from ...core.io import read_json, write_json, write_jsonl
from ...core.schemas import FaceObservation
from .mediapipe_backend import MediaPipeFaceBackend, _quality

MACRO_CLASSES = ["neutral", "happiness", "surprise", "sadness", "anger", "fear", "disgust"]


def _avg_bs(bs: dict[str, float], keys: list[str]) -> float | None:
    vals = [float(bs[k]) for k in keys if k in bs]
    return sum(vals) / len(vals) if vals else None


def _action_values(bs: dict[str, float]) -> dict[str, float | None]:
    sl, sr = bs.get("mouthSmileLeft"), bs.get("mouthSmileRight")
    asym = abs(float(sl) - float(sr)) if sl is not None and sr is not None else None
    return {
        "smile": _avg_bs(bs, ["mouthSmileLeft", "mouthSmileRight"]),
        "press": _avg_bs(bs, ["mouthPressLeft", "mouthPressRight"]),
        "blink": _avg_bs(bs, ["eyeBlinkLeft", "eyeBlinkRight"]),
        "squint": _avg_bs(bs, ["eyeSquintLeft", "eyeSquintRight"]),
        "browDown": _avg_bs(bs, ["browDownLeft", "browDownRight"]),
        "jaw": bs.get("jawOpen"),
        "asym": asym,
        "browUp": _avg_bs(bs, ["browInnerUp", "browOuterUpLeft", "browOuterUpRight"]),
    }


def extract_target_focus(video_path: str | Path, cfg: dict[str, Any] | None = None, *,
                         output_root: str | Path = "outputs", config_path: str | Path | None = None,
                         force: bool = False, progress: bool = True) -> dict[str, Any]:
    src = Path(video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(str(video_path))
    cfg = cfg or load_config(config_path)
    tcfg = cfg.get("target", {})
    if not tcfg.get("enabled", False):
        raise ValueError("target.enabled is false in config; enable it before running target focus extraction")
    video_name = src.stem
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    s1 = v2_root / "stage1"
    s1.mkdir(parents=True, exist_ok=True)
    meta = read_json(s1 / "video_meta.json")
    fps = float(meta.get("fps_nominal") or 25.0)
    n_frames = int(meta.get("frame_count") or len(meta.get("frames") or []))
    frames_meta = meta.get("frames") or []
    if frames_meta:
        pts = np.array([float(f.get("pts_sec", i / fps)) for i, f in enumerate(frames_meta[:n_frames])], dtype=float)
    else:
        pts = np.arange(n_frames, dtype=float) / fps
    model_path = Path(cfg.get("face", {}).get("model_path", "models/face_landmarker.task"))
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parents[3] / model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"face landmarker model missing: {model_path}")
    model_bytes = model_path.read_bytes()
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    target_cfg = {
        "roi_norm": list(tcfg.get("roi_norm", [0.08, 0.10, 0.44, 0.85])),
        "upscale": float(tcfg.get("upscale", 1.6)),
        "min_detection_confidence": float(tcfg.get("min_detection_confidence", 0.15)),
        "min_presence_confidence": float(tcfg.get("min_presence_confidence", 0.20)),
        "macro_stride": int(tcfg.get("macro_stride", 5)),
        "mirror_tta": bool(tcfg.get("mirror_tta", True)),
        "compute_flow": bool(tcfg.get("compute_flow", True)),
        "label": tcfg.get("label", "目标人物"),
        "frame_stride": int(tcfg.get("frame_stride", 1)),
    }
    fingerprint = hashlib.sha256(json.dumps({
        "source": meta.get("source_sha256"), "config": config_sha256(cfg),
        "model": model_sha, "target": target_cfg, "n_frames": n_frames,
    }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    out_jsonl = s1 / "target_focus.jsonl"
    out_manifest = s1 / "target_focus_manifest.json"
    if not force and out_jsonl.is_file() and out_manifest.is_file():
        try:
            old = read_json(out_manifest)
            if old.get("fingerprint") == fingerprint:
                print(f"[target] cache hit: {out_jsonl}", flush=True)
                return old
        except Exception:
            pass
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError("MediaPipe required for target focus extraction") from exc
    from ..macro.hsemotion_b2 import MacroExpressionPerceiver
    from ..optical_flow import LocalOpticalFlow
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        num_faces=1,
        min_face_detection_confidence=target_cfg["min_detection_confidence"],
        min_face_presence_confidence=target_cfg["min_presence_confidence"],
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    detector = vision.FaceLandmarker.create_from_options(opts)
    macro = MacroExpressionPerceiver(cfg)
    flow = LocalOpticalFlow(cfg, fps)
    roi_norm = target_cfg["roi_norm"]
    upscale = target_cfg["upscale"]
    stride = target_cfg["frame_stride"]
    macro_stride = max(1, target_cfg["macro_stride"])
    label = target_cfg["label"]
    cap = cv.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"cannot open {src}")
    rows: list[dict[str, Any]] = []
    last_bbox: tuple[float, float, float, float] | None = None
    last_macro: dict[str, float] | None = None
    last_actions: dict[str, float | None] | None = None
    last_flow: tuple[float | None, float | None] = (None, None)
    last_pts = 0.0
    detected_count = 0
    gap_runs = []
    gap_start = None
    t0 = time.time()
    try:
        for fi in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                break
            t = float(pts[fi]) if fi < len(pts) else fi / fps
            h, w = frame.shape[:2]
            detect_now = (fi % stride == 0)
            res = None
            used_roi = None
            off = (0, 0)
            cw = ch = 0
            if detect_now:
                # Primary: configured ROI crop, upscaled to restore small-face detail.
                regions = [roi_norm]
                if last_bbox is not None:
                    bx0, by0, bx1, by1 = last_bbox
                    pad = 0.35 * max(bx1 - bx0, by1 - by0, 1.0)
                    regions.append([max(0.0, (bx0 - pad) / w), max(0.0, (by0 - pad) / h),
                                    min(1.0, (bx1 + pad) / w), min(1.0, (by1 + pad) / h)])
                for region in regions:
                    x0 = int(max(0, min(w - 2, round(region[0] * w))))
                    y0 = int(max(0, min(h - 2, round(region[1] * h))))
                    x1 = int(max(x0 + 2, min(w, round(region[2] * w))))
                    y1 = int(max(y0 + 2, min(h, round(region[3] * h))))
                    crop = frame[y0:y1, x0:x1]
                    if crop.size == 0:
                        continue
                    if abs(upscale - 1.0) > 1e-6:
                        crop2 = cv.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv.INTER_CUBIC)
                    else:
                        crop2 = crop
                    rgb = cv.cvtColor(crop2, cv.COLOR_BGR2RGB)
                    r = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if r.face_landmarks:
                        res = r
                        used_roi = region
                        off = (x0, y0)
                        cw, ch = x1 - x0, y1 - y0
                        break
            row: dict[str, Any] = {
                "frame_index": fi, "pts_sec": round(t, 6), "person_id": "target_focus",
                "label": label, "detected": 0, "valid_quality": 0, "quality_score": None,
                "bbox_x0": None, "bbox_y0": None, "bbox_x1": None, "bbox_y1": None,
                "yaw": None, "pitch": None, "roll": None, "blur_laplacian": None,
                "actions": {}, "macro": {}, "macro_top1": None, "macro_top1_prob": None,
                "flow_mean": None, "flow_max": None, "interpolated": False,
            }
            face_obs = None
            lm_arr = None
            if res is not None and res.face_landmarks:
                lm = res.face_landmarks[0]
                ox, oy = off
                lm_arr = np.array([(ox + v.x * cw, oy + v.y * ch, v.z * cw) for v in lm], dtype=np.float32)
                bx0, by0 = float(lm_arr[:, 0].min()), float(lm_arr[:, 1].min())
                bx1, by1 = float(lm_arr[:, 0].max()), float(lm_arr[:, 1].max())
                bbox = (bx0, by0, bx1, by1)
                bs = {}
                try:
                    bs = {k.category_name: float(k.score) for k in res.face_blendshapes[0]}
                except Exception:
                    pass
                yaw = pitch = roll = None
                try:
                    R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3].astype(float)
                    pitch, yaw, roll = [float(v) for v in Rotation.from_matrix(R).as_euler("xyz", degrees=True)]
                except Exception:
                    pass
                fx0, fy0 = int(max(0, bx0)), int(max(0, by0))
                fx1, fy1 = int(min(w, bx1)), int(min(h, by1))
                face_crop = frame[fy0:fy1, fx0:fx1]
                blur = float(cv.Laplacian(cv.cvtColor(face_crop, cv.COLOR_BGR2GRAY), cv.CV_64F).var()) if face_crop.size else 0.0
                face_px = max(bx1 - bx0, by1 - by0)
                valid_q, q_score, reasons = _quality(yaw, face_px, blur, cfg)
                actions = _action_values(bs)
                row.update({
                    "detected": 1, "valid_quality": int(valid_q), "quality_score": round(q_score, 4),
                    "bbox_x0": round(bx0, 2), "bbox_y0": round(by0, 2),
                    "bbox_x1": round(bx1, 2), "bbox_y1": round(by1, 2),
                    "yaw": None if yaw is None else round(yaw, 3),
                    "pitch": None if pitch is None else round(pitch, 3),
                    "roll": None if roll is None else round(roll, 3),
                    "blur_laplacian": round(blur, 3),
                    "actions": actions,
                })
                last_bbox = bbox
                last_actions = actions
                detected_count += 1
                if gap_start is not None:
                    gap_runs.append([gap_start, fi - 1, fi - gap_start])
                    gap_start = None
                face_obs = FaceObservation(
                    frame_index=fi, pts_sec=t, person_id="target_focus", shot_id=0,
                    valid=True, quality_score=round(q_score, 4), blur_laplacian=round(blur, 3),
                    yaw=yaw, pitch=pitch, roll=roll, blendshapes=bs,
                    metadata={"bbox": [bx0, by0, bx1, by1], "face_px": face_px},
                ).validate()
                # Macro expression (strided, held across short gaps for UI continuity; explicit flag not needed).
                if macro.available and (fi % macro_stride == 0 or last_macro is None):
                    mo = macro.infer(frame, face_obs, lm_arr)
                    if mo is not None:
                        last_macro = dict(mo.probabilities)
                        row["macro_top1"] = mo.top1
                        row["macro_top1_prob"] = round(float(mo.top1_prob or 0), 5)
                if last_macro is not None:
                    row["macro"] = {k: round(float(last_macro.get(k, 0.0)), 5) for k in MACRO_CLASSES}
                # Optical flow on aligned face crop.
                if target_cfg["compute_flow"] and flow.available:
                    fos = flow.process(frame, fi, t, [face_obs], 0)
                    if fos:
                        fo = fos[0]
                        md = fo.metadata or {}
                        row["flow_mean"] = md.get("motion_mean")
                        row["flow_max"] = md.get("motion_max")
                        last_flow = (row["flow_mean"], row["flow_max"])
            else:
                if detect_now and gap_start is None:
                    gap_start = fi
                # Short explicit hold only for UI continuity; flagged interpolated=true and detected=0.
                if last_bbox is not None:
                    row.update({
                        "bbox_x0": last_bbox[0], "bbox_y0": last_bbox[1],
                        "bbox_x1": last_bbox[2], "bbox_y1": last_bbox[3],
                        "actions": dict(last_actions or {}),
                        "macro": {k: round(float((last_macro or {}).get(k, 0.0)), 5) for k in MACRO_CLASSES},
                        "flow_mean": last_flow[0], "flow_max": last_flow[1],
                        "interpolated": True,
                    })
            rows.append(row)
            last_pts = t
            if progress and (fi + 1) % 1000 == 0:
                print(f"[target] {fi+1}/{n_frames} frames, detected={detected_count}, elapsed={time.time()-t0:.1f}s", flush=True)
    finally:
        cap.release()
        try:
            detector.close()
        except Exception:
            pass
    if gap_start is not None:
        gap_runs.append([gap_start, len(rows) - 1, len(rows) - gap_start])
    write_jsonl(out_jsonl, rows)
    manifest = {
        "stage": "target_focus", "fingerprint": fingerprint, "video_name": video_name,
        "source_path": str(src), "source_sha256": meta.get("source_sha256"),
        "n_frames": len(rows), "fps": fps, "label": label,
        "config": target_cfg,
        "model": {"path": str(model_path), "sha256": model_sha},
        "macro_model": macro.info(),
        "flow": flow.info(),
        "stats": {
            "detected_frames": detected_count,
            "coverage": round(detected_count / max(len(rows), 1), 4),
            "gap_runs": gap_runs[:100],
            "gap_count": len(gap_runs),
            "max_gap_frames": max([g[2] for g in gap_runs], default=0),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "output": "stage1/target_focus.jsonl",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(out_manifest, manifest)
    print(f"[target] wrote {out_jsonl}: coverage={manifest['stats']['coverage']}, gaps={len(gap_runs)}, elapsed={manifest['stats']['elapsed_sec']}s", flush=True)
    return manifest
