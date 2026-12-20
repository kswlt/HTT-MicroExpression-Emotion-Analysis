"""Experimental LibreFace 2.0 DISFA intensity channel; upstream code/weights are external."""
from __future__ import annotations

import hashlib
from collections import Counter
import math
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np


AU_INTENSITY = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
REQUESTED = (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 24, 25, 26, 45)
UPSTREAM = "https://github.com/ihp-lab/LibreFace/tree/b98b2598f2ef14979f17a71b8fd280326d4d9748"
WEIGHT_SHA256 = "6b50fa3421de494fa6c4325477716b652878a27242ab37976d492e4c9fa0d8f5"
ARCH_SHA256 = "0579c7ee757e453dd98579822dda8eb755a218b397da306003b82bfadb7530ae"


def aligned_face(frame, landmarks, *, diagnostics=None):
    if landmarks.ndim != 2 or landmarks.shape[0] < 468 or landmarks.shape[1] < 2:
        return None
    xy = landmarks[:, :2]
    if not np.isfinite(xy).all():
        return None
    a, b = (xy[33]+xy[133])/2, (xy[362]+xy[263])/2
    if a[0] > b[0]:
        a, b = b, a
    if np.linalg.norm(a-b) < 18:
        return None
    mouth = sorted([xy[61], xy[291]], key=lambda p: p[0])
    points = np.float32([a, b, xy[1], *mouth])
    h, w = frame.shape[:2]
    if ((points[:, 0] < 0) | (points[:, 0] >= w) | (points[:, 1] < 0) | (points[:, 1] >= h)).any():
        return None
    template = np.float32([[38.3,51.7],[73.5,51.5],[56,71.7],[41.5,92.4],[70.7,92.2]]) * (256/112)
    transform, _ = cv.estimateAffinePartial2D(points, template, method=cv.LMEDS)
    if transform is None:
        return None
    residual = np.linalg.norm(points @ transform[:, :2].T + transform[:, 2] - template, axis=1)
    max_residual = float(np.max(residual))
    if max_residual > 27:
        return None
    if diagnostics is not None:
        inverse = cv.invertAffineTransform(transform)
        center = inverse[:, :2] @ np.array([128.0, 128.0]) + inverse[:, 2]
        diagnostics.update(
            center_source_px=[float(v) for v in center],
            crop_width_source_px=float(np.linalg.norm(inverse[:, 0]) * 224),
            roll_deg=float(np.degrees(np.arctan2(inverse[1, 0], inverse[0, 0]))),
            max_residual_aligned_px=max_residual,
        )
    aligned = cv.warpAffine(frame, transform, (256,256), borderMode=cv.BORDER_REPLICATE)
    # Official recognition input center-crops a resized 256px aligned RGB portrait.
    return cv.cvtColor(aligned[16:240,16:240], cv.COLOR_BGR2RGB)


def _hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sample_status(row, stride, pts_windows=()):
    n, pts = row.get("frame_index"), row.get("pts_sec")
    if (type(n) is not int or n < 0 or type(pts) not in (int, float)
            or not math.isfinite(pts) or pts < 0
            or not isinstance(row.get("person_id"), str) or row.get("shot_id") is None):
        return "invalid_frame_metadata"
    if pts_windows and not any(start <= pts < end for start, end in pts_windows):
        return "outside_requested_pts_windows"
    if n % stride:
        return "not_sampled_at_stride"
    if row.get("observation_status", "detected") not in {"detected", "reacquired"}:
        return "not_detected"
    if row.get("raw_face_valid") != 1:
        return "invalid_face"
    if row.get("raw_face_occluded") == 1:
        return "occluded_face"
    q, yaw = row.get("raw_face_quality_score"), row.get("raw_face_yaw")
    if type(q) not in (int, float) or not math.isfinite(q) or q < .6:
        return "face_quality_below_gate"
    if type(yaw) not in (int, float) or not math.isfinite(yaw) or abs(yaw) > 25:
        return "face_yaw_outside_gate"
    return "pending_alignment"


def _check_au_device(device, torch):
    if device not in {"cpu", "cuda"}:
        raise ValueError("LibreFace AU device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "LibreFace AU requested CUDA but this PyTorch runtime has no available CUDA device; "
            "no CPU fallback was performed. Use --au-device cpu explicitly for a CPU run."
        )


def predict(video, rows, landmarks_path, model_path, upstream_source, *, stride=8, device="cpu", batch_size=8, cpu_threads=3, audit=None, pts_windows=()):
    """Sample actual detections from a source-matched landmark table; no extrapolated AU output."""
    import torch

    _check_au_device(device, torch)
    import timm

    arch, weights = Path(upstream_source).resolve(), Path(model_path).resolve()
    if _hash(arch) != ARCH_SHA256:
        raise ValueError("LibreFace architecture SHA256 differs from pinned upstream")
    if _hash(weights) != WEIGHT_SHA256:
        raise ValueError("LibreFace DISFA checkpoint SHA256 differs from the verified artifact")
    if stride < 1 or batch_size < 1:
        raise ValueError("stride and batch size must be positive")
    if batch_size > 16:
        raise ValueError("batch size must be <=16")
    if any(not math.isfinite(start) or not math.isfinite(end)
           or not 0 <= start < end for start, end in pts_windows):
        raise ValueError("AU PTS windows require finite 0 <= start < end")
    if cpu_threads < 1:
        raise ValueError("CPU thread limit must be positive")
    torch.set_num_threads(cpu_threads)
    spec = importlib.util.spec_from_file_location("libreface_upstream_repvgg", arch)
    if spec is None or spec.loader is None:
        raise ValueError("upstream architecture module unavailable")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    create_model = timm.create_model

    # Loading a complete official state dict means no backbone needs to be fetched at run time.
    def make_backbone(name, *args, **kwargs):
        kwargs["pretrained"] = False
        return create_model(name, *args, **kwargs)

    with patch.object(timm, "create_model", make_backbone):
        model = mod.RepVGG(SimpleNamespace(fm_distillation=False, dropout=.1, num_labels=len(AU_INTENSITY)))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.eval().to(device)
    by_frame = {}
    audit_rows = []
    for r in rows:
        status = _sample_status(r, stride, pts_windows)
        n = r.get("frame_index")
        row_audit = {
            "actor_id": r.get("person_id"), "source_frame": n,
            "pts_sec": r.get("pts_sec") if type(r.get("pts_sec")) in (int, float)
            and math.isfinite(r["pts_sec"]) else None,
            "shot_id": r.get("shot_id"),
            "status": status,
        }
        audit_rows.append(row_audit)
        if status == "pending_alignment":
            by_frame.setdefault(n, []).append((r, row_audit))
    outputs, inputs, infos = [], [], []

    def flush():
        if not inputs:
            return
        with torch.inference_mode():
            t = torch.from_numpy(np.stack(inputs)).permute(0,3,1,2).float().div_(255)
            mean = torch.tensor([.485,.456,.406]).view(1,3,1,1)
            sd = torch.tensor([.229,.224,.225]).view(1,3,1,1)
            y = model(((t-mean)/sd).to(device)).detach().cpu().numpy()
        if y.shape != (len(infos),len(AU_INTENSITY)) or not np.isfinite(y).all():
            raise ValueError("unexpected LibreFace intensity output")
        for (r, row_audit), values in zip(infos, y):
            row_audit["status"] = "measured"
            outputs.append({"actor_id":r["person_id"], "source_frame":r["frame_index"],
                            "pts_sec":r["pts_sec"], "shot_id":r["shot_id"],
                            "origin":"libreface2_repvgg_disfa_experimental",
                            "intensity_0_to_5": {f"AU{k:02d}":float(np.clip(v*5,0,5)) for k,v in zip(AU_INTENSITY,values)}})
        inputs.clear()
        infos.clear()

    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError("failed to open AU source")
    try:
        with np.load(landmarks_path, allow_pickle=False) as lm:
            keys = set(lm.files)
            for n in range(max(by_frame, default=-1)+1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("AU source ended before last feature frame")
                for r, row_audit in by_frame.get(n, ()):
                    key = f"{r['person_id']}__{n}"
                    if key not in keys:
                        row_audit["status"] = "missing_landmarks"
                        continue
                    crop_diagnostics = {}
                    crop = aligned_face(frame, lm[key], diagnostics=crop_diagnostics)
                    if crop is None:
                        row_audit["status"] = "alignment_rejected"
                        continue
                    row_audit["crop"] = crop_diagnostics
                    inputs.append(crop)
                    infos.append((r, row_audit))
                    if len(inputs) >= batch_size:
                        flush()
            flush()
    finally:
        cap.release()
    if audit is not None:
        audit.extend(audit_rows)
    return outputs, {"supported_intensity_aus": AU_INTENSITY,
                     "unsupported_intensity_aus": sorted(set(REQUESTED)-set(AU_INTENSITY)),
                     "sampled_rows_before_alignment":sum(map(len,by_frame.values())),
                     "measured_rows":len(outputs), "stride":stride, "device":device, "upstream":UPSTREAM,
                     "sample_status_counts": dict(sorted(Counter(row["status"] for row in audit_rows).items())),
                     "landmarks_sha256": _hash(landmarks_path),
                     "pts_windows_half_open": list(pts_windows),
                     "scope": "requested_pts_windows" if pts_windows else "all_stage1",

                     "cpu_threads": cpu_threads, "batch_size": batch_size,
                     "device_requested": device, "tensor_dtype": "float32",
                     "cuda_device_name": torch.cuda.get_device_name() if device == "cuda" else None,
                     "weight_sha256":WEIGHT_SHA256, "architecture_sha256":_hash(arch),
                     "license_scope":"educational/research/non-profit upstream; not bundled",
                     "alignment":"local MediaPipe similarity warp; not validated as upstream equivalent"}
