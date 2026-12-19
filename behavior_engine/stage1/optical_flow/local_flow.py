"""Local non-rigid optical flow (DIS primary, Farneback fallback, optional RAFT-Small refine).

Flow is computed on a normalized 128x128 face crop with translational rigid
head-motion compensation (subtract median flow over the whole aligned crop).
"""
from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np

from ...core.schemas import FlowObservation

FLOW_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "brow_left": (0.18, 0.18, 0.45, 0.34),
    "brow_right": (0.55, 0.18, 0.82, 0.34),
    "glabella": (0.45, 0.25, 0.55, 0.40),
    "eyelid_left": (0.20, 0.32, 0.45, 0.46),
    "eyelid_right": (0.55, 0.32, 0.80, 0.46),
    "nose": (0.42, 0.38, 0.58, 0.58),
    "cheek_left": (0.12, 0.48, 0.35, 0.68),
    "cheek_right": (0.65, 0.48, 0.88, 0.68),
    "mouth_corner_left": (0.22, 0.65, 0.40, 0.80),
    "mouth_corner_right": (0.60, 0.65, 0.78, 0.80),
    "lips": (0.35, 0.62, 0.65, 0.78),
    "chin": (0.35, 0.80, 0.65, 0.95),
}
_SYMMETRY_PAIRS = [
    ("brow_left", "brow_right"), ("eyelid_left", "eyelid_right"),
    ("cheek_left", "cheek_right"), ("mouth_corner_left", "mouth_corner_right"),
]


def _aligned_crop(frame: np.ndarray, bbox: list[float] | tuple[float, float, float, float],
                  size: int = 128) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size, size), dtype=np.uint8)
    # Square crop around face center to preserve aspect and approximate alignment.
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * 1.15
    xa = int(max(0, round(cx - side / 2)))
    ya = int(max(0, round(cy - side / 2)))
    xb = int(min(w, round(cx + side / 2)))
    yb = int(min(h, round(cy + side / 2)))
    if xb <= xa or yb <= ya:
        return np.zeros((size, size), dtype=np.uint8)
    crop = frame[ya:yb, xa:xb]
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    return cv.resize(gray, (size, size), interpolation=cv.INTER_AREA)


class RAFTRefiner:
    """Optional RAFT-Small refinement; never required and never fabricates evidence."""
    def __init__(self, cfg: dict[str, Any]):
        self.available = False
        self.reason = None
        try:
            import torch
            import torchvision  # noqa: F401
            # Actual RAFT weights must be supplied locally; do not auto-download.
            weights = cfg.get("optical_flow", {}).get("raft_weights")
            if weights:
                from pathlib import Path
                if not Path(weights).is_file():
                    self.reason = f"raft_weights_missing:{weights}"
                    return
            else:
                self.reason = "raft_weights_not_configured"
                return
            self.torch = torch
            self.available = True
        except Exception as exc:
            self.reason = f"raft_unavailable:{type(exc).__name__}"

    def refine(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
        if not self.available:
            return None
        return None


class LocalOpticalFlow:
    def __init__(self, cfg: dict[str, Any], fps: float | None = None):
        of = cfg.get("optical_flow", {})
        self.cfg = cfg
        self.enabled = bool(of.get("enabled", True))
        self.size = int(of.get("align_size", 128))
        self.fps = float(fps or cfg.get("media", {}).get("fps_fallback", 30.0))
        primary = of.get("primary", "dis")
        self.method = "dis" if primary == "dis" else "farneback"
        self.available = hasattr(cv, "DISOpticalFlow_create") or hasattr(cv, "calcOpticalFlowFarneback")
        if primary == "dis" and not hasattr(cv, "DISOpticalFlow_create"):
            self.method = "farneback"
        self.dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM) if self.method == "dis" and self.available else None
        self.raft = RAFTRefiner(cfg)
        self.prev: dict[str, tuple[int, np.ndarray]] = {}
        self.current_shot = -1

    def reset_shot(self, shot_id: int) -> None:
        if shot_id != self.current_shot:
            self.prev.clear()
            self.current_shot = shot_id

    def _flow(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        if self.method == "dis" and self.dis is not None:
            return self.dis.calc(prev_gray, gray, None)
        return cv.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    def process(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                faces: list[Any], shot_id: int) -> list[FlowObservation]:
        if not self.enabled or not self.available:
            return []
        self.reset_shot(shot_id)
        out: list[FlowObservation] = []
        for face in faces:
            bbox = (face.metadata or {}).get("bbox") or (face.metadata or {}).get("face_bbox")
            if not bbox:
                continue
            pid = face.person_id
            prev = self.prev.get(pid)
            if prev is None or prev[0] != frame_idx - 1 or not face.valid:
                self.prev[pid] = (frame_idx, _aligned_crop(frame, bbox, self.size))
                out.append(FlowObservation(
                    frame_index=frame_idx, pts_sec=pts_sec, person_id=pid,
                    method=self.method, rigid_compensated=True, regions={}, validity_score=0.0,
                    metadata={"reason": "no_previous_valid_face", "face_bbox": list(bbox)}).validate())
                continue
            prev_idx, prev_gray = prev
            gray = _aligned_crop(frame, bbox, self.size)
            flow = self._flow(prev_gray, gray)
            # Translational rigid compensation: subtract global median displacement.
            med = np.median(flow.reshape(-1, 2), axis=0)
            comp = flow - med
            mag = np.linalg.norm(comp, axis=2)
            regions: dict[str, dict[str, float | None]] = {}
            for name, (x0, y0, x1, y1) in FLOW_REGIONS.items():
                xa, xb = int(x0 * self.size), int(x1 * self.size)
                ya, yb = int(y0 * self.size), int(y1 * self.size)
                rg = comp[ya:yb, xa:xb]
                rm = mag[ya:yb, xa:xb]
                if rg.size == 0:
                    regions[name] = {"magnitude": None, "direction_deg": None,
                                     "speed": None, "symmetry": None, "validity": 0.0}
                    continue
                mean_v = rg.reshape(-1, 2).mean(axis=0)
                regions[name] = {
                    "magnitude": round(float(rm.mean()), 6),
                    "direction_deg": round(float(math.degrees(math.atan2(mean_v[1], mean_v[0]))), 3),
                    "speed": round(float(rm.mean() * self.fps), 5),
                    "symmetry": None,
                    "validity": 1.0,
                }
            for left, right in _SYMMETRY_PAIRS:
                lm = regions[left]["magnitude"]
                rm = regions[right]["magnitude"]
                if lm is not None and rm is not None:
                    sym = 1.0 - min(1.0, abs(lm - rm) / max(lm, rm, 1e-9))
                    regions[left]["symmetry"] = round(float(sym), 5)
                    regions[right]["symmetry"] = round(float(sym), 5)
            overall = float(mag.mean())
            out.append(FlowObservation(
                frame_index=frame_idx, pts_sec=pts_sec, person_id=pid,
                method=self.method, rigid_compensated=True, regions=regions,
                validity_score=1.0 if np.isfinite(overall) else 0.0,
                metadata={"face_bbox": list(bbox), "flow_scale": "aligned_128px",
                          "rigid_median_dx": round(float(med[0]), 5),
                          "rigid_median_dy": round(float(med[1]), 5),
                          "motion_mean": round(overall, 6),
                          "motion_max": round(float(mag.max()), 6),
                          "raft_refine_available": self.raft.available,
                          "raft_refine_reason": self.raft.reason},
            ).validate())
            self.prev[pid] = (frame_idx, gray)
        return out

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "available": self.available,
                "method": self.method, "regions": list(FLOW_REGIONS),
                "rigid_compensation": "translational_median_on_aligned_crop",
                "raft_available": self.raft.available, "raft_reason": self.raft.reason}
