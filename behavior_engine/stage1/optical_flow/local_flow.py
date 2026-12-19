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


def _crop_bbox(frame: np.ndarray, bbox: list[float] | tuple[float, float, float, float]):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return None
    # Square crop around face center to preserve aspect and approximate alignment.
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * 1.15
    xa = int(max(0, round(cx - side / 2)))
    ya = int(max(0, round(cy - side / 2)))
    xb = int(min(w, round(cx + side / 2)))
    yb = int(min(h, round(cy + side / 2)))
    if xb <= xa or yb <= ya:
        return None
    return frame[ya:yb, xa:xb]


def _aligned_crop(frame: np.ndarray, bbox: list[float] | tuple[float, float, float, float],
                  size: int = 128) -> np.ndarray:
    crop = _crop_bbox(frame, bbox)
    if crop is None:
        return np.zeros((size, size), dtype=np.uint8)
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    return cv.resize(gray, (size, size), interpolation=cv.INTER_AREA)


def _aligned_crop_bgr(frame: np.ndarray, bbox: list[float] | tuple[float, float, float, float],
                      size: int = 128) -> np.ndarray:
    crop = _crop_bbox(frame, bbox)
    if crop is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    return cv.resize(crop, (size, size), interpolation=cv.INTER_AREA)


class RAFTRefiner:
    """Optional RAFT-Small refinement with locally supplied weights; never auto-downloads."""
    def __init__(self, cfg: dict[str, Any]):
        self.available = False
        self.reason = None
        self.torch = None
        self.model = None
        self.device = "cpu"
        try:
            import torch
            from torchvision.models.optical_flow import raft_small
            weights = cfg.get("optical_flow", {}).get("raft_weights")
            if not weights:
                self.reason = "raft_weights_not_configured"
                return
            from pathlib import Path
            if not Path(weights).is_file():
                self.reason = f"raft_weights_missing:{weights}"
                return
            model = raft_small(weights=None, progress=False)
            state = torch.load(weights, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            # Allow both plain state_dict and {'model': ...} checkpoints.
            cleaned = {k.replace("module.", ""): v for k, v in state.items()}
            model.load_state_dict(cleaned, strict=True)
            self.device = "cuda" if torch.cuda.is_available() and cfg.get("optical_flow", {}).get("raft_gpu", False) else "cpu"
            model.to(self.device).eval()
            self.model = model
            self.torch = torch
            self.available = True
        except Exception as exc:
            self.reason = f"raft_unavailable:{type(exc).__name__}:{exc}"

    def refine_bgr(self, prev_bgr: np.ndarray, cur_bgr: np.ndarray) -> np.ndarray | None:
        """Return optical flow (H,W,2) in pixels for BGR crops, or None when unavailable."""
        if not self.available or self.model is None or self.torch is None:
            return None
        try:
            torch = self.torch
            def prep(img):
                rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
                h, w = rgb.shape[:2]
                h8, w8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8
                pad = np.zeros((h8, w8, 3), np.float32)
                pad[:h, :w] = rgb
                return torch.from_numpy(pad.transpose(2, 0, 1)[None]).to(self.device)
            with torch.no_grad():
                out = self.model(prep(prev_bgr), prep(cur_bgr), num_flow_updates=4)[-1][0]
                flow = out.permute(1, 2, 0).detach().cpu().numpy()
            return flow[:prev_bgr.shape[0], :prev_bgr.shape[1]]
        except Exception:
            return None

    def refine(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
        p = cv.cvtColor(prev_gray, cv.COLOR_GRAY2BGR)
        c = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
        return self.refine_bgr(p, c)


class LocalOpticalFlow:
    def __init__(self, cfg: dict[str, Any], fps: float | None = None):
        of = cfg.get("optical_flow", {})
        self.cfg = cfg
        self.enabled = bool(of.get("enabled", True))
        self.size = int(of.get("align_size", 128))
        self.fps = float(fps or cfg.get("media", {}).get("fps_fallback", 30.0))
        primary = str(of.get("primary", "dis")).lower()
        self.method = "farneback"
        self.dis = None
        self.tvl1 = None
        self.available = bool(hasattr(cv, "DISOpticalFlow_create") or hasattr(cv, "calcOpticalFlowFarneback"))
        if primary in ("dis", "tv_l1"):
            if primary == "dis" and hasattr(cv, "DISOpticalFlow_create"):
                self.method = "dis"
                self.dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
            elif primary == "tv_l1" and hasattr(cv, "optflow") and hasattr(cv.optflow, "DualTVL1OpticalFlow_create"):
                try:
                    self.method = "tv_l1"
                    self.tvl1 = cv.optflow.DualTVL1OpticalFlow_create()
                except Exception:
                    self.method = "farneback"
            elif hasattr(cv, "DISOpticalFlow_create"):
                # Requested tv_l1 missing -> use DIS, never silently degrade to fake data.
                self.method = "dis"
                self.dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
                self.primary_fallback_reason = "requested_tv_l1_unavailable_using_dis"
            else:
                self.method = "farneback"
        self.raft = RAFTRefiner(cfg)
        self.use_raft_in_scan = bool(of.get("use_raft_in_scan", False))
        self.prev: dict[str, tuple[int, np.ndarray]] = {}
        self.prev_bgr: dict[str, np.ndarray] = {}
        self.current_shot = -1

    def reset_shot(self, shot_id: int) -> None:
        if shot_id != self.current_shot:
            self.prev.clear()
            self.prev_bgr.clear()
            self.current_shot = shot_id

    def _flow(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        if self.method == "dis" and self.dis is not None:
            return self.dis.calc(prev_gray, gray, None)
        if self.method == "tv_l1" and self.tvl1 is not None:
            return self.tvl1.calc(prev_gray, gray, None)
        return cv.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    def refine_candidate_pair(self, prev_bgr: np.ndarray, cur_bgr: np.ndarray,
                              size: int | None = None) -> np.ndarray | None:
        """RAFTSmall refinement helper for suspicious candidate events (returns HxWx2 or None)."""
        if not self.raft.available:
            return None
        s = size or self.size
        a = cv.resize(prev_bgr, (s, s), interpolation=cv.INTER_AREA)
        b = cv.resize(cur_bgr, (s, s), interpolation=cv.INTER_AREA)
        return self.raft.refine_bgr(a, b)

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
            flow_method_used = self.method
            if self.use_raft_in_scan and self.raft.available:
                # Crop aligned BGR for optional RAFT review; fallback to DIS if model fails.
                prev_bgr = self.prev_bgr.get(pid)
                cur_bgr = _aligned_crop_bgr(frame, bbox, self.size)
                if prev_bgr is not None:
                    rflow = self.raft.refine_bgr(prev_bgr, cur_bgr)
                    if rflow is not None and rflow.shape[:2] == flow.shape[:2]:
                        flow = rflow
                        flow_method_used = "raft_small"
                self.prev_bgr[pid] = cur_bgr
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
                method=flow_method_used, rigid_compensated=True, regions=regions,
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
                "primary_fallback_reason": getattr(self, "primary_fallback_reason", None),
                "rigid_compensation": "translational_median_on_aligned_crop",
                "raft_available": self.raft.available, "raft_reason": self.raft.reason,
                "use_raft_in_scan": self.use_raft_in_scan,
                "raft_refine_scope": "optional_candidate_pair_via_refine_candidate_pair"}
