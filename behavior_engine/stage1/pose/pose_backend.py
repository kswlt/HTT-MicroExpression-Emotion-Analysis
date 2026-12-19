"""Body pose perception: MediaPipe Pose fallback + optional RTMPose/rtmlib adapter."""
from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np

from ...core.schemas import PoseObservation

_MP_POSE_NAMES = {
    0: "nose", 2: "left_eye", 5: "right_eye", 7: "left_ear", 8: "right_ear",
    11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist", 23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee", 27: "left_ankle", 28: "right_ankle",
}


class MediaPipePoseBackend:
    name = "mediapipe_pose"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.available = False
        self.reason = None
        self.pose = None
        try:
            import mediapipe as mp
            if not hasattr(mp, "solutions"):
                self.reason = "mediapipe_solutions_not_available"
                return
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=int(cfg.get("pose", {}).get("model_complexity", 0)),
                min_detection_confidence=float(cfg.get("pose", {}).get("min_detection_confidence", 0.4)),
                min_tracking_confidence=0.4,
            )
            self.available = True
        except Exception as exc:
            self.reason = f"unavailable:{type(exc).__name__}:{exc}"

    def close(self) -> None:
        if self.pose is not None:
            try:
                self.pose.close()
            except Exception:
                pass

    def _process_crop(self, crop: np.ndarray, frame_idx: int, pts_sec: float,
                      person_id: str, shot_id: int, offset: tuple[int, int]) -> PoseObservation | None:
        if not self.available or self.pose is None or crop.size == 0:
            return None
        res = self.pose.process(cv.cvtColor(crop, cv.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            return None
        ox, oy = offset
        h, w = crop.shape[:2]
        kps: dict[str, list[float]] = {}
        for idx, name in _MP_POSE_NAMES.items():
            lm = res.pose_landmarks.landmark[idx]
            kps[name] = [round(ox + lm.x * w, 2), round(oy + lm.y * h, 2),
                         round(lm.z * w, 4), round(float(lm.visibility), 4)]
        angles: dict[str, float | None] = {}
        def angle(a: str, b: str, c: str) -> float | None:
            if not all(k in kps for k in (a, b, c)):
                return None
            va = np.array(kps[a][:2]) - np.array(kps[b][:2])
            vc = np.array(kps[c][:2]) - np.array(kps[b][:2])
            denom = float(np.linalg.norm(va) * np.linalg.norm(vc))
            if denom < 1e-6:
                return None
            cosv = float(np.clip(np.dot(va, vc) / denom, -1.0, 1.0))
            return round(math.degrees(math.acos(cosv)), 2)
        angles["left_elbow"] = angle("left_shoulder", "left_elbow", "left_wrist")
        angles["right_elbow"] = angle("right_shoulder", "right_elbow", "right_wrist")
        torso_lean = None
        if all(k in kps for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")):
            sh = (np.array(kps["left_shoulder"][:2]) + np.array(kps["right_shoulder"][:2])) / 2
            hip = (np.array(kps["left_hip"][:2]) + np.array(kps["right_hip"][:2])) / 2
            vec = sh - hip
            torso_lean = round(float(math.degrees(math.atan2(vec[0], -vec[1]))), 2) if np.linalg.norm(vec) > 1e-6 else None
        vis = [v[3] for v in kps.values()]
        quality = round(float(np.clip(np.mean(vis), 0, 1)), 4)
        return PoseObservation(
            frame_index=frame_idx, pts_sec=pts_sec, person_id=person_id, shot_id=shot_id,
            keypoints=kps, joint_angles=angles, torso_lean_deg=torso_lean,
            shoulder_raise=None, head_turn_deg=None, quality_score=quality,
            metadata={"backend": self.name, "crop_offset": list(offset)},
        ).validate()

    def process(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], shot_id: int) -> list[PoseObservation]:
        if not self.available:
            return []
        h, w = frame.shape[:2]
        out: list[PoseObservation] = []
        use_tracks = tracks or [{"person_id": "unknown", "bbox": (0, 0, w, h)}]
        for tr in use_tracks:
            x0, y0, x1, y1 = [float(v) for v in tr["bbox"]]
            pad = 0.1 * max(x1 - x0, y1 - y0, 1.0)
            xa, ya = int(max(0, x0 - pad)), int(max(0, y0 - pad))
            xb, yb = int(min(w, x1 + pad)), int(min(h, y1 + pad))
            obs = self._process_crop(frame[ya:yb, xa:xb], frame_idx, pts_sec,
                                     tr["person_id"], shot_id, (xa, ya))
            if obs:
                out.append(obs)
        return out


class RTMPoseBackend:
    name = "rtmpose"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.available = False
        self.reason = None
        self.model = None
        pose_cfg = cfg.get("pose", {})
        try:
            from rtmlib import RTMPose
            onnx_dir = pose_cfg.get("onnx_dir")
            if not onnx_dir:
                self.reason = "rtmpose_onnx_dir_not_configured"
                return
            self.model = RTMPose(onnx_model=str(onnx_dir), mode=pose_cfg.get("device", "cpu"))
            self.available = True
        except Exception as exc:
            self.reason = f"unavailable:{type(exc).__name__}:{exc}"

    def process(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], shot_id: int) -> list[PoseObservation]:
        if not self.available or self.model is None:
            return []
        try:
            keypoints, scores = self.model(frame)
            out = []
            for k in range(len(keypoints)):
                kps = {f"kp_{j:02d}": [float(keypoints[k][j][0]), float(keypoints[k][j][1]), 0.0,
                                       float(scores[k][j])] for j in range(len(keypoints[k]))}
                pid = tracks[k]["person_id"] if k < len(tracks) else "unknown"
                out.append(PoseObservation(frame_index=frame_idx, pts_sec=pts_sec, person_id=pid,
                                           shot_id=shot_id, keypoints=kps,
                                           quality_score=float(np.mean(scores[k])) if len(scores[k]) else None,
                                           metadata={"backend": self.name}).validate())
            return out
        except Exception:
            return []


class PosePerceiver:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.enabled = bool(cfg.get("pose", {}).get("enabled", True))
        self.backend = None
        self.backend_reason = None
        if self.enabled:
            backend = cfg.get("pose", {}).get("backend", "rtmpose")
            if backend == "rtmpose":
                r = RTMPoseBackend(cfg)
                if r.available:
                    self.backend = r
                else:
                    self.backend_reason = r.reason
            if self.backend is None and cfg.get("pose", {}).get("fallback_backend", "mediapipe_pose") == "mediapipe_pose":
                mp = MediaPipePoseBackend(cfg)
                if mp.available:
                    self.backend = mp
                else:
                    self.backend_reason = f"{self.backend_reason}; {mp.reason}"

    def process(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], shot_id: int) -> list[PoseObservation]:
        if self.backend is None:
            return []
        return self.backend.process(frame, frame_idx, pts_sec, tracks, shot_id)

    def close(self) -> None:
        if self.backend is not None and hasattr(self.backend, "close"):
            self.backend.close()

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "backend": self.backend.name if self.backend else "unavailable",
                "reason": self.backend_reason}
