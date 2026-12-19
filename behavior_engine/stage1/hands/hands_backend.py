"""Hand perception: MediaPipe Hands adapter with observable face-contact detection."""
from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np

from ...core.schemas import BBox, HandObservation


class MediaPipeHandsBackend:
    name = "mediapipe_hands"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.available = False
        self.reason = None
        self.hands = None
        self.prev_centroids: dict[str, tuple[int, np.ndarray]] = {}
        try:
            import mediapipe as mp
            if not hasattr(mp, "solutions"):
                self.reason = "mediapipe_solutions_not_available"
                return
            h = cfg.get("hands", {})
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=int(h.get("max_num_hands", 2)),
                model_complexity=int(h.get("model_complexity", 0)),
                min_detection_confidence=float(h.get("min_detection_confidence", 0.4)),
                min_tracking_confidence=0.4,
            )
            self.available = True
        except Exception as exc:
            self.reason = f"unavailable:{type(exc).__name__}:{exc}"

    def close(self) -> None:
        if self.hands is not None:
            try:
                self.hands.close()
            except Exception:
                pass

    def process(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], faces: list[Any], shot_id: int) -> list[HandObservation]:
        if not self.available or self.hands is None:
            return []
        h, w = frame.shape[:2]
        res = self.hands.process(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return []
        face_boxes = []
        for f in faces:
            b = (f.metadata or {}).get("bbox")
            if b:
                face_boxes.append((f.person_id, tuple(float(x) for x in b)))
        if not face_boxes:
            face_boxes = [(tr["person_id"], tuple(float(x) for x in tr["bbox"])) for tr in tracks]
        touch_ratio = float(self.cfg.get("hands", {}).get("face_contact_distance_ratio", 0.35))
        out = []
        for hi, hand_lm in enumerate(res.multi_hand_landmarks):
            pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in hand_lm.landmark], dtype=float)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            centroid = pts[:, :2].mean(axis=0)
            handed = None
            try:
                handed = res.multi_handedness[hi].classification[0].label
            except Exception:
                pass
            # Assign to nearest person face bbox center / overlap.
            pid = "unknown"
            best_dist = float("inf")
            touching = None
            for cand_pid, b in face_boxes:
                bc = np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])
                face_size = max(b[2] - b[0], b[3] - b[1], 1.0)
                dist = float(np.linalg.norm(centroid - bc))
                if dist < best_dist:
                    best_dist = dist
                    pid = cand_pid
                # Contact if any hand landmark inside expanded face bbox.
                margin = touch_ratio * face_size
                inside = ((pts[:, 0] >= b[0] - margin) & (pts[:, 0] <= b[2] + margin) &
                          (pts[:, 1] >= b[1] - margin) & (pts[:, 1] <= b[3] + margin))
                if inside.any():
                    touching = True
            speed = None
            prev = self.prev_centroids.get(pid)
            if prev is not None and prev[0] == frame_idx - 1:
                speed = float(np.linalg.norm(centroid - prev[1]))
            self.prev_centroids[pid] = (frame_idx, centroid)
            out.append(HandObservation(
                frame_index=frame_idx, pts_sec=pts_sec, person_id=pid, shot_id=shot_id,
                handedness=handed, landmarks=[[round(float(v), 3) for v in row] for row in pts],
                bbox=BBox(float(x0), float(y0), float(x1), float(y1)),
                touching_face=touching, motion_speed=None if speed is None else round(speed, 4),
                quality_score=1.0, metadata={"backend": self.name},
            ).validate())
        return out


class HandsPerceiver:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.enabled = bool(cfg.get("hands", {}).get("enabled", True))
        self.backend = None
        self.backend_reason = None
        if self.enabled and cfg.get("hands", {}).get("backend", "mediapipe_hands") == "mediapipe_hands":
            b = MediaPipeHandsBackend(cfg)
            if b.available:
                self.backend = b
            else:
                self.backend_reason = b.reason

    def process(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], faces: list[Any], shot_id: int) -> list[HandObservation]:
        if self.backend is None:
            return []
        return self.backend.process(frame, frame_idx, pts_sec, tracks, faces, shot_id)

    def close(self) -> None:
        if self.backend is not None and hasattr(self.backend, "close"):
            self.backend.close()

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "backend": self.backend.name if self.backend else "unavailable",
                "reason": self.backend_reason}
