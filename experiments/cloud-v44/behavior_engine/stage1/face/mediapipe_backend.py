"""Face perception: MediaPipe Face Landmarker backend with OpenCV Haar fallback.

MediaPipe output stores 52 blendshape coefficients with explicit
`blendshapes_are_facs=False`; they are never labelled as FACS AUs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from ...core.schemas import FaceObservation
from ..tracking.tracker import Detection, SimpleIouTracker, iou


def _quality(raw_yaw: float | None, face_px: float | None, blur: float | None,
             cfg: dict[str, Any]) -> tuple[bool, float, list[str]]:
    q = cfg.get("face", {}).get("quality", {})
    min_px = float(q.get("min_face_px", 60.0))
    max_yaw = float(q.get("max_abs_yaw", 35.0))
    min_blur = float(q.get("min_laplacian_var", 35.0))
    reasons = []
    valid = True
    if face_px is None or not np.isfinite(face_px) or face_px < min_px:
        valid = False
        reasons.append("small_face")
    if raw_yaw is not None and np.isfinite(raw_yaw) and abs(raw_yaw) > max_yaw:
        valid = False
        reasons.append("large_profile")
    if blur is None or not np.isfinite(blur) or blur < min_blur:
        valid = False
        reasons.append("blur")
    if not valid:
        return False, 0.0, reasons or ["invalid"]
    s_px = float(np.clip((face_px - min_px) / max(min_px * 1.5, 1e-6), 0, 1))
    s_yaw = 1.0 if raw_yaw is None else float(np.clip(1.0 - abs(raw_yaw) / max(max_yaw, 1e-6), 0, 1))
    s_blur = float(np.clip((blur - min_blur) / max(min_blur * 2.0, 1e-6), 0, 1))
    score = float(np.clip(0.35 + 0.65 * (0.35 * s_px + 0.35 * s_yaw + 0.30 * s_blur), 0, 1))
    return True, score, ["ok"]


class HaarFaceBackend:
    name = "opencv_haar"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.available = False
        self.reason = None
        self.tracker = SimpleIouTracker(iou_threshold=0.25, max_missed=6)
        self.shot_id = -1
        cascade_path = str(Path(cv.data.haarcascades) / "haarcascade_frontalface_default.xml")
        try:
            self.cascade = cv.CascadeClassifier(cascade_path)
            self.available = not self.cascade.empty()
            if not self.available:
                self.reason = "haar_cascade_empty"
        except Exception as exc:
            self.cascade = None
            self.reason = f"haar_unavailable:{exc}"

    def _detect(self, frame: np.ndarray) -> list[Detection]:
        if not self.available:
            return []
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        scale = min(1.0, 960.0 / max(w, 1))
        small = cv.resize(gray, (int(w * scale), int(h * scale))) if scale < 1 else gray
        faces = self.cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        out = []
        for x, y, bw, bh in faces:
            out.append(Detection((x / scale, y / scale, (x + bw) / scale, (y + bh) / scale), None))
        return out

    def analyze(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], shot_id: int) -> tuple[list[FaceObservation], list[dict[str, Any]]]:
        if self.shot_id != shot_id:
            self.tracker.reset_for_shot(shot_id)
            self.shot_id = shot_id
        dets = self._detect(frame)
        face_tracks = self.tracker.update(dets, frame_idx)
        synthetic: list[dict[str, Any]] = []
        observations: list[FaceObservation] = []
        # Build face candidates and link them to person tracks by IoU when possible.
        used_face_ids = set()
        final_candidates: list[tuple[dict[str, Any], dict[str, Any] | None, tuple[float, float, float, float] | None]] = []
        for tr in tracks:
            best = None
            best_iou = 0.0
            for ft in face_tracks:
                if ft["track_id"] in used_face_ids:
                    continue
                sc = iou(tuple(tr["bbox"]), tuple(ft["bbox"]))
                if sc > best_iou:
                    best_iou, best = sc, ft
            if best is not None and best_iou >= 0.15:
                used_face_ids.add(best["track_id"])
                final_candidates.append((tr, best, tuple(best["bbox"])))
            else:
                final_candidates.append((tr, None, tuple(tr["bbox"])))
        for ft in face_tracks:
            if ft["track_id"] in used_face_ids:
                continue
            tid = int(ft["track_id"])
            pid = f"p_s{shot_id:03d}_f{tid:03d}"
            fake_track = {
                "person_id": pid, "track_id": -tid, "shot_id": shot_id,
                "frame_index": frame_idx, "pts_sec": pts_sec,
                "bbox": tuple(ft["bbox"]), "tracking_confidence": ft.get("confidence"),
                "source": self.name,
            }
            synthetic.append(fake_track)
            final_candidates.append((fake_track, ft, tuple(ft["bbox"])))

        for tr, ft, bbox in final_candidates:
            if bbox is None:
                f = FaceObservation(
                    frame_index=frame_idx, pts_sec=pts_sec, person_id=tr["person_id"],
                    shot_id=shot_id, valid=False, quality_score=0.0, quality_reasons=["no_face"],
                    metadata={"bbox": list(tr["bbox"]), "face_backend": self.name},
                ).validate()
                observations.append(f)
                continue
            x0, y0, x1, y1 = bbox
            h, w = frame.shape[:2]
            x0, y0 = int(max(0, x0)), int(max(0, y0))
            x1, y1 = int(min(w, x1)), int(min(h, y1))
            crop = frame[y0:y1, x0:x1]
            blur = float(cv.Laplacian(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), cv.CV_64F).var()) if crop.size else 0.0
            face_px = float(x1 - x0)
            valid, score, reasons = _quality(None, face_px, blur, self.cfg)
            f = FaceObservation(
                frame_index=frame_idx, pts_sec=pts_sec, person_id=tr["person_id"],
                shot_id=shot_id, valid=valid, quality_score=round(score, 4),
                occluded=bool(not valid and "blur" in reasons), blur_laplacian=round(blur, 3),
                quality_reasons=reasons,
                metadata={"bbox": [float(x0), float(y0), float(x1), float(y1)],
                          "face_backend": self.name, "face_px": face_px},
            ).validate()
            observations.append(f)
        return observations, synthetic


class MediaPipeFaceBackend:
    name = "mediapipe"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.available = False
        self.reason = None
        self.detector = None
        self.mp = None
        self.landmark_buffer: dict[str, np.ndarray] = {}
        self.max_faces = max(1, int(cfg.get("face", {}).get("max_faces", 3)))
        self.face_tracker = SimpleIouTracker(iou_threshold=0.25, max_missed=8)
        self.current_shot = -1
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            model_path = Path(self.cfg.get("face", {}).get("model_path", "models/face_landmarker.task"))
            if not model_path.is_absolute():
                model_path = Path(__file__).resolve().parents[3] / model_path
            if not model_path.is_file():
                self.reason = f"model_missing:{model_path}"
                return
            opt = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
                num_faces=self.max_faces,
                min_face_detection_confidence=float(self.cfg.get("face", {}).get("min_detection_confidence", 0.35)),
                min_face_presence_confidence=0.4,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self.detector = vision.FaceLandmarker.create_from_options(opt)
            self.mp = mp
            self.available = True
        except Exception as exc:
            self.reason = f"unavailable:{type(exc).__name__}:{exc}"

    def close(self) -> None:
        if self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None

    def _face_obs(self, res: Any, idx: int, frame: np.ndarray, frame_idx: int,
                  pts_sec: float, pid: str, shot_id: int,
                  offset: tuple[int, int], crop_w: int, crop_h: int) -> FaceObservation | None:
        if idx >= len(res.face_landmarks):
            return None
        lm = res.face_landmarks[idx]
        ox, oy = offset
        arr = np.array([(ox + v.x * crop_w, oy + v.y * crop_h, v.z * crop_w) for v in lm], dtype=np.float32)
        key = f"{pid}__{frame_idx}"
        self.landmark_buffer[key] = arr
        bs = {}
        try:
            bs = {k.category_name: float(k.score) for k in res.face_blendshapes[idx]}
        except Exception:
            pass
        yaw = pitch = roll = None
        try:
            R = np.asarray(res.facial_transformation_matrixes[idx])[:3, :3].astype(float)
            pitch, yaw, roll = [float(x) for x in Rotation.from_matrix(R).as_euler("xyz", degrees=True)]
        except Exception:
            pass
        h, w = frame.shape[:2]
        fx0, fy0 = float(arr[:, 0].min()), float(arr[:, 1].min())
        fx1, fy1 = float(arr[:, 0].max()), float(arr[:, 1].max())
        face_crop = frame[int(max(0, fy0)):int(min(h, fy1)), int(max(0, fx0)):int(min(w, fx1))]
        blur = float(cv.Laplacian(cv.cvtColor(face_crop, cv.COLOR_BGR2GRAY), cv.CV_64F).var()) if face_crop.size else 0.0
        face_px = max(fx1 - fx0, fy1 - fy0)
        valid, score, reasons = _quality(yaw, face_px, blur, self.cfg)
        return FaceObservation(
            frame_index=frame_idx, pts_sec=pts_sec, person_id=pid,
            shot_id=shot_id, valid=valid, quality_score=round(score, 4),
            occluded=bool(not valid and ("blur" in reasons or abs(yaw or 0) > 65)),
            blur_laplacian=round(blur, 3), yaw=None if yaw is None else round(yaw, 3),
            pitch=None if pitch is None else round(pitch, 3),
            roll=None if roll is None else round(roll, 3),
            landmarks_ref=f"stage1/face_landmarks.npz#{key}",
            blendshapes=bs, quality_reasons=reasons, blendshapes_are_facs=False,
            metadata={"bbox": [fx0, fy0, fx1, fy1], "face_backend": self.name,
                      "face_px": face_px},
        ).validate()

    def analyze(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], shot_id: int) -> tuple[list[FaceObservation], list[dict[str, Any]]]:
        if not self.available or self.detector is None:
            return [], []
        if self.current_shot != shot_id:
            self.face_tracker.reset_for_shot(shot_id)
            self.current_shot = shot_id
        h, w = frame.shape[:2]
        observations: list[FaceObservation] = []
        synthetic: list[dict[str, Any]] = []

        # Auto multi-face mode when no person tracks were supplied: one full-frame detect gives all faces.
        if not tracks:
            res = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                     data=cv.cvtColor(frame, cv.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                return [], []
            dets: list[Detection] = []
            face_bboxes: list[tuple[float, float, float, float]] = []
            for lm in res.face_landmarks:
                pts = np.array([(v.x * w, v.y * h) for v in lm], dtype=np.float32)
                bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                        float(pts[:, 0].max()), float(pts[:, 1].max()))
                face_bboxes.append(bbox)
                dets.append(Detection(bbox, None, None))
            ftracks = self.face_tracker.update(dets, frame_idx)
            for k, bbox in enumerate(face_bboxes):
                best_tid = None
                best_iou = -1.0
                for ft in ftracks:
                    sc = iou(bbox, tuple(ft["bbox"]))
                    if sc > best_iou:
                        best_iou = sc
                        best_tid = int(ft["track_id"])
                if best_tid is None:
                    continue
                pid = f"p_s{shot_id:03d}_mp{best_tid:03d}"
                syn = {
                    "person_id": pid, "track_id": -best_tid, "shot_id": shot_id,
                    "frame_index": frame_idx, "pts_sec": pts_sec, "bbox": bbox,
                    "tracking_confidence": None, "source": self.name,
                }
                synthetic.append(syn)
                obs = self._face_obs(res, k, frame, frame_idx, pts_sec, pid, shot_id, (0, 0), w, h)
                if obs is not None:
                    observations.append(obs)
            return observations, synthetic

        # Per-track crop mode when person tracking is enabled.
        for tr in tracks:
            x0, y0, x1, y1 = [float(x) for x in tr["bbox"]]
            pad = 0.25 * max(x1 - x0, y1 - y0, 1.0)
            xa, ya = int(max(0, x0 - pad)), int(max(0, y0 - pad))
            xb, yb = int(min(w, x1 + pad)), int(min(h, y1 + pad))
            crop = frame[ya:yb, xa:xb]
            if crop.size == 0:
                continue
            rgb = cv.cvtColor(crop, cv.COLOR_BGR2RGB)
            res = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
            if not res.face_landmarks:
                observations.append(FaceObservation(
                    frame_index=frame_idx, pts_sec=pts_sec, person_id=tr["person_id"],
                    shot_id=shot_id, valid=False, quality_score=0.0,
                    quality_reasons=["no_face"],
                    metadata={"bbox": [x0, y0, x1, y1], "face_backend": self.name}).validate())
                continue
            obs = self._face_obs(res, 0, frame, frame_idx, pts_sec, tr["person_id"],
                                 shot_id, (xa, ya), xb - xa, yb - ya)
            if obs is not None:
                observations.append(obs)
        return observations, []


class FacePerceiver:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.enabled = bool(cfg.get("face", {}).get("enabled", True))
        self.backend = None
        self.backend_reason = None
        if self.enabled:
            preferred = cfg.get("face", {}).get("backend", "mediapipe")
            if preferred == "mediapipe":
                mp = MediaPipeFaceBackend(cfg)
                if mp.available:
                    self.backend = mp
                else:
                    self.backend_reason = mp.reason
            if self.backend is None and cfg.get("face", {}).get("fallback_backend", "opencv_haar") == "opencv_haar":
                haar = HaarFaceBackend(cfg)
                if haar.available:
                    self.backend = haar
                else:
                    self.backend_reason = f"{self.backend_reason}; {haar.reason}"

    @property
    def name(self) -> str:
        return self.backend.name if self.backend else "unavailable"

    def analyze(self, frame: np.ndarray, frame_idx: int, pts_sec: float,
                tracks: list[dict[str, Any]], shot_id: int) -> tuple[list[FaceObservation], list[dict[str, Any]]]:
        if self.backend is None:
            return [], []
        return self.backend.analyze(frame, frame_idx, pts_sec, tracks, shot_id)

    def close(self) -> None:
        if self.backend is not None and hasattr(self.backend, "close"):
            self.backend.close()

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "backend": self.name,
                "reason": self.backend_reason,
                "blendshapes_are_facs": False}
