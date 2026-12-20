"""Person detection & tracking. YOLO+ByteTrack when available; conservative IoU/HOG fallback."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ...core.schemas import BBox, PersonTrack, TimeRange


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float | None = None
    track_id: int | None = None


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-9))


class YoloByteTrackBackend:
    name = "yolo_bytetrack"

    def __init__(self, cfg: dict[str, Any]):
        t = cfg.get("tracking", {})
        self.model_path = Path(t.get("model_path", "models/yolo11n.pt"))
        if not self.model_path.is_absolute():
            self.model_path = Path(__file__).resolve().parents[3] / self.model_path
        self.conf = float(t.get("confidence", 0.25))
        self.available = False
        self.model = None
        self.reason = None
        try:
            if not self.model_path.is_file():
                self.reason = f"model_missing:{self.model_path}"
                return
            from ultralytics import YOLO
            self.model = YOLO(str(self.model_path))
            self.available = True
        except Exception as exc:
            self.reason = f"unavailable:{type(exc).__name__}:{exc}"

    def detect(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        if not self.available or self.model is None:
            return []
        res = self.model.track(frame, persist=True, classes=[0], conf=self.conf,
                               tracker="bytetrack.yaml", verbose=False)
        out: list[Detection] = []
        if not res:
            return out
        boxes = getattr(res[0], "boxes", None)
        if boxes is None:
            return out
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        conf = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        ids = boxes.id
        if ids is not None:
            ids = ids.cpu().numpy() if hasattr(ids, "cpu") else np.asarray(ids)
        for k in range(len(xyxy)):
            tid = int(ids[k]) if ids is not None else None
            out.append(Detection(tuple(float(x) for x in xyxy[k]), float(conf[k]), tid))
        return out


class HogPersonBackend:
    name = "opencv_hog"

    def __init__(self, cfg: dict[str, Any]):
        t = cfg.get("tracking", {})
        self.max_width = int(t.get("hog_max_width", 480))
        self.scale = float(t.get("hog_scale", 1.06))
        self.stride = int(t.get("hog_interval_frames", 3))
        self.available = hasattr(cv, "HOGDescriptor")
        self.reason = None if self.available else "opencv_hog_unavailable"
        self.hog = cv.HOGDescriptor()
        self.hog.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector()) if self.available else None

    def detect(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        if not self.available:
            return []
        if self.stride > 1 and frame_idx % self.stride != 0:
            return []
        h, w = frame.shape[:2]
        scale = min(1.0, self.max_width / max(w, 1))
        small = cv.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        try:
            rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=self.scale)
        except Exception:
            return []
        out = []
        for rect, wt in zip(rects, weights if weights is not None else []):
            x, y, bw, bh = [float(v) / scale for v in rect]
            ww = float(wt[0] if hasattr(wt, "__len__") else wt)
            if ww >= 0.2:
                out.append(Detection((x, y, x + bw, y + bh), float(min(1.0, ww))))
        return out


class SimpleIouTracker:
    """Per-shot IoU tracker with explicit ID reset at cuts."""
    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 8):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: dict[int, dict[str, Any]] = {}
        self.next_id = 1
        self.shot_id = -1

    def reset_for_shot(self, shot_id: int) -> None:
        if shot_id != self.shot_id:
            self.tracks.clear()
            self.next_id = 1
            self.shot_id = shot_id

    def update(self, detections: list[Detection], frame_idx: int) -> list[dict[str, Any]]:
        # Backends like ByteTrack may provide native IDs.
        used_dets: set[int] = set()
        for tid, det in [(d.track_id, d) for d in detections if d.track_id is not None]:
            if tid not in self.tracks:
                self.next_id = max(self.next_id, int(tid) + 1)
            self.tracks[int(tid)] = {"bbox": det.bbox, "confidence": det.confidence,
                                     "last_frame": frame_idx, "missed": 0, "track_id": int(tid)}
            used_dets.add(id(det))
        remaining_tracks = [t for t in self.tracks.values() if t.get("last_frame") != frame_idx]
        remaining_tracks.sort(key=lambda t: t["track_id"])
        unmatched_dets = [d for d in detections if id(d) not in used_dets]
        matching: list[tuple[float, dict, Detection]] = []
        for tr in remaining_tracks:
            for det in unmatched_dets:
                score = iou(tr["bbox"], det.bbox)
                if score >= self.iou_threshold:
                    matching.append((score, tr, det))
        matching.sort(key=lambda x: -x[0])
        used_tracks: set[int] = set()
        used_det_ids: set[int] = set()
        for score, tr, det in matching:
            if tr["track_id"] in used_tracks or id(det) in used_det_ids:
                continue
            tr["bbox"] = det.bbox
            tr["confidence"] = det.confidence
            tr["last_frame"] = frame_idx
            tr["missed"] = 0
            used_tracks.add(tr["track_id"])
            used_det_ids.add(id(det))
        for det in unmatched_dets:
            if id(det) in used_det_ids:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"bbox": det.bbox, "confidence": det.confidence,
                                "last_frame": frame_idx, "missed": 0, "track_id": tid}
        # Age unmatched tracks; remove stale.
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tr["last_frame"] != frame_idx:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    del self.tracks[tid]
        return [dict(t) for t in sorted(self.tracks.values(), key=lambda x: x["track_id"])]


class PersonTracker:
    """Per-shot tracking with conservative identity: cross-shot IDs are never force-merged."""
    def __init__(self, cfg: dict[str, Any]):
        t = cfg.get("tracking", {})
        self.enabled = bool(t.get("enabled", True))
        self.backend = None
        self.backend_reason = None
        self.backend_name = "none"
        self.tracker = SimpleIouTracker(float(t.get("iou_threshold", 0.25)),
                                        int(t.get("max_missed_frames", 8)))
        if self.enabled:
            yolo = YoloByteTrackBackend(cfg)
            if yolo.available:
                self.backend = yolo
                self.backend_name = yolo.name
            else:
                self.backend_reason = yolo.reason
                if t.get("fallback_backend", "opencv_hog") == "opencv_hog":
                    hog = HogPersonBackend(cfg)
                    if hog.available:
                        self.backend = hog
                        self.backend_name = hog.name
                    else:
                        self.backend_reason = f"{self.backend_reason}; {hog.reason}"

    def process_frame(self, frame: np.ndarray, frame_idx: int, shot_id: int, pts_sec: float) -> list[dict[str, Any]]:
        if not self.enabled or self.backend is None:
            return []
        self.tracker.reset_for_shot(shot_id)
        dets = self.backend.detect(frame, frame_idx)
        tracks = self.tracker.update(dets, frame_idx)
        out = []
        for tr in tracks:
            tid = int(tr["track_id"])
            x0, y0, x1, y1 = tr["bbox"]
            out.append({
                "person_id": f"p_s{shot_id:03d}_t{tid:03d}",
                "track_id": tid, "shot_id": shot_id, "frame_index": frame_idx,
                "pts_sec": pts_sec,
                "bbox": (float(x0), float(y0), float(x1), float(y1)),
                "tracking_confidence": tr.get("confidence"),
                "source": self.backend_name,
            })
        return out

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "backend": self.backend_name,
                "backend_reason": self.backend_reason,
                "cross_shot_identity": "conservative_keep_separate"}


def aggregate_tracks(records: list[dict[str, Any]]) -> list[PersonTrack]:
    by_person: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_person.setdefault(r["person_id"], []).append(r)
    out: list[PersonTrack] = []
    for pid, rows in sorted(by_person.items()):
        rows.sort(key=lambda x: x["frame_index"])
        bboxes = np.array([r["bbox"] for r in rows], dtype=float)
        bbox_med = np.median(bboxes, axis=0)
        confs = [r.get("tracking_confidence") for r in rows if r.get("tracking_confidence") is not None]
        out.append(PersonTrack(
            person_id=pid,
            track_id=int(rows[0]["track_id"]),
            shot_id=int(rows[0]["shot_id"]),
            bbox=BBox(float(bbox_med[0]), float(bbox_med[1]), float(bbox_med[2]), float(bbox_med[3]),
                      float(np.median(confs)) if confs else None),
            tracking_confidence=float(np.median(confs)) if confs else None,
            cross_shot_linked=False,
            identity_link_confidence=None,
            time_range=TimeRange(float(rows[0]["pts_sec"]), float(rows[-1]["pts_sec"])),
            metadata={"frames_count": len(rows),
                      "source": rows[0].get("source"),
                      "identity_policy": "per_shot_separate_unless_future_verified_linking"},
        ).validate())
    return out
