"""Automatic shot cut detection on PTS timeline with optional manual shots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ...core.schemas import Shot, TimeRange


def _max_pts(meta: Any, frame_count: int) -> float:
    if meta.frames:
        return float(meta.frames[-1].pts_sec)
    fps = meta.fps_nominal or 30.0
    return max(0.0, (frame_count - 1) / fps)


class ShotDetectorV2:
    def __init__(self, cfg: dict[str, Any]):
        s = cfg.get("shots") or cfg.get("video", {}).get("shots", {})
        self.enabled = bool(s.get("enabled", True))
        self.threshold = float(s.get("threshold", 0.34))
        self.pw = float(s.get("pixel_diff_weight", 0.55))
        self.hw = float(s.get("histogram_weight", 0.45))
        self.min_shot_frames = int(s.get("min_shot_frames", 6))
        self.prev_gray = None
        self.prev_hist = None

    def score(self, frame: np.ndarray) -> float:
        small = cv.resize(frame, (64, 36), interpolation=cv.INTER_AREA)
        hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
        hist = cv.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv.NORM_L1)
        gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype(np.float32)
        if self.prev_gray is None:
            self.prev_gray, self.prev_hist = gray, hist
            return 0.0
        diff = min(1.0, float(np.mean(np.abs(gray - self.prev_gray))) / 60.0)
        hist_dist = min(1.0, float(cv.compareHist(self.prev_hist, hist, cv.HISTCMP_BHATTACHARYYA)))
        self.prev_gray, self.prev_hist = gray, hist
        return float(np.clip(self.pw * diff + self.hw * hist_dist, 0.0, 1.0))


def build_shots(shot_ids: list[int], pts: list[float], cut_scores: dict[int, float] | None = None) -> list[Shot]:
    cut_scores = cut_scores or {}
    shots: list[Shot] = []
    if not shot_ids:
        return shots
    n = len(shot_ids)
    i = 0
    while i < n:
        sid = int(shot_ids[i])
        j = i
        while j + 1 < n and int(shot_ids[j + 1]) == sid:
            j += 1
        start = float(pts[i])
        end = float(pts[j + 1]) if j + 1 < n else max(start, float(pts[j]))
        if end <= start:
            # Ensure non-zero duration by extrapolating from previous/next PTS if possible.
            if j + 1 < n:
                end = float(pts[j + 1])
            else:
                dt = (float(pts[-1]) - float(pts[-2])) if n > 1 else 1.0 / 30.0
                end = start + max(dt, 1e-3)
        if end < start:
            end = start
        shots.append(Shot(shot_id=sid, time_range=TimeRange(start, end), start_frame=i,
                          end_frame=j + 1, cut_score=cut_scores.get(i), source="auto").validate())
        i = j + 1
    return shots


def load_manual_shots(path: str | Path, meta: Any, n_frames: int) -> tuple[list[int], list[Shot]]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    raw = data.get("shots", data) if isinstance(data, dict) else data
    fps = meta.fps_nominal or 30.0
    frame_pts = [float(f.pts_sec) for f in meta.frames] if meta.frames else [i / fps for i in range(n_frames)]
    shot_ids = [-1] * n_frames
    shots: list[Shot] = []
    for idx, item in enumerate(raw):
        if isinstance(item, dict):
            sf = int(item.get("start_frame", item.get("start", 0)))
            ef = int(item.get("end_frame", item.get("end", n_frames)))
        else:
            sf, ef = int(item[0]), int(item[1])
        sf = max(0, min(n_frames, sf))
        ef = max(sf, min(n_frames, ef))
        for k in range(sf, ef):
            shot_ids[k] = idx
        start = frame_pts[sf] if sf < n_frames else 0.0
        end = frame_pts[ef] if ef < n_frames else (frame_pts[-1] + (frame_pts[-1] - frame_pts[-2] if n_frames > 1 else 1 / fps))
        if end <= start:
            end = start + max(1.0 / fps, 1e-3)
        shots.append(Shot(shot_id=idx, time_range=TimeRange(start, end), start_frame=sf,
                          end_frame=ef, source="manual").validate())
    return shot_ids, shots
