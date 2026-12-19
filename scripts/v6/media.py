"""Media helpers: ffprobe metadata, automatic shot cut detection, clips and face crops."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np


def _run(cmd: list[str], *, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.PIPE if capture else None)


def ffprobe_video(path: str | Path) -> dict[str, Any]:
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found in PATH")
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    out = _run(cmd).stdout.decode("utf-8", errors="replace")
    data = json.loads(out)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v:
        raise ValueError(f"no video stream: {path}")
    fps = _parse_rate(v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1")
    if not fps:
        fps = _parse_rate(v.get("r_frame_rate") or "30/1")
    duration = v.get("duration") or data.get("format", {}).get("duration")
    return {
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "fps": float(fps or 30.0),
        "duration_sec": float(duration) if duration else None,
        "n_frames_hint": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
        "has_audio": a is not None,
        "video_codec": v.get("codec_name"),
        "audio_codec": a.get("codec_name") if a else None,
        "rotation": _rotation(v),
    }


def _parse_rate(text: str) -> float:
    if not text:
        return 0.0
    if "/" in text:
        a, b = text.split("/", 1)
        try:
            return float(a) / float(b) if float(b) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _rotation(stream: dict[str, Any]) -> int:
    try:
        for side in stream.get("side_data_list", []) or []:
            if "rotation" in side:
                return int(round(float(side["rotation"])))
    except Exception:
        pass
    try:
        return int(stream.get("tags", {}).get("rotate", 0))
    except Exception:
        return 0


class ShotDetector:
    """Lightweight automatic hard-cut detector using downscaled pixel and HSV histogram distance."""

    def __init__(self, cfg: dict[str, Any]):
        s = cfg.get("shots", {})
        self.enabled = bool(s.get("enabled", True))
        self.threshold = float(s.get("threshold", 0.34))
        self.pw = float(s.get("pixel_diff_weight", 0.55))
        self.hw = float(s.get("histogram_weight", 0.45))
        self.min_shot_frames = int(s.get("min_shot_frames", 6))
        self.prev: np.ndarray | None = None
        self.prev_hist: np.ndarray | None = None

    def _features(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        small = cv.resize(frame, (64, 36), interpolation=cv.INTER_AREA)
        hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
        hist = cv.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv.NORM_L1)
        gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype(np.float32)
        return gray, hist

    def score(self, frame: np.ndarray) -> float:
        gray, hist = self._features(frame)
        if self.prev is None:
            self.prev, self.prev_hist = gray, hist
            return 0.0
        diff = float(np.mean(np.abs(gray - self.prev)))
        diff_score = min(1.0, diff / 60.0)
        hist_dist = float(cv.compareHist(self.prev_hist, hist, cv.HISTCMP_BHATTACHARYYA))
        self.prev, self.prev_hist = gray, hist
        return float(np.clip(self.pw * diff_score + self.hw * min(1.0, max(0.0, hist_dist)), 0.0, 1.0))

    def reset(self) -> None:
        self.prev = None
        self.prev_hist = None


def load_manual_shots(path: str | Path, n_frames: int) -> list[dict[str, Any]]:
    """Read manual shots in the legacy [start,end,x,y,w,h,label] or {shots:[...]} format."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    raw = data.get("shots", data) if isinstance(data, dict) else data
    shots = []
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            start = int(item.get("start", item.get("start_frame", 0)))
            end = int(item.get("end", item.get("end_frame", n_frames)))
        else:
            start, end = int(item[0]), int(item[1])
        start = max(0, min(n_frames, start))
        end = max(start, min(n_frames, end))
        shots.append({"shot_id": i, "start_frame": start, "end_frame": end,
                      "start_sec": start / 30.0, "end_sec": end / 30.0, "source": "manual"})
    return shots


def clip_video(source: str | Path, start_sec: float, duration_sec: float, out_path: str | Path) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    start_sec = max(0.0, float(start_sec))
    duration_sec = max(0.05, float(duration_sec))
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-ss", f"{start_sec:.4f}", "-i", str(source), "-t", f"{duration_sec:.4f}",
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out),
    ]
    try:
        _run(cmd)
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"ffmpeg clip failed: {err}") from exc
    return out


def _read_frame(video_path: str | Path, frame_idx: int) -> np.ndarray | None:
    cap = cv.VideoCapture(str(video_path))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _crop_face(frame: np.ndarray, bbox: tuple[float, float, float, float] | None, margin: float = 1.35) -> np.ndarray:
    h, w = frame.shape[:2]
    if bbox and all(np.isfinite(bbox)) and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        side = max(x1 - x0, y1 - y0) * margin
    else:
        cx, cy = w / 2.0, h / 2.0
        side = min(w, h) * 0.72
    half = side / 2.0
    xa = int(max(0, round(cx - half)))
    ya = int(max(0, round(cy - half)))
    xb = int(min(w, round(cx + half)))
    yb = int(min(h, round(cy + half)))
    if xb <= xa or yb <= ya:
        return cv.resize(frame, (320, 320), interpolation=cv.INTER_CUBIC)
    crop = frame[ya:yb, xa:xb]
    return cv.resize(crop, (320, 320), interpolation=cv.INTER_CUBIC)


def make_oao_strip(video_path: str | Path, frames: dict[str, int],
                   bboxes: dict[int, tuple[float, float, float, float] | None],
                   times: dict[str, float], out_path: str | Path) -> Path:
    """Create a horizontal Onset / Apex / Offset face-crop strip."""
    order = ["onset", "apex", "offset"]
    tiles = []
    for key in order:
        idx = int(frames[key])
        im = _read_frame(video_path, idx)
        if im is None:
            im = np.full((360, 640, 3), 24, np.uint8)
        tile = _crop_face(im, bboxes.get(idx))
        bar = np.full((34, tile.shape[1], 3), (28, 22, 36), np.uint8)
        label = f"{key.upper()}  {times.get(key, idx / 30.0):.2f}s  f{idx}"
        cv.putText(bar, label, (8, 23), cv.FONT_HERSHEY_SIMPLEX, 0.55, (245, 238, 250), 1, cv.LINE_AA)
        tiles.append(np.vstack([bar, tile]))
    strip = np.hstack(tiles)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv.imencode(".jpg", strip, [cv.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise IOError(f"failed to encode {out}")
    out.write_bytes(buf.tobytes())
    return out
