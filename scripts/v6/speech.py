"""Speech mask: audio energy VAD first, mouth-open feature fallback when no audio."""
from __future__ import annotations

import shutil
import subprocess
from typing import Any

import numpy as np
from scipy.ndimage import median_filter, percentile_filter


def _decode_audio(video_path: str, sr: int, n_frames: int, fps: float) -> np.ndarray | None:
    if not shutil.which("ffmpeg"):
        return None
    expected = int(round(n_frames * sr / fps))
    cmd = [
        "ffmpeg", "-loglevel", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    x = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64) / 32768.0
    if expected <= 0:
        return None
    if len(x) < expected:
        x = np.pad(x, (0, expected - len(x)))
    else:
        x = x[:expected]
    return x


def _frame_db(x: np.ndarray, sr: int, n_frames: int, fps: float) -> np.ndarray:
    db = np.full(n_frames, -100.0, dtype=float)
    for i in range(n_frames):
        a = int(round(i * sr / fps))
        b = int(round((i + 1) * sr / fps))
        seg = x[a:b]
        if seg.size == 0:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        db[i] = max(-100.0, 20.0 * np.log10(max(rms, 1e-9)))
    return db


def _bridge_gaps(mask: np.ndarray, max_gap: int, shots: np.ndarray | None) -> np.ndarray:
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            cut_inside = False
            if shots is not None:
                cut_inside = bool(np.any(shots[i:j] != shots[i - 1]))
            if not cut_inside:
                out[i:j] = True
        i = j
    return out


def _remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        j = i
        while j < n and out[j]:
            j += 1
        if (j - i) < min_len:
            out[i:j] = False
        i = j
    return out


def compute_speech_mask(video_path: str, n_frames: int, fps: float,
                        cfg: dict[str, Any], shots: np.ndarray | None = None,
                        fallback_metrics: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, str, dict[str, Any]]:
    sp = cfg.get("speech", {})
    detail: dict[str, Any] = {"method": "audio_vad", "available": False}
    if sp.get("prefer_audio_vad", True):
        sr = int(sp.get("sample_rate", 16000))
        x = _decode_audio(str(video_path), sr, n_frames, fps)
        if x is not None:
            db = _frame_db(x, sr, n_frames, fps)
            k = max(1, int(sp.get("rms_smoothing_frames", 3)))
            db_s = median_filter(db, size=k, mode="nearest")
            win_frames = int(round(float(sp.get("noise_floor_window_sec", 10.0)) * fps))
            if win_frames % 2 == 0:
                win_frames += 1
            win_frames = max(3, win_frames)
            noise = percentile_filter(db_s, percentile=int(sp.get("noise_floor_percentile", 10)),
                                      size=win_frames, mode="nearest")
            thr = noise + float(sp.get("speech_margin_db", 10.0))
            raw = db_s > thr
            if sp.get("bridge_short_gaps", True):
                raw = _bridge_gaps(raw, max(1, int(round(float(sp.get("min_pause_sec", 0.167)) * fps))), shots)
            raw = _remove_short_runs(raw, max(1, int(round(float(sp.get("min_speech_sec", 0.10)) * fps))))
            detail.update({
                "available": True,
                "sample_rate": sr,
                "active_frames": int(raw.sum()),
                "active_ratio": round(float(raw.mean()), 4),
                "threshold_db_median": round(float(np.median(thr)), 2),
            })
            return raw.astype(bool), "audio_vad", detail
        detail["reason"] = "no_audio_or_ffmpeg_unavailable"
    else:
        detail["reason"] = "audio_vad_disabled"

    # Fallback: mouth openness (jawOpen / lipGap) thresholding.
    detail["method"] = "mouth_fallback"
    if not fallback_metrics:
        return np.zeros(n_frames, dtype=bool), "mouth_fallback", detail
    mf = sp.get("mouth_fallback", {})
    jaw = np.asarray(fallback_metrics.get("jaw", np.zeros(n_frames)), dtype=float)
    lip = np.asarray(fallback_metrics.get("lipGap", np.zeros(n_frames)), dtype=float)
    jaw_thr = float(mf.get("jaw_threshold", 0.08))
    lip_thr = float(mf.get("lip_gap_threshold", 0.055))
    mask = np.nan_to_num(jaw, nan=0.0) >= jaw_thr
    if np.isfinite(lip).any():
        mask |= np.nan_to_num(lip, nan=0.0) >= lip_thr
    mask = _remove_short_runs(mask, max(1, int(round(float(sp.get("min_speech_sec", 0.10)) * fps))))
    detail.update({"available": True, "active_frames": int(mask.sum()),
                   "active_ratio": round(float(mask.mean()), 4),
                   "jaw_threshold": jaw_thr, "lip_gap_threshold": lip_thr})
    return mask.astype(bool), "mouth_fallback", detail
