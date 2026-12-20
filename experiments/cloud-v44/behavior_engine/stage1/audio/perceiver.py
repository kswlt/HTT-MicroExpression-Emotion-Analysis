"""Audio perception: energy VAD fallback + optional Silero/faster-whisper adapters.

Strictly distinguishes global `speech_mask_global` from per-person speech;
when speaker matching is unavailable person assignments stay unknown (None).
"""
from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter, percentile_filter

from ...core.schemas import AudioFrameFeature, TranscriptSegment
from .speaker_match import SpeakerAssigner


@dataclass
class AudioResult:
    features: list[dict[str, Any]] = field(default_factory=list)
    transcript: list[TranscriptSegment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _decode_audio(video_path: str, sr: int, max_samples: int | None = None) -> np.ndarray | None:
    if not shutil.which("ffmpeg"):
        return None
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video_path), "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    x = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64) / 32768.0
    if max_samples is not None:
        if len(x) < max_samples:
            x = np.pad(x, (0, max_samples - len(x)))
        else:
            x = x[:max_samples]
    return x


def _f0_autocorr(seg: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 400.0) -> float | None:
    seg = seg - seg.mean()
    if seg.size < 64 or float(np.sqrt(np.mean(seg * seg))) < 0.005:
        return None
    max_lag = min(seg.size // 2, int(sr / fmin))
    min_lag = max(1, int(sr / fmax))
    if max_lag <= min_lag:
        return None
    corr = np.correlate(seg, seg, mode="full")[seg.size - 1:]
    if corr[0] <= 1e-12:
        return None
    corr = corr / corr[0]
    region = corr[min_lag:max_lag + 1]
    if region.size == 0:
        return None
    lag = int(np.argmax(region)) + min_lag
    if corr[lag] < 0.45:
        return None
    return float(sr / lag)


def _f0_parselmouth(seg: np.ndarray, sr: int) -> float | None:
    try:
        import parselmouth
        sound = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=sr)
        pitch = sound.to_pitch_ac(pitch_floor=70.0, pitch_ceiling=400.0,
                                  time_step=max(seg.size / sr, 1e-3))
        vals = pitch.selected_array["frequency"]
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size == 0:
            return None
        return float(np.median(vals))
    except Exception:
        return None


def _silero_mask(x: np.ndarray, sr: int, n_frames: int, fps: float, cfg: dict[str, Any]) -> tuple[np.ndarray | None, str | None]:
    if importlib.util.find_spec("silero_vad") is None:
        return None, "silero_vad_not_installed"
    model_path = cfg.get("audio", {}).get("silero_model_path")
    if not model_path or not Path(model_path).exists():
        return None, "silero_local_model_path_not_configured"
    try:
        import torch
        import silero_vad
        model = silero_vad.load_silero_vad(onnx=bool(str(model_path).endswith(".onnx")),
                                           model_path=str(model_path))
        chunk = 512 if sr == 16000 else 1536
        probs = []
        with torch.no_grad():
            for a in range(0, len(x), chunk):
                seg = x[a:a + chunk]
                if len(seg) < chunk:
                    seg = np.pad(seg, (0, chunk - len(seg)))
                probs.append(float(model(torch.from_numpy(seg.astype(np.float32)), sr).item()))
        # Map sample windows to frames using max probability over overlapping frames.
        mask = np.zeros(n_frames, dtype=bool)
        p_arr = np.asarray(probs)
        win_sec = chunk / sr
        for i in range(n_frames):
            t = i / fps
            k = min(len(p_arr) - 1, max(0, int(t / win_sec)))
            mask[i] = p_arr[k] >= 0.5
        return mask, None
    except Exception as exc:
        return None, f"silero_error:{type(exc).__name__}:{exc}"


def _opensmile_summary(x: np.ndarray, sr: int, cfg: dict[str, Any]) -> dict[str, Any]:
    if importlib.util.find_spec("opensmile") is None:
        return {"available": False, "reason": "opensmile_not_installed"}
    try:
        import opensmile
        smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                feature_level=opensmile.FeatureLevel.Functionals)
        df = smile.process_signal(x.astype(np.float32), sr)
        if df is None or len(df) == 0:
            return {"available": False, "reason": "empty_feature_frame"}
        row = df.iloc[0].to_dict()
        return {"available": True, "backend": "openSMILE_eGeMAPSv02_functionals",
                "features": {str(k): round(float(v), 5) for k, v in row.items() if isinstance(v, (int, float, np.floating))}}
    except Exception as exc:
        return {"available": False, "reason": f"opensmile_error:{type(exc).__name__}:{exc}"}


def _bridge_gaps(mask: np.ndarray, max_gap: int, shot_ids: np.ndarray | None) -> np.ndarray:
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
            cut_inside = bool(shot_ids is not None and np.any(shot_ids[i:j] != shot_ids[i - 1]))
            if not cut_inside:
                out[i:j] = True
        i = j
    return out


def _remove_short(mask: np.ndarray, min_len: int) -> np.ndarray:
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
        if j - i < min_len:
            out[i:j] = False
        i = j
    return out


class AudioPerceiver:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.enabled = bool(cfg.get("audio", {}).get("enabled", True))
        self.sr = int(cfg.get("speech", {}).get("sample_rate", 16000))

    def process(self, video_path: str, pts_list: list[float], fps: float,
                shot_ids: list[int], has_audio: bool) -> AudioResult:
        meta: dict[str, Any] = {
            "enabled": self.enabled,
            "vad_backend_requested": self.cfg.get("audio", {}).get("vad_backend", "silero_vad"),
            "silero_installed": bool(importlib.util.find_spec("silero_vad")),
            "faster_whisper_installed": bool(importlib.util.find_spec("faster_whisper")),
            "pyannote_installed": bool(importlib.util.find_spec("pyannote")),
            "asr_backend": self.cfg.get("audio", {}).get("asr_backend", "faster_whisper"),
            "person_speech_assignment": "unknown_unless_reliable_speaker_match",
        }
        if not self.enabled or not has_audio:
            meta.update({"available": False, "reason": "disabled" if not self.enabled else "no_audio_track",
                         "vad_backend_used": None})
            return AudioResult([], [], meta)
        n = len(pts_list)
        if n == 0:
            return AudioResult([], [], meta)
        duration = max(pts_list[-1] - pts_list[0] + 1.0 / max(fps, 1e-6), 1.0 / max(fps, 1e-6))
        max_samples = int(math.ceil(duration * self.sr)) + self.sr
        x = _decode_audio(video_path, self.sr, max_samples=max_samples)
        if x is None:
            meta.update({"available": False, "reason": "ffmpeg_decode_failed"})
            return AudioResult([], [], meta)
        sp = self.cfg.get("speech", {})
        a_cfg = self.cfg.get("audio", {})
        db = np.full(n, -100.0)
        f0s = [None] * n
        parsel_ok = importlib.util.find_spec("parselmouth") is not None and a_cfg.get("f0_backend", "parselmouth") == "parselmouth"
        f0_backend_used = "parselmouth" if parsel_ok else "autocorrelation_70_400hz"
        p0 = float(pts_list[0])
        for i in range(n):
            t0 = float(pts_list[i]) - p0
            t1 = (float(pts_list[i + 1]) - p0) if i + 1 < n else duration
            a = max(0, int(round(t0 * self.sr)))
            b = min(len(x), max(a + 1, int(round(t1 * self.sr))))
            seg = x[a:b]
            if seg.size:
                rms = float(np.sqrt(np.mean(seg * seg)))
                db[i] = max(-100.0, 20.0 * math.log10(max(rms, 1e-9)))
                val = _f0_parselmouth(seg, self.sr) if parsel_ok else None
                if val is None:
                    val = _f0_autocorr(seg, self.sr)
                    if parsel_ok and f0s and f0s[-1] is not None:
                        f0_backend_used = "parselmouth_with_autocorr_fallback"
                f0s[i] = val
        k = max(1, int(sp.get("rms_smoothing_frames", 3)))
        db_s = median_filter(db, size=k, mode="nearest")
        win = int(round(float(sp.get("noise_floor_window_sec", 10.0)) * fps))
        if win % 2 == 0:
            win += 1
        win = max(3, win)
        noise = percentile_filter(db_s, percentile=int(sp.get("noise_floor_percentile", 10)),
                                  size=win, mode="nearest")
        thr = noise + float(sp.get("speech_margin_db", 10.0))
        mask = db_s > thr
        vad_backend_used = "energy_vad"
        if a_cfg.get("vad_backend") == "silero_vad":
            smask, sreason = _silero_mask(x, self.sr, n, fps, self.cfg)
            if smask is not None:
                mask = smask
                vad_backend_used = "silero_vad"
            else:
                meta["silero_fallback_reason"] = sreason
        if sp.get("bridge_short_gaps", True):
            mask = _bridge_gaps(mask, max(1, int(round(float(sp.get("min_pause_sec", 0.167)) * fps))), np.asarray(shot_ids))
        mask = _remove_short(mask, max(1, int(round(float(sp.get("min_speech_sec", 0.10)) * fps))))
        speech_prob = np.clip((db_s - thr) / 12.0 + 0.5, 0.0, 1.0) * mask
        opensmile = _opensmile_summary(x, self.sr, self.cfg)
        feats = []
        for i in range(n):
            t0 = float(pts_list[i])
            t1 = float(pts_list[i + 1]) if i + 1 < n else t0 + 1.0 / max(fps, 1e-6)
            af = AudioFrameFeature(
                pts_sec=t0, frame_end_sec=t1,
                rms_db=round(float(db[i]), 3),
                f0_hz=None if f0s[i] is None else round(float(f0s[i]), 2),
                speech_prob=round(float(speech_prob[i]), 4),
                speech_mask_global=bool(mask[i]),
                voice_activity_source=vad_backend_used,
                metadata={"threshold_db": round(float(thr[i]), 3),
                          "silero_used": vad_backend_used == "silero_vad"},
            ).validate()
            feats.append(af.to_dict())
        speaker = SpeakerAssigner(self.cfg)
        diarization = speaker.diarize(video_path)
        meta.update({
            "available": True, "vad_backend_used": vad_backend_used,
            "active_frames": int(mask.sum()), "active_ratio": round(float(mask.mean()), 4),
            "duration_sec": round(duration, 4), "sample_rate": self.sr,
            "f0_method": f0_backend_used,
            "speech_mask_scope": "global_audio_track_not_person_specific",
            "opensmile": opensmile,
            "speaker_diarization": diarization,
        })
        transcript = self._transcribe_optional(video_path, meta)
        return AudioResult(feats, transcript, meta)

    def _transcribe_optional(self, video_path: str, meta: dict[str, Any]) -> list[TranscriptSegment]:
        # Only run when faster-whisper is installed AND a local model path is configured.
        if importlib.util.find_spec("faster_whisper") is None:
            meta["transcript"] = {"available": False, "reason": "faster_whisper_not_installed"}
            return []
        a = self.cfg.get("audio", {})
        model_path = a.get("whisper_model_path")
        if not model_path or not Path(model_path).exists():
            meta["transcript"] = {"available": False,
                                  "reason": "local_faster_whisper_model_path_not_configured"}
            return []
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel(str(model_path), device=a.get("asr_device", "cpu"),
                                 compute_type=a.get("asr_compute_type", "int8"))
            segments, _info = model.transcribe(str(video_path), vad_filter=False)
            out = []
            for i, seg in enumerate(segments, 1):
                out.append(TranscriptSegment(
                    segment_id=f"seg_{i:04d}", start_sec=float(seg.start), end_sec=float(seg.end),
                    text=str(seg.text).strip(), speaker_id="unknown", confidence=None,
                    backend="faster_whisper",
                    metadata={"avg_logprob": getattr(seg, "avg_logprob", None)},
                ).validate())
            meta["transcript"] = {"available": True, "backend": "faster_whisper", "segments": len(out)}
            return out
        except Exception as exc:
            meta["transcript"] = {"available": False, "reason": f"faster_whisper_error:{type(exc).__name__}:{exc}"}
            return []
