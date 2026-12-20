"""Build the test edit audio: original programme sound for live blocks, quiet instrumental bridges for replays."""
from pathlib import Path
import json
import numpy as np
from scipy.io import wavfile

from .config import ROOT
from .config import ROOT as _ROOT


def _bridge(n, variant=0):
    sr = 48000
    t = np.arange(n) / sr
    v = np.zeros(n, dtype=float)
    progressions = [[59, 66, 71, 74], [55, 62, 69, 71], [57, 64, 69, 72], [55, 62, 66, 71]]
    notes = progressions[variant % len(progressions)]
    for h, note in enumerate(notes):
        u = np.maximum(t - 0.48 * h, 0.0)
        w = u * 2 * np.pi * 440 * 2 ** ((note - 69) / 12)
        v += 0.036 * (np.sin(w) + 0.22 * np.sin(2 * w)) * np.exp(-1.45 * u) * (1 - np.exp(-28 * u))
    # tiny room tail, kept quiet under the picture
    tail = np.zeros(n)
    m = min(n, int(0.9 * sr))
    tail[:m] = np.sin(np.arange(m) / sr * 2 * np.pi * 146.8) * np.linspace(0.006, 0, m) ** 1.4
    return v + tail


def mix_audio(timeline, cfg):
    sr, wav = wavfile.read(ROOT / cfg["analysis"]["audio_wav"])
    if sr != 48000:
        raise ValueError(f"expected 48000 Hz audio, got {sr}")
    wav = wav.astype(float) / 32768.0
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    chunks = []
    cache = {}
    for k, b in enumerate(timeline["blocks"]):
        n = (b["out_end"] - b["out_start"])
        ns = n * 1600
        if b["audio"] == "original":
            a, e, r = b["source"]
            # only live blocks use original audio; callers must not mark slow as original
            chunk = wav[a * 1600:e * 1600].copy()
            if len(chunk) < ns:
                chunk = np.pad(chunk, (0, ns - len(chunk)))
            chunk = chunk[:ns]
        else:
            if ns not in cache:
                cache[ns] = _bridge(ns, k)
            chunk = cache[ns].copy()
        # short fades at every block boundary; no clicks, no AI voice
        f = min(300, len(chunk) // 4)
        if f > 0:
            chunk[:f] *= np.linspace(0, 1, f)
            chunk[-f:] *= np.linspace(1, 0, f)
        chunks.append(chunk)
    out = np.concatenate(chunks)
    out = 0.94 * np.tanh(out * 1.08)
    stereo = np.stack([out, out], axis=1)
    dst = ROOT / cfg["analysis"].get("mix_path","tmp/v5_mix.wav")
    wavfile.write(dst, 48000, np.int16(np.clip(stereo, -1, 1) * 32767))
    return {"audio_mix_wav": str(dst), "samples": int(len(out)), "duration_s": round(len(out) / 48000, 4),
            "expected_frames": timeline["total_frames"], "sample_frames_equal": bool(len(out) == timeline["total_frames"] * 1600)}
