#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V5 音频 / 对话对齐分析（李艺彤 90 秒素材：核心 34–52 s，对照 78–81 s）。

运行：
    .venv/Scripts/python scripts/v5/audio_analysis.py

输出（仅写这三个文件）：
    output/V5/20261217_0450_li_core/audio_features.csv
    output/V5/20261217_0450_li_core/audio_summary.json
    output/V5/20261217_0450_li_core/dialogue_alignment.json

用途与边界
----------
* 本模块只做本地信号测量：能量 VAD、自相关/YIN 校验的 F0、谱质心、谱平坦度、过零率。
* 没有 ASR、没有声纹、没有说话人分离；台词、说话人与词级时点来自前轮人工听校 / 原片字幕
  （li_story.py、ask.py、li90.json、LiAsk 片段与原帧、卡黄问答剪辑时间表、Li90 复核说明、
  configs/v5/analysis.json）。音频只负责给这些“既有话语事件”提供可复核的能量/音高证据与
  近似边界，所有词级时间一律标 approximate。
* VAD 是能量阈值，不是语音识别：笑声、音乐、音效、呼吸都可能被标成活动；控制窗 78–81 s
  尤其混杂。view 结果只应读作“语音/活动候选段”。
* 未自动识别笑声：尝试的包络调制弱检测不能可靠区分笑声与正常音节、音乐、音效，因此
  laughter_candidates 输出为空；只保留前轮人工记录作语境提示，并明确它们不是李艺彤专属，
  也不等于其情绪。
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter, percentile_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20261217_0450_li_core"
OUT_DIR = ROOT / "output" / "V5" / RUN_ID
WAV_PATH = ROOT / "tmp" / "liVoice.wav"
SOURCE_MP4 = ROOT / "output" / "20261216_142907_li90c" / "source.mp4"
METRICS_PATH = ROOT / "output" / "20261216_142907_li90c" / "metrics.csv"
CONFIG_PATH = ROOT / "configs" / "v5" / "analysis.json"
SMILE_EVENTS_PATH = OUT_DIR / "smile_events.json"  # 兄弟模块产物，存在则只读引用
EVENTS_PATH = OUT_DIR / "events.json"  # 兄弟模块产物，存在则只读引用

FPS = 30
N_FRAMES = 2700
SR = 48000
HOP = 1600  # 每帧 1600 样本 = 33.333 ms
EXPECTED_SAMPLES = N_FRAMES * HOP  # 4,320,000

# ------------------------------ 可调参数（全部写入 JSON） ------------------------------
VAD_PARAMS = {
    "frame_samples": HOP,
    "rms_smoothing": "3-frame median on rms_db (edge nearest)",
    "noise_floor_percentile": 10,
    "noise_floor_window_frames": 301,  # 10.03 s 居中滑动窗；边缘 nearest
    "speech_margin_db": 10.0,
    "min_pause_frames": 5,  # 0.167 s；更短的间隙视为词内/句内微隙并桥接
    "min_speech_frames": 3,  # 0.100 s；更短的孤岛丢弃
    "bridge_short_gaps": True,
    "bridge_across_shot_cuts": False,
    "hysteresis": None,
}
F0_PARAMS = {
    "method": "autocorrelation peak via YIN cumulative-mean-normalised difference (CMNDF) + normalised autocorrelation (NCCF) check",
    "fmin_hz": 70.0,
    "fmax_hz": 400.0,
    "yin_threshold": 0.12,
    "nccf_min": 0.60,
    "analysis_window": "1600 samples (33.3 ms), mean removed",
    "nfft": 4096,
    "only_when_speech_vad": True,
    "range_boundary_peaks": "rejected (f0 must be strictly inside 70–400 Hz)",
    "output": "blank unless voiced",
    "warning": "F0 may still contain octave errors under overlapping speech, laughter, music, or breathy onset; it is a per-frame candidate, not a speaker-specific pitch baseline.",
}
SPECTRAL_PARAMS = {
    "window": "Hann 1600 samples",
    "band_hz": [80.0, 8000.0],
    "spectral_centroid": "sum(f*|X|)/sum(|X|) over band (Hz)",
    "spectral_flatness": "geometric_mean(power)/arithmetic_mean(power) over band, power=|X|^2",
    "zcr": "fraction of adjacent sample sign changes across the 1600-sample frame",
    "note": "spectral features are computed for every frame; in non-speech frames they are noise-/music-dominated. Use speech/voiced flags when interpreting.",
}
RMS_NORM_NOTE = "rms_norm = linear frame RMS / max(linear frame RMS over the 90 s), clipped to 0–1; for relative display only, not loudness calibration."
DB_FLOOR = -100.0

CORE_DEFAULT = (34.0, 52.0)
CONTRAST_DEFAULT = (78.0, 81.0)


# ------------------------------ 小工具 ------------------------------
def rnd(x, nd=2):
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return round(x, nd)


def s_of(frame: int) -> float:
    return round(frame / FPS, 4)


def describe(values, nd=2):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    q = np.percentile(a, [5, 10, 25, 50, 75, 90, 95])
    return {
        "n": int(a.size),
        "mean": rnd(a.mean(), nd),
        "std": rnd(a.std(ddof=0), nd),
        "min": rnd(a.min(), nd),
        "p05": rnd(q[0], nd),
        "p10": rnd(q[1], nd),
        "p25": rnd(q[2], nd),
        "median": rnd(q[3], nd),
        "p75": rnd(q[4], nd),
        "p90": rnd(q[5], nd),
        "p95": rnd(q[6], nd),
        "max": rnd(a.max(), nd),
    }


def read_optional_json(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def load_config():
    cfg = {}
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        cfg = {}
    core = tuple(cfg.get("core_window", CORE_DEFAULT))
    contrast = tuple(cfg.get("contrast_window", CONTRAST_DEFAULT))
    return cfg, core, contrast


# ------------------------------ 1. 读取音频与画面指标 ------------------------------
def load_wav():
    sr, wav = wavfile.read(str(WAV_PATH))
    if sr != SR:
        raise ValueError(f"expected {SR} Hz, got {sr} Hz")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    n_in = int(wav.shape[0])
    x = np.zeros(EXPECTED_SAMPLES, dtype=np.float64)
    take = min(n_in, EXPECTED_SAMPLES)
    x[:take] = wav[:take].astype(np.float64) / 32768.0  # PCM16 满幅 = 1.0
    info = {
        "path": str(WAV_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sample_rate_hz": sr,
        "channels_in_file": 1,
        "source_samples": n_in,
        "source_duration_s": round(n_in / sr, 6),
        "expected_samples_for_2700_frames": EXPECTED_SAMPLES,
        "expected_duration_s": round(EXPECTED_SAMPLES / sr, 6),
        "missing_samples_padded_with_zero": int(EXPECTED_SAMPLES - n_in) if n_in < EXPECTED_SAMPLES else 0,
        "truncated_samples": int(n_in - EXPECTED_SAMPLES) if n_in > EXPECTED_SAMPLES else 0,
        "dbfs_reference": "PCM16 full scale: RMS_dBFS = 20*log10(rms_linear / 32768), floor -100 dBFS",
        "last_frame_note": "末帧 2699 含 882 个有效样本 + 718 个补零样本；其余帧完整。",
    }
    return x, info


def verify_against_source(wav_float: np.ndarray) -> dict:
    """可选校验：tmp/liVoice.wav 是否等于 source.mp4 立体声音轨的 (L+R)/2。

    只读校验；若 ffmpeg 不可用则返回 checked=False，不阻塞主流程。
    """
    out = {"checked": False, "note": "未执行：需要 ffmpeg 解码 source.mp4"}
    if not SOURCE_MP4.exists():
        return out
    try:
        raw = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-i", str(SOURCE_MP4), "-vn",
                "-ac", "2", "-ar", str(SR), "-f", "f32le", "-",
            ],
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        st = np.frombuffer(raw, "<f4").reshape(-1, 2).astype(np.float64).mean(axis=1)
        n = min(st.shape[0], wav_float.shape[0], 4_300_000)
        a = st[:n:8]
        b = wav_float[:n:8]
        corr = float(np.corrcoef(a, b)[0, 1])
        ratio = float(np.sqrt(np.mean(st[: n // 8 * 8] ** 2)) / max(np.sqrt(np.mean(wav_float[: n // 8 * 8] ** 2)), 1e-12))
        out = {
            "checked": True,
            "method": "ffmpeg decode source.mp4 -> stereo 48 kHz f32le -> (L+R)/2; Pearson corr with tmp/liVoice.wav, stride 8 samples, first 4.3e6 samples",
            "source_samples": int(st.shape[0]),
            "wav_samples": int(wav_float.shape[0]),
            "pearson_corr": round(corr, 8),
            "rms_ratio_source_mean_over_wav": round(ratio, 6),
            "zero_lag_identity": bool(corr > 0.99999 and abs(ratio - 1.0) < 0.005),
            "note": "tmp/liVoice.wav 为原片立体声的均值混音（非 ffmpeg -ac 1 的 √2 增益），逐样本同相；时间轴与 source.mp4 对齐，无偏移。",
        }
    except Exception as exc:  # pragma: no cover - 仅在 ffmpeg 缺失时
        out = {"checked": False, "note": f"校验失败：{type(exc).__name__}: {exc}"}
    return out


def load_metrics():
    rows = []
    with open(METRICS_PATH, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if len(rows) != N_FRAMES:
        raise ValueError(f"metrics rows {len(rows)} != {N_FRAMES}")
    out = {"frame": np.array([int(r["frame"]) for r in rows])}
    for k in ("shot", "valid"):
        out[k] = np.array([int(float(r[k])) for r in rows])
    for k in ("blink", "ear", "smile", "press", "jaw", "squint", "cheek"):
        out[k] = np.array([float(r[k]) if r[k] not in ("", "nan", "NaN") else np.nan for r in rows])
    if not np.array_equal(out["frame"], np.arange(N_FRAMES)):
        raise ValueError("metrics frame column is not 0..2699")
    return out


def shot_cut_frames(shot: np.ndarray) -> list[int]:
    """镜头切点（新镜头首帧，左闭）。

    规则来自 metrics.csv 的 shot 列：相邻两帧 shot 不同即候选切点。
    唯一例外：新值为 -1 且该 -1 连续段不足 3 帧时，视为旧镜头内的过渡而忽略
    （本片仅 1252–1253 两帧；1250–1254 有快速运动，1254 为镜头 11 首帧）。
    """
    cuts = []
    i = 1
    n = len(shot)
    while i < n:
        if shot[i] != shot[i - 1]:
            if shot[i] == -1:
                j = i
                while j < n and shot[j] == -1:
                    j += 1
                if j - i < 3:
                    i = j
                    continue
            cuts.append(int(i))
        i += 1
    return cuts


# ------------------------------ 2. 逐帧声学特征 ------------------------------
def compute_spectral(blocks: np.ndarray):
    win = np.hanning(HOP)
    freqs = np.fft.rfftfreq(HOP, 1.0 / SR)
    band = (freqs >= SPECTRAL_PARAMS["band_hz"][0]) & (freqs <= SPECTRAL_PARAMS["band_hz"][1])
    fb = freqs[band]
    centroid = np.empty(N_FRAMES)
    flatness = np.empty(N_FRAMES)
    zcr = np.empty(N_FRAMES)
    for i in range(N_FRAMES):
        a = blocks[i]
        spec = np.fft.rfft(a * win)
        mag = np.abs(spec[band])
        p = mag * mag
        centroid[i] = float(np.sum(fb * mag) / max(np.sum(mag), 1e-20))
        flatness[i] = float(np.exp(np.mean(np.log(p + 1e-20))) / max(np.mean(p + 1e-20), 1e-20))
        zcr[i] = float(np.count_nonzero(np.signbit(a[1:]) != np.signbit(a[:-1])) / (HOP - 1))
    return centroid, flatness, zcr


def compute_vad(db: np.ndarray, cuts: list[int]):
    dbs = median_filter(db, size=3, mode="nearest")
    noise = percentile_filter(db, percentile=VAD_PARAMS["noise_floor_percentile"], size=VAD_PARAMS["noise_floor_window_frames"], mode="nearest")
    thr = noise + VAD_PARAMS["speech_margin_db"]
    raw = dbs > thr
    cut_set = set(cuts)
    m = raw.copy()
    # 1) 桥接短间隙；跨切点不桥接
    i = 0
    while i < N_FRAMES:
        if not m[i]:
            j = i
            while j < N_FRAMES and not m[j]:
                j += 1
            if i > 0 and j < N_FRAMES and (j - i) < VAD_PARAMS["min_pause_frames"] and not any(i <= c < j for c in cut_set):
                m[i:j] = True
            i = j
        else:
            i += 1
    # 2) 丢弃过短孤岛
    i = 0
    while i < N_FRAMES:
        if m[i]:
            j = i
            while j < N_FRAMES and m[j]:
                j += 1
            if (j - i) < VAD_PARAMS["min_speech_frames"]:
                m[i:j] = False
            i = j
        else:
            i += 1
    return m, raw, dbs, noise, thr


def compute_f0(blocks: np.ndarray, speech: np.ndarray):
    tmin = int(np.floor(SR / F0_PARAMS["fmax_hz"]))  # 120
    tmax = int(np.ceil(SR / F0_PARAMS["fmin_hz"]))  # 686
    n = HOP
    nfft = F0_PARAMS["nfft"]
    win = np.hanning(n)
    f0 = np.full(N_FRAMES, np.nan)
    conf = np.full(N_FRAMES, np.nan)  # CMNDF at chosen lag (lower = more periodic)
    nccf = np.full(N_FRAMES, np.nan)  # normalised autocorrelation at chosen lag
    for i in np.flatnonzero(speech):
        a = blocks[i] - blocks[i].mean()
        spec = np.fft.rfft(a, nfft)
        ac = np.fft.irfft(spec * np.conj(spec), nfft)[: tmax + 2]
        cs = np.concatenate(([0.0], np.cumsum(a * a)))
        lags = np.arange(1, tmax + 1)
        # YIN difference function: sum (a[j]-a[j+lag])^2, derived from autocorrelation + energies.
        d = cs[n - lags] + (cs[n] - cs[lags]) - 2.0 * ac[lags]
        cm = np.ones(tmax + 1)
        cm[1:] = d * np.arange(1, tmax + 1) / np.maximum(np.cumsum(d), 1e-12)
        search = cm[tmin : tmax + 1]
        cand = np.flatnonzero(search < F0_PARAMS["yin_threshold"])
        if cand.size == 0:
            continue
        k = int(cand[0])
        while k + 1 < search.size and search[k + 1] < search[k]:
            k += 1
        lag = tmin + k
        off = 0.0
        if 0 < k < search.size - 1:
            s0, s1, s2 = search[k - 1], search[k], search[k + 1]
            den = s0 - 2.0 * s1 + s2
            if den != 0.0:
                off = 0.5 * (s0 - s2) / den
        f = SR / (lag + off)
        if not (F0_PARAMS["fmin_hz"] < f < F0_PARAMS["fmax_hz"]):
            continue
        # NCCF cross-check (normalised autocorrelation on the Hann-windowed frame).
        aw = a * win
        sp = np.fft.rfft(aw, nfft)
        acw = np.fft.irfft(sp * np.conj(sp), nfft)[:n]
        csw = np.concatenate(([0.0], np.cumsum(aw * aw)))
        r = acw[lag] / math.sqrt(max(csw[n - 1 - lag] * (csw[n - 1] - csw[lag - 1]), 1e-12))
        if r < F0_PARAMS["nccf_min"]:
            continue
        f0[i] = f
        conf[i] = search[k]
        nccf[i] = r
    voiced = np.isfinite(f0)
    return f0, voiced, conf, nccf


# ------------------------------ 3. 段/停顿切分 ------------------------------
def global_runs(mask: np.ndarray):
    runs = []
    i = 0
    while i < N_FRAMES:
        if mask[i]:
            j = i
            while j < N_FRAMES and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def clip_runs_to_window(runs, cuts, lo, hi):
    """把活动/静默 run 裁到窗口内，并按镜头切点拆分。返回 [(a,b,meta)]。"""
    out = []
    for a, b in runs:
        if b <= lo or a >= hi:
            continue
        u, v = max(a, lo), min(b, hi)
        inner = [c for c in cuts if u < c < v]
        bounds = [u] + inner + [v]
        for x, y in zip(bounds, bounds[1:]):
            out.append({
                "start_frame": int(x),
                "end_frame": int(y),
                "original_run": [int(a), int(b)],
                "cut_split": bool(inner),
                "cuts_inside_original": [int(c) for c in inner],
                "truncated_start": bool(a < lo),
                "truncated_end": bool(b > hi),
            })
    return out


# ------------------------------ 4. 文字资料（前轮人工听校 / 字幕 / V5 计划） ------------------------------
SRC = {
    "li_story": "scripts/focus/li_story.py（beats/readings：前轮人工听校与解读）",
    "ask": "scripts/focus/ask.py（cue notes 与 block：前轮人工听校）",
    "li90": "scripts/focus/li90.json（cues/blocks：前轮成片对时）",
    "liask_json": "publish/LiAsk/片段与原帧.json（成片片段与原帧，帧号=source）",
    "kh_cut": "publish/卡黄问答/剪辑时间表.json + scripts/focus/kh_cut.py（逐字稿/原字幕归属；成片时间，非 source 帧）",
    "li90_md": "publish/Li90/分析与复现.md（前轮复核说明）",
    "config": "configs/v5/analysis.json（V5 计划：known_questions / known_dialogue；approximate）",
}

# 前轮人工/字幕依据的 cue（source 帧）
REVIEW_CUE_POINTS = [
    {"frame": 1028, "time": 34.267, "source": "li90 cue@1028；li_story beat@1028；ask notes@1028；" + SRC["config"] + " Q1", "note": "追问开始；切到提问者（34.267）。"},
    {"frame": 1108, "time": 36.933, "source": "li_story beat@1108；ask notes@1108", "note": "切回李艺彤，转眼听提问。"},
    {"frame": 1168, "time": 38.933, "source": "li_story beat@1168；li_story reading L18", "note": "“跟着重复「小白」”；li_story 同时记“说到‘就是’，后面只接了一声长长的‘嗯’”。"},
    {"frame": 1199, "time": 39.967, "source": "ask notes@1199", "note": "“停顿｜拖长一声‘嗯’”。"},
    {"frame": 1204, "time": 40.133, "source": "li90 cue@1204；li_story beat@1204；ask notes@1204；" + SRC["config"] + " D2 start=40.6", "note": "“拖长一声‘嗯’，她把头歪向一边。”"},
    {"frame": 1223, "time": 40.767, "source": "ask notes@1223", "note": "“歪头｜合眼约 0.20 秒”。"},
    {"frame": 1225, "time": 40.833, "source": "li_story beat@1225", "note": "“犹豫｜歪头，短暂合眼”。"},
    {"frame": 1232, "time": 41.067, "source": "ask notes@1232", "note": "“睁眼｜头仍歪向一侧”。"},
    {"frame": 1253, "time": 41.767, "source": "ask notes@1253；ask block 1253–1365；" + SRC["config"] + " D3 start=41.77", "note": "“追问｜眼神转向提问者”。"},
    {"frame": 1254, "time": 41.800, "source": "li_story beat@1254", "note": "“专注｜目光移向提问者”。"},
    {"frame": 1261, "time": 42.033, "source": "li90 cue@1261", "note": "“听到‘你谈过恋爱吗’，她看向提问的人，又闭上眼。”"},
    {"frame": 1285, "time": 42.833, "source": "li_story beat@1285；ask notes@1285；" + SRC["config"] + " D3 end=42.83", "note": "“为难｜闭眼，双唇靠近”；第二次近闭眼起点。"},
    {"frame": 1306, "time": 43.533, "source": "ask notes@1306", "note": "“微扬｜嘴角向上，眼睛仍闭着”。"},
    {"frame": 1316, "time": 43.867, "source": "li90 cue@1316；ask notes@1316；li_story beat@1316", "note": "切近景；“偏头｜切到近景，低下头”。"},
    {"frame": 1365, "time": 45.500, "source": "li_story beat@1365；ask notes@1365；li90 cue@1365", "note": "切回现场全景；“笑场｜现场笑声响起”。"},
    {"frame": 1405, "time": 46.833, "source": "li_story beat@1405", "note": "“轻松｜她也笑了”。"},
    {"frame": 1439, "time": 47.967, "source": "li90 cue@1439；li_story beat@1439；ask notes@1439；" + SRC["config"] + " D5 start=47.97", "note": "“自嘲｜手托下巴，接过话”；“面露难色”。"},
    {"frame": 1443, "time": 48.100, "source": "li_story reading (4,1443)", "note": "“面露难色，她自己先说了”。"},
    {"frame": 1484, "time": 49.467, "source": "li_story beat@1484", "note": "“认真｜说到「不想总是提」”。"},
    {"frame": 1488, "time": 49.600, "source": "li90 cue@1488；ask notes@1494；" + SRC["config"] + " D6 start=49.5", "note": "“认真｜抬手，掌心向外”；说到“不想总是提”时抬手。cue@1490 同义。"},
    {"frame": 1494, "time": 49.800, "source": "ask notes@1494", "note": "“摆手｜‘不想总是提’”。"},
    {"frame": 1520, "time": 50.667, "source": "li_story beat@1520", "note": "“坚定｜手收回来，接着解释”。"},
    {"frame": 2348, "time": 78.267, "source": "li90 cue@2348；" + SRC["li90_md"], "note": "“有人喊了声‘沉默’，她紧接着俯身笑了”；镜头 24 首帧。喊话者未确认。"},
    {"frame": 2356, "time": 78.533, "source": "li90 block7 start；li_story beat@2356；" + SRC["li90_md"], "note": "笑意回看起点；前轮记 78.53。对应近闭眼/笑容前状态。"},
    {"frame": 2361, "time": 78.700, "source": "li_story beat@2361", "note": "“开怀｜笑开，身体前倾”。"},
    {"frame": 2368, "time": 78.933, "source": SRC["li90_md"], "note": "前轮记 78.93：嘴角上提约 0.847（原始值）。"},
    {"frame": 2406, "time": 80.200, "source": "li_story beat@2406", "note": "“收敛｜坐直，嘴角回落”。"},
    {"frame": 2412, "time": 80.400, "source": SRC["li90_md"], "note": "前轮记 80.40：嘴角上提约 0.045（原始值）。"},
]


def build_utterances(m, f0, voiced, speech, db):
    """D1–D7 话语事件。start/end 为本轮音频复核后的近似边界；prior_window 为旧稿时点。"""

    def ev(a, b):
        f = f0[a:b]
        v = voiced[a:b]
        act = speech[a:b]
        return {
            "frames": int(b - a),
            "vad_active_frames": int(act.sum()),
            "voiced_frames": int(v.sum()),
            "rms_db_mean": rnd(np.mean(db[a:b])),
            "rms_db_max": rnd(np.max(db[a:b])),
            "f0_hz_median": rnd(np.nanmedian(f)) if np.isfinite(f).any() else None,
            "f0_hz_range": [rnd(np.nanmin(f)), rnd(np.nanmax(f))] if np.isfinite(f).any() else None,
            "note": "F0 仅覆盖被判定为 voiced 的帧；范围/中位数不等于说话人基线。",
        }

    specs = [
        {
            "id": "D1",
            "speaker": "靳梦佳",
            "speaker_basis": "前轮人工听校（li_story/ask）与原片字幕；未做声纹确认。",
            "text": "这个“小白”到底有多么小白",
            "text_prior_variants": ["小白到底有多么小白", "到底有多么小白"],
            "kind": "question",
            "start_frame": 1044,
            "end_frame": 1127,
            "prior_window": [34.27, 36.9],
            "cue_frames": [1028, 1108],
            "confidence": "approximate_from_existing_review",
            "sources": ["li_story readings L18/L19；ask.py block 1028–1140 与 notes@1028,1108；li90.json cue@1028,1122；configs/v5/analysis.json Q1/D1"],
            "timing_basis": "start=可闻语音起始（VAD，1044）；end≈1125–1126 短下探后、1127 新音色起点。旧稿 34.27–36.90 分别是 1028 切到提问者、1108 切回李艺彤的剪辑点；音频跨切点连续，旧 end 不是可闻句末。",
            "notes": "existing texts 的措辞略有出入（含/不含“这个”“到底”），本表采用 V5 计划文本，不声称逐字核实。音频实测：1028–1043 为低能量（约 -51~-54 dBFS），1044（34.800 s）才出现可闻语音；1108 切点两侧无 ≥0.2 s 停顿；约 1125–1126 有一次极短下探，1127（37.567 s）起谱质心明显下降（约 2.2→1.2 kHz 量级），推断提问约在此结束、李艺彤从 37.567 s 起接话。无 ASR/声纹，37.1–37.6 是否仍属问句以及末尾“小白”的归属不能逐字核实。",
            "audio_comment": "VAD 连续活动（1044–1200）的前段；跨 1108 切点，本表在切点拆成两段，不当作一次镜头内停顿。",
        },
        {
            "id": "D2",
            "speaker": "李艺彤",
            "speaker_basis": "前轮人工听校（li_story reading L18）；未做声纹确认。",
            "text": "就是……嗯……（迟疑，拖长）",
            "text_prior_variants": ["嗯……就是……（configs/v5 D2）", "拖长一声“嗯”"],
            "kind": "answer_hesitation",
            "start_frame": 1211,
            "end_frame": 1261,
            "prior_window": [40.6, 41.77],
            "cue_frames": [1199, 1204, 1223, 1225, 1232],
            "confidence": "approximate_from_existing_review",
            "sources": ["li_story reading L18（“说到‘就是’，后面只接了一声长长的‘嗯’”）；li90.json cue@1204；ask.py notes@1199,1204,1223,1232；configs/v5/analysis.json D2"],
            "timing_basis": "start=1211（40.367）强周期声起始；end=1261（42.033）长音结束，其后 1261–1263 为 3 帧小下探，1264 起为新问句。旧窗口 40.6–41.77 只覆盖其中一段。",
            "notes": "旧稿对词序表述不一致：li_story L18 记“就是”在前、长“嗯”在后；configs D2 写“嗯……就是……”，cue@1204 与 ask notes 在 1199/1204 标“拖长一声‘嗯’”。音频实测：40.37–40.93（1211–1227）为下滑音高（约 370→220 Hz）、谱质心约 1.4 kHz 的持续发声；41.10–42.03（1233–1260）为更平稳长音（约 240→225 Hz）、谱质心约 0.95 kHz、过零率很低，鼻音样，更像“嗯”。本表暂按 li_story 与声学特征记“就是……嗯……”，并保留两种旧写法；无 ASR，词序/词形只是推断。",
            "audio_comment": "D2 与 D3 在 VAD 中属同一连续活动段（1211–1288）；仅靠能量不能分出说话人切换，边界 42.03/42.13 来自音高与谱特征变化。",
        },
        {
            "id": "D3",
            "speaker": "靳梦佳",
            "speaker_basis": "前轮人工听校与旧稿问答结构；未做声纹确认。",
            "text": "你谈过恋爱吗",
            "text_prior_variants": [],
            "kind": "question",
            "start_frame": 1264,
            "end_frame": 1288,
            "prior_window": [41.77, 42.83],
            "cue_frames": [1253, 1254, 1261, 1285],
            "confidence": "approximate_from_existing_review",
            "sources": ["li_story reading L19；ask.py block 1253–1365 与 notes@1253；li90.json cue@1261；configs/v5/analysis.json Q2/D3"],
            "timing_basis": "start=1264（42.133）新句强周期起点；end=1288（42.933）VAD 活动段结束。旧窗口 41.77–42.83 起于 1253 切镜、止于 1285 闭眼起点；前 0.36 s 实际仍是长“嗯”的延续。",
            "notes": "音频实测：1264–1278（42.13–42.63）强周期，音高约 357→190 Hz；1279–1281 短促下探（约 -47~-48 dBFS，0.10 s）；1282–1287 为弱周期、弱能量句尾（约 -28~-39 dBFS），更接近句尾“吗”。据此可闻问句估为 42.13–42.93 s。第二次近闭眼起点 1285（42.833 s）落在句尾最后约 0.10 s 内（即闭眼发生在问句尚未完全收尾时），而非旧窗口的 42.83 句末之后。无 ASR，句首/句尾词界近似。",
            "audio_comment": "与 D2 共用 VAD 活动段 1211–1288；42.03–42.13 的 3 帧小下探是两段之间唯一边界线索。",
        },
        {
            "id": "D4",
            "speaker": "常雷/现场旁观者（原字幕归属，非声纹确认）",
            "speaker_basis": "原片字幕把“这个能问吗”标给常雷（ask.py 文案、kh_cut.py 注释）；未做声纹确认，也可能含其他人声/音效。",
            "text": "这个能问吗",
            "text_prior_variants": [],
            "kind": "aside",
            "start_frame": 1372,
            "end_frame": 1439,
            "prior_window": [45.5, 47.9],
            "cue_frames": [1365, 1439],
            "confidence": "speaker_uncertain",
            "sources": ["ask.py L20（“原字幕标给了常雷”）；scripts/focus/kh_cut.py L21；li_story beat@1365,1405；li90.json cue@1365；configs/v5/analysis.json D4"],
            "timing_basis": "start/end 是 45.733–47.967 的混合可闻活动段边界（1365 切回全景后 1365–1371 为低能量，1372 起活动）。旧窗口 45.5–47.9 覆盖同一段，起点 45.5 是切镜点；“这个能问吗”的短语起止无法从能量/基频中分离，词级时点未知。",
            "notes": "音频实测：1372–1439（45.733–47.967）为连续但强弱起伏明显的活动段（帧级 RMS 约 -10~-35 dBFS，峰谷间隔约 0.2–0.3 s），同时含现场笑声、可能的人声打趣与后期音效/配乐。F0 仅 18/67 帧可判 voiced，且混有多个声源，无法据此定位短语。前轮听校把“这个能问吗”放在此段，说话人按原字幕记常雷；本表不把笑声/音效当作李艺彤的情绪，也不把该段当作李艺彤发言。",
            "audio_comment": "“这个能问吗”仅在旧稿中作为 45.5–47.9 的窗口描述存在；本表的精确边界不可核实，confidence 标 speaker_uncertain 且 timing 仅到段级。",
        },
        {
            "id": "D5",
            "speaker": "李艺彤",
            "speaker_basis": "前轮人工听校（li_story/ask）与原片字幕；未做声纹确认。",
            "text": "面露难色",
            "text_prior_variants": [],
            "kind": "self_description",
            "start_frame": 1443,
            "end_frame": 1482,
            "prior_window": [47.97, 49.3],
            "cue_frames": [1439, 1443],
            "confidence": "approximate_from_existing_review",
            "sources": ["li90.json cue@1439；li_story beat@1439 与 reading L24；ask.py block 1439–1548 与 notes@1439；configs/v5/analysis.json D5"],
            "timing_basis": "start=1443（48.100）语音起始（1439–1442 为切镜后的 4 帧低能量间隙，低于最小停顿）；end=1482（49.400）活动段结束。旧窗口起点 47.97 是切镜点。",
            "notes": "音频实测：1439 切镜后 1439–1442（47.967–48.100，0.133 s）低能量（约 -43~-50 dBFS）；1443 起语音，活动持续到 1482（49.400 s）。同期 1439 帧闭眼值仍 0.68，1441→1443 由 0.37 降到 0.18（眼睛重新睁开），发声起点与睁眼大致重合。“面露难色”四字的实际字界不能核实；活动段内 1453–1456 另有一次短促闭眼（原始 blink≥0.35，未经人工复核）。",
            "audio_comment": "旧稿把它记作“手托下巴，接过话”；音频只支持“48.10 起说了一段约 1.3 s 的话”，具体词界近似。",
        },
        {
            "id": "D6",
            "speaker": "李艺彤",
            "speaker_basis": "前轮人工听校（li_story/ask）与旧稿逐字句；未做声纹确认。",
            "text": "不想总是提这个事情",
            "text_prior_variants": ["但是我不想总是提这个事情（configs/v5 D6）", "“我不想”…“总是提这个事情”"],
            "kind": "answer",
            "start_frame": 1487,
            "end_frame": 1528,
            "prior_window": [49.5, 50.9],
            "cue_frames": [1484, 1488, 1490, 1494, 1520],
            "confidence": "approximate_from_existing_review",
            "sources": ["li_story reading L25 与 beats@1484,1520；li90.json cue@1488,1490；ask.py block 1439–1548 与 notes@1494；kh_cut 逐字稿；configs/v5/analysis.json D6"],
            "timing_basis": "start=1487（49.567）弱能量起音；主句明显能量起点约 1496（49.867）；end=1528（50.933）VAD 活动段结束。旧窗口 start=49.5 覆盖弱起；旧 end=50.9 与实测 50.93 相差 1 帧。",
            "notes": "前轮逐字稿确认的是“不想总是提这个事情”；V5 计划文本增加“但是”，但未见前轮逐字稿单独确认这两个字。音频实测：1485–1486（49.50–49.53）近静默；1487–1494（49.57–49.83）只有弱能量（约 -36~-39 dBFS），可能是“但是”或吸气/气息；1495–1528（49.83–50.93 s）为 VAD 活动段，其中 1496（49.87 s）起能量明显升高为主句，1512–1515 与 1518 附近有句内短下探。词级时点与“但是”均不可核实；1493–1499 原始 blink≥0.35，是一次短闭眼候选（未经人工复核）。",
            "audio_comment": "活动段内包含 50.43–50.63 的弱能量起伏；句内短下探被 VAD 桥接，不另列为停顿。",
        },
        {
            "id": "D7",
            "speaker": "李艺彤（上下文占位，词句未核对）",
            "speaker_basis": "旧稿只标“接着解释顾虑”，无逐字稿。",
            "text": "（接着解释顾虑；内容未逐字核对，不填词）",
            "text_prior_variants": [],
            "kind": "context_only",
            "start_frame": 1544,
            "end_frame": 1560,
            "prior_window": [51.0, 52.0],
            "cue_frames": [],
            "confidence": "segment_context_only",
            "sources": ["configs/v5/analysis.json D7；li_story beat@1566（52.2 s，窗口外）"],
            "timing_basis": "VAD 于 51.467（1544）恢复活动并持续到 53.033（1591，窗口外）；核心窗在 52.0 截断。旧窗口 51.0–52.0 起点早于可闻活动 0.47 s。",
            "notes": "无逐字稿，不据此填词。可确认的只是：50.93–51.47 为 0.533 s 停顿，51.47 s 起恢复语音活动，51.47–52.0 全部为活动段，并延续到窗口外（until 53.03 s）。",
            "audio_comment": "仅作时间上下文；不参与话语内容引用。",
        },
    ]
    utt = []
    for k, s in enumerate(specs):
        a, b = s["start_frame"], s["end_frame"]
        u = {
            "id": s["id"],
            "order": k + 1,
            "speaker": s["speaker"],
            "speaker_basis": s["speaker_basis"],
            "text": s["text"],
            "text_prior_variants": s["text_prior_variants"],
            "kind": s["kind"],
            "start": s_of(a),
            "end": s_of(b),
            "start_frame": a,
            "end_frame": b,
            "duration_s": round((b - a) / FPS, 3),
            "approximate": True,
            "time_confidence": "frame-level, energy/pitch only; word boundaries not verified",
            "confidence": s["confidence"],
            "prior_window": {"start": s["prior_window"][0], "end": s["prior_window"][1], "source": "configs/v5/analysis.json known_dialogue (approximate_from_existing_review)"},
            "prior_shift_note": _prior_shift(s["prior_window"], a, b),
            "cue_frames": s["cue_frames"],
            "sources": s["sources"],
            "timing_basis": s["timing_basis"],
            "audio_evidence": ev(a, b),
            "audio_comment": s["audio_comment"],
            "notes": s["notes"],
        }
        utt.append(u)
    return utt


def _prior_shift(prior, a, b):
    ds = round(a / FPS - prior[0], 3)
    de = round(b / FPS - prior[1], 3)
    return {"start_delta_s": ds, "end_delta_s": de, "note": "本轮音频复核边界相对 V5 计划旧窗口的平移；正值=更晚。"}


def build_unattributed(m, f0, voiced, speech, db):
    """有语音活动/能量事件、但没有逐字依据或不应归属为某人的段。"""
    items = [
        {
            "id": "U1", "start_frame": 1127, "end_frame": 1200, "kind": "speech_like_activity_unverified",
            "speaker": "likely 李艺彤（未做声纹确认）", "text": None,
            "note": "1127–1200（37.567–40.000）为连续语音活动（含 1147、1161–1164、1179 等短下探）；前轮只记 1168 附近“跟着重复‘小白’”（li_story beat@1168），其余字句没有逐字依据，未纳入 utterances。",
        },
        {
            "id": "1297–1302".replace("–", "_"), "start_frame": 1297, "end_frame": 1302, "kind": "short_high_energy_burst",
            "speaker": "未归属", "text": None,
            "note": "5 帧（0.167 s）短促高能量脉冲，1297 帧约 -17 dBFS；无逐字依据，可能是语气词、短笑或后期音效，不能当作台词。",
        },
        {
            "id": "closeup_low_activity", "start_frame": 1308, "end_frame": 1354, "kind": "low_level_activity_closeup",
            "intervals": [[1308, 1316], [1316, 1333], [1343, 1354]], "speaker": "未归属", "text": None,
            "note": "1316 切近景前后的低能量、弱周期活动（帧级 RMS 约 -36~-37 dBFS 均值），中间夹 1333–1343 安静间隙；可能为呼吸、余音、音乐/音效。前轮称此处“音效和笑声把停顿放大”，无逐字依据，不当作可辨台词。",
        },
        {
            "id": "U_control_precut", "start_frame": 2340, "end_frame": 2348, "kind": "control_precut_transition_activity",
            "speaker": "未归属（过渡画面 shot=-1，不是李艺彤镜头）", "text": None,
            "note": "78.00–78.27 为 2348 切回李艺彤之前的高能量活动（约 -10~-17 dBFS，过渡/前镜），与“沉默”喊话或音乐/现场声相邻但无法确认；不可对位李艺彤的脸，也不计为她的发言。",
        },
        {
            "id": "U_control_li_shot", "start_frame": 2348, "end_frame": 2410, "kind": "control_laughter_vocal_mix",
            "speaker": "现场多人/无法分离（含李艺彤笑）", "text": None,
            "note": "78.27–80.33 连续高能量人声样活动；前轮记 2348“有人喊了声‘沉默’，她紧接着俯身笑了”、2361“开怀”、2406“收敛”，S07 笑意 2359–2411。但 VAD 无法区分她本人笑声、旁人笑声、音乐/音效；不得把整段声音或响度当作她个人情绪。",
        },
        {
            "id": "U_control_resume", "start_frame": 2425, "end_frame": 2430, "kind": "control_activity_resumes_window_clipped",
            "speaker": "未归属", "text": None,
            "note": "80.83 起再次出现高能量活动，窗口在 81.00 截断；活动延续到 2446（81.53）或更后。",
        },
        {
            "id": "U_after_core", "start_frame": 1560, "end_frame": 1591, "kind": "speech_activity_beyond_core",
            "speaker": "likely 李艺彤（未确认）", "text": None,
            "note": "核心窗 52.0 截断后，语音活动继续到 53.033（1591）；之后 53.43 切镜。词句未在本次核心段逐字核对。",
        },
    ]
    out = []
    for it in items:
        a, b = it["start_frame"], it["end_frame"]
        f = f0[a:b]
        out.append({
            **it,
            "start": s_of(a), "end": s_of(b),
            "duration_s": round((b - a) / FPS, 3),
            "vad_active_frames": int(speech[a:b].sum()),
            "voiced_frames": int(voiced[a:b].sum()),
            "rms_db_mean": rnd(np.mean(db[a:b])),
            "rms_db_max": rnd(np.max(db[a:b])),
            "f0_hz_median": rnd(np.nanmedian(f)) if np.isfinite(f).any() else None,
        })
    return out


# ------------------------------ 5. 段/停顿描述 ------------------------------
SPEECH_NOTES = {
    (1044, 1108): "D1 靳梦佳提问的可闻前段（镜头 8，提问者未入镜测量）；切点 1108 在句中。",
    (1108, 1200): "D1 提问延续跨切点（1108）→ 约 37.57 后为李艺彤接话/重复“小白”等；VAD 连续，说话人切换未由声纹确认。",
    (1211, 1254): "D2 迟疑“就是……嗯……”的前段；含 1224–1229 第一次近闭眼、1242 轻微笑意峰。切点 1254 在长音中段。",
    (1254, 1288): "D2 长“嗯”尾（至约 42.03）→ D3 追问（约 42.13–42.93）；含 1285 第二次近闭眼起点。",
    (1297, 1302): "短促高能量脉冲（5 帧）；无逐字依据，未归属。",
    (1308, 1316): "近景前/内的低能量、弱周期活动；未逐字，可能为呼吸/余音/音效。",
    (1316, 1333): "近景内低能量活动；含 S03 笑意峰 1330；跨 1316 切点，已拆开。",
    (1343, 1354): "近景内低能量活动；未逐字，不当作台词。",
    (1372, 1439): "现场笑声/打趣/音效混合段；D4 旧稿把它记作“这个能问吗”（常雷）所在窗口，但词界与单人声源不可辨；非李艺彤单人发言。",
    (1443, 1482): "D5 “面露难色”可闻活动段（切镜后 4 帧低能量间隙之后起）；字界近似。",
    (1495, 1528): "D6 主句活动段（“不想总是提这个事情”，可能含“但是”）；旧窗口起于 49.5，本段从 49.83 起；字界近似。",
    (1544, 1560): "D7 解释继续；无逐字稿；活动延续到窗口外 53.03。",
    (2340, 2348): "对照窗起点：切回李艺彤前的高能量活动（shot=-1 过渡/前镜，可能“沉默”喊话/音乐）；未归属。",
    (2348, 2410): "切回李艺彤后的连续高能量人声样活动（S07 笑意 2359–2411）；含她本人笑与旁人/音效，不可整体归为她。",
    (2425, 2430): "80.83 起再次出现活动；窗口截断，延续到窗口外。",
}


def speech_and_pause_tables(speech, f0, voiced, db, cuts, windows, win_stats):
    """window: (name, lo, hi)。返回 speech_segments / pause_segments / short_gaps。"""
    segs, pauses, short = [], [], []
    sid = 0
    pid = 0
    for name, lo, hi in windows:
        for r in clip_runs_to_window(global_runs(speech), cuts, lo, hi):
            a, b = r["start_frame"], r["end_frame"]
            sid += 1
            f = f0[a:b]
            segs.append({
                "id": f"S{sid:02d}", "window": name,
                "start_frame": a, "end_frame": b, "start": s_of(a), "end": s_of(b),
                "duration_s": round((b - a) / FPS, 3), "frames": b - a,
                "shots": sorted({int(x) for x in _shots(a, b)}),
                "shot_at_start": int(_shots(a, b)[0]),
                "cut_split": r["cut_split"], "cut_split_at_frames": r["cuts_inside_original"],
                "truncated_start": r["truncated_start"], "truncated_end": r["truncated_end"],
                "vad_active_frames": int(speech[a:b].sum()),
                "voiced_frames": int(voiced[a:b].sum()),
                "mean_rms_db": rnd(np.mean(db[a:b])),
                "max_rms_db": rnd(np.max(db[a:b])),
                "f0_hz_median": rnd(np.nanmedian(f)) if np.isfinite(f).any() else None,
                "f0_hz_range": [rnd(np.nanmin(f)), rnd(np.nanmax(f))] if np.isfinite(f).any() else None,
                "note": SPEECH_NOTES.get((a, b), "未逐字核对；以 audio_features.csv 的逐帧值为准。"),
            })
    gaps = global_runs(~speech)
    for r in clip_runs_to_window(gaps, cuts, windows[0][1], windows[0][2]):
        a, b = r["start_frame"], r["end_frame"]
        add_pause = (b - a) >= VAD_PARAMS["min_pause_frames"]
        rec = None
        if add_pause:
            pid += 1
            rec = {
                "id": f"P{pid:02d}", "window": "core",
                "start_frame": a, "end_frame": b, "start": s_of(a), "end": s_of(b),
                "duration_s": round((b - a) / FPS, 3), "frames": b - a,
                "shots": sorted({int(x) for x in _shots(a, b)}),
                "mean_rms_db": rnd(np.mean(db[a:b])), "min_rms_db": rnd(np.min(db[a:b])), "max_rms_db": rnd(np.max(db[a:b])),
                "crosses_shot_cut": False,
                "cut_split": r["cut_split"], "cut_split_at_frames": r["cuts_inside_original"],
                "truncated_by_window_edge": bool(r["truncated_start"] or r["truncated_end"]),
                "start_edge": _edge(f"{a}", speech, cuts, lo=windows[0][1], hi=windows[0][2], at="start"),
                "end_edge": _edge(f"{b}", speech, cuts, lo=windows[0][1], hi=windows[0][2], at="end"),
                "note": "",
            }
            pauses.append(rec)
        else:
            short.append({"window": "core", "start_frame": a, "end_frame": b, "start": s_of(a), "end": s_of(b), "duration_s": round((b - a) / FPS, 3), "frames": b - a, "reason": "shorter_than_min_pause", "cut_split": r["cut_split"], "cuts_inside_original": r["cuts_inside_original"], "truncated_by_window_edge": bool(r["truncated_start"] or r["truncated_end"])})
    for r in clip_runs_to_window(gaps, cuts, windows[1][1], windows[1][2]):
        a, b = r["start_frame"], r["end_frame"]
        if (b - a) >= VAD_PARAMS["min_pause_frames"]:
            pid += 1
            rec = {
                "id": f"P{pid:02d}", "window": "contrast",
                "start_frame": a, "end_frame": b, "start": s_of(a), "end": s_of(b),
                "duration_s": round((b - a) / FPS, 3), "frames": b - a,
                "shots": sorted({int(x) for x in _shots(a, b)}),
                "mean_rms_db": rnd(np.mean(db[a:b])), "min_rms_db": rnd(np.min(db[a:b])), "max_rms_db": rnd(np.max(db[a:b])),
                "crosses_shot_cut": False,
                "cut_split": r["cut_split"], "cut_split_at_frames": r["cuts_inside_original"],
                "truncated_by_window_edge": bool(r["truncated_start"] or r["truncated_end"]),
                "start_edge": _edge(f"{a}", speech, cuts, lo=windows[1][1], hi=windows[1][2], at="start"),
                "end_edge": _edge(f"{b}", speech, cuts, lo=windows[1][1], hi=windows[1][2], at="end"),
                "note": "",
            }
            pauses.append(rec)
        else:
            short.append({"window": "contrast", "start_frame": a, "end_frame": b, "start": s_of(a), "end": s_of(b), "duration_s": round((b - a) / FPS, 3), "frames": b - a, "reason": "shorter_than_min_pause", "cut_split": r["cut_split"], "cuts_inside_original": r["cuts_inside_original"], "truncated_by_window_edge": bool(r["truncated_start"] or r["truncated_end"])})
    return segs, pauses, short


_SHOT = None


def _shots(a, b):
    return _SHOT[a:b]


def _edge(frame_token, speech, cuts, lo, hi, at):
    f = int(frame_token)
    if at == "start":
        if f <= lo:
            return "window_start"
        if f in cuts:
            return "shot_cut"
        if speech[f - 1] and not speech[f]:
            return "speech_end"
        return "other"
    if f >= hi:
        return "window_end"
    if f in cuts:
        return "shot_cut"
    if speech[f] and not speech[f - 1]:
        return "speech_onset"
    return "other"


PAUSE_META = {
    (1020, 1028): dict(role="leading_quiet_truncated", dialogue_relevance="edge_truncated", before="窗口起点（前一语音在 34.0 前结束，未纳入）", after="静音延续至 34.267 切点", note="窗口边缘截断；时长不是完整停顿，不计入停顿统计。"),
    (1028, 1044): dict(role="leading_quiet_in_asker_shot", dialogue_relevance="pre_question_quiet", before="1028 切到提问者镜头（-1）", after="D1 可闻起点 34.800", note="切到提问者镜头后的 0.533 s 静音，随后问题开始；起点为切点而非语音终了。"),
    (1204, 1211): dict(role="hesitation_pause_before_D2_after_cut", dialogue_relevance="dialogue_cut_bounded", before="1200–1204 有 4 帧低能量（0.133 s，低于最小停顿，未单列）；1204 切镜（镜头 9→10）", after="D2 起音 40.367", note="40.000–40.367 的低能量被 1204 切点拆成 4 帧 + 7 帧；本段 0.233 s 起于切点，不计入“完整语音边界停顿”统计，也不与切前 4 帧合并。旧稿 cue 1199/1204 正落在这一低能量段及其切点附近。"),
    (1288, 1297): dict(role="pause_after_D3_question", dialogue_relevance="dialogue", before="D3 句尾 42.933（含闭眼起点 42.833）", after="1297 短促高能量脉冲（43.233）", note="追问结束后的 0.30 s 安静；位于 1316 切近景之前。"),
    (1302, 1308): dict(role="closeup_low_activity_gap", dialogue_relevance="non_dialogue_gap", before="1297–1302 短脉冲结束", after="1308 低能量活动", note="近景内的安静间隙，与音乐/呼吸/音效混在一起，不当作对话轮次停顿。"),
    (1333, 1343): dict(role="closeup_low_activity_gap", dialogue_relevance="non_dialogue_gap", before="1316–1333 低能量活动（含笑意峰 1330）", after="1343 低能量活动", note="近景内的安静间隙；不得据此推断“冷场”或现场真实停顿长度。"),
    (1354, 1365): dict(role="cut_straddling_quiet_left_fragment", dialogue_relevance="cut_bounded", before="1343–1354 低能量活动", after="1365 切回现场全景（切点）", note="45.133–45.733 的 0.60 s 低能量段被 1365 切点拆成两段；本段 0.367 s 止于切点，不是独立停顿。"),
    (1365, 1372): dict(role="cut_straddling_quiet_right_fragment", dialogue_relevance="cut_bounded", before="1365 切回现场全景（切点）", after="1372 起笑声/打趣/音效混合活动", note="同一 0.60 s 低能量段在切点后的 0.233 s 片段；与上一段同组（G_45.133-45.733），跨切点不得合并归因。"),
    (1482, 1495): dict(role="pause_before_D6", dialogue_relevance="dialogue", before="D5 活动段在 49.400 结束", after="D6 弱起 49.567；主句明显起点 49.867", note="“面露难色”之后、“不想总是提”之前的停顿；弱起（可能“但是”/吸气）计在 D6 内，故停顿边界 49.400–49.833。"),
    (1528, 1544): dict(role="pause_mid_answer_before_D7_context", dialogue_relevance="dialogue", before="D6 活动段在 50.933 结束", after="D7 上下文活动起点 51.467", note="句内停顿 0.533 s；之后她继续解释（无逐字稿，D7 仅占位）。"),
    (2410, 2425): dict(role="contrast_lull", dialogue_relevance="non_dialogue_gap", before="2348–2410 活动段结束（S07 笑意至 2411）", after="2425 起再次活动（窗口截断）", note="对照窗内 0.50 s 的相对安静；全窗为笑声/人声/音效混合，不能把该 lull 读作对话停顿或李艺彤情绪回落。"),
}


def decorate_pauses(pauses):
    for p in pauses:
        key = (p["start_frame"], p["end_frame"])
        meta = PAUSE_META.get(key)
        if meta:
            p.update({k: v for k, v in meta.items() if k in ("role", "dialogue_relevance", "before", "after", "note")})
        else:
            p.setdefault("role", "unspecified")
            p.setdefault("dialogue_relevance", "unspecified")
            p.setdefault("before", "")
            p.setdefault("after", "")
            p.setdefault("note", "")
        p["complete_speech_bounded"] = bool(p["start_edge"] == "speech_end" and p["end_edge"] == "speech_onset")
        p["count_in_pause_duration_stats"] = bool(p["complete_speech_bounded"] and not p["cut_split"] and not p["truncated_by_window_edge"])
        if p["role"].startswith("cut_straddling"):
            p["same_gap_group"] = "G_45.133-45.733"
            p["gap_group_span_s"] = [45.133, 45.733]
    return pauses


def pause_duration_stats(pauses, window):
    ps = [p for p in pauses if p["window"] == window and p["count_in_pause_duration_stats"]]
    d = [p["duration_s"] for p in ps]
    if not d:
        return {"n": 0}
    return {
        "n": len(d), "total_s": round(sum(d), 3), "mean_s": round(float(np.mean(d)), 3),
        "median_s": round(float(np.median(d)), 3), "min_s": round(min(d), 3), "max_s": round(max(d), 3),
        "ids": [p["id"] for p in ps],
        "criterion": "完整、两端均为语音边界、且内部不含镜头切点的停顿",
    }


# ------------------------------ 6. 探索性笑声测试（不可靠，不输出候选） ------------------------------
def laughter_exploration(blocks, windows):
    """10 ms RMS 包络 + 2.5–9 Hz 调制。用已知正常句做对照。结论：不可区分，不输出候选。"""
    hop = 480  # 10 ms
    n = (blocks.size - 1600) // hop + 1
    raw = blocks.reshape(-1)
    env = np.array([np.sqrt(np.mean(raw[i * hop:i * hop + 960] ** 2)) for i in range(n)])
    fs = 100.0
    sos = butter(4, [2.5, 9.0], btype="bandpass", fs=fs, output="sos")
    mod = sosfiltfilt(sos, env)

    def feat(a, b):
        t0, t1 = int(a / FPS * fs), int(b / FPS * fs)
        e = env[t0:t1]
        mm = mod[t0:t1]
        if e.size < 5:
            return None
        pk, _ = find_peaks(mm, distance=6, prominence=max(0.2 * mm.std(), 1e-5))
        return {
            "mean_rms_db": rnd(20 * np.log10(max(float(np.mean(e)), 1e-9))),
            "env_std_db": rnd(20 * np.log10(max(float(np.std(e)), 1e-9))),
            "env_cv": rnd(float(np.std(e) / max(np.mean(e), 1e-9)), 3),
            "mod_ratio_2p5_9hz": rnd(float(np.var(mm) / max(np.var(e), 1e-12)), 3),
            "mod_peak_rate_hz": rnd(len(pk) / ((b - a) / FPS), 1),
        }

    probe = {
        "known_laughter_context_core_45.50-47.93": (1365, 1439),
        "core_answer_48.10-49.40": (1443, 1482),
        "core_answer_49.83-50.93": (1495, 1528),
        "core_question_34.80-36.93": (1044, 1108),
        "core_long_vowel_41.10-42.03": (1233, 1261),
        "control_78.27-80.33": (2348, 2410),
        "reference_speech_55.30-58.43": (1659, 1753),
        "reference_speech_62.27-64.57": (1868, 1937),
    }
    res = {k: feat(*v) for k, v in probe.items()}
    return {
        "attempted": True,
        "method": "10 ms RMS envelope (20 ms window), 4th-order Butterworth band-pass 2.5–9 Hz on envelope, modulation variance ratio + peak rate; compared against ordinary speech spans.",
        "probe": res,
        "reliable": False,
        "conclusion": "不可靠：正常音节率与笑声在 2.5–9 Hz 包络调制上重叠（如 34.80–36.93 提问 mod_ratio 0.65 vs 45.50–47.93 笑声混合 0.41；48.10–49.40 正常回答 0.33）；且无法区分说话人、音乐、音效。",
        "candidates_emitted": [],
        "note": "按要求“若不可靠则不输出”：不给出自动疑似笑声段。前轮人工记录的“现场笑声/她也笑了/笑开”仅作为语境提示列在 dialogue_alignment.json，不是声学分类结果，也不是李艺彤专属或情绪证据。",
    }


# ------------------------------ 7. 主流程 ------------------------------
def main():
    global _SHOT
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg, core_s, contrast_s = load_config()
    core_lo, core_hi = int(round(core_s[0] * FPS)), int(round(core_s[1] * FPS))
    ctrl_lo, ctrl_hi = int(round(contrast_s[0] * FPS)), int(round(contrast_s[1] * FPS))
    windows = [("core", core_lo, core_hi), ("contrast", ctrl_lo, ctrl_hi)]

    print("== V5 audio analysis / 李艺彤 90 s ==")
    print(f"root: {ROOT}")

    wav_float, wav_info = load_wav()
    blocks = wav_float.reshape(N_FRAMES, HOP)
    rms_lin = np.sqrt(np.mean(blocks * blocks, axis=1))
    rms_max = float(rms_lin.max())
    rms_norm = np.clip(rms_lin / max(rms_max, 1e-12), 0.0, 1.0)
    db = 20.0 * np.log10(np.maximum(rms_lin, 10.0 ** (DB_FLOOR / 20.0)))
    wav_info["rms_peak_frame"] = int(np.argmax(rms_lin))
    wav_info["rms_peak_time_s"] = s_of(int(np.argmax(rms_lin)))
    wav_info["rms_peak_dbfs"] = rnd(db.max())
    wav_info["source_verification"] = verify_against_source(wav_float)

    metrics = load_metrics()
    _SHOT = metrics["shot"]
    cuts = shot_cut_frames(metrics["shot"])

    centroid, flatness, zcr = compute_spectral(blocks)
    speech, raw_speech, dbs, noise, thr = compute_vad(db, cuts)
    f0, voiced, yin_conf, nccf = compute_f0(blocks, speech)

    print(f"audio: {wav_info['source_samples']} samples / {wav_info['source_duration_s']:.3f} s -> padded {wav_info['missing_samples_padded_with_zero']} samples; corr w/ source stereo mean = {wav_info['source_verification'].get('pearson_corr')}")
    print(f"shot cuts (all): {cuts}")
    print(f"VAD: speech frames {int(speech.sum())}/{N_FRAMES} ({speech.mean()*100:.1f}%); threshold core median {np.median(thr[core_lo:core_hi]):.1f} dBFS, contrast median {np.median(thr[ctrl_lo:ctrl_hi]):.1f} dBFS")
    print(f"F0: voiced frames {int(voiced.sum())}; core {int(voiced[core_lo:core_hi].sum())}; contrast {int(voiced[ctrl_lo:ctrl_hi].sum())}")

    # ---- 逐帧 CSV ----
    feat_path = OUT_DIR / "audio_features.csv"
    with open(feat_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time", "rms_db", "rms_norm", "speech", "voiced", "f0_hz", "spectral_centroid", "spectral_flatness", "zcr"])
        for i in range(N_FRAMES):
            w.writerow([
                i, f"{i / FPS:.4f}", f"{db[i]:.2f}", f"{rms_norm[i]:.4f}",
                int(speech[i]), int(voiced[i]),
                (f"{f0[i]:.1f}" if voiced[i] else ""),
                f"{centroid[i]:.1f}", f"{flatness[i]:.6g}", f"{zcr[i]:.4f}",
            ])
    print("wrote", feat_path.relative_to(ROOT), "rows", N_FRAMES)

    # ---- 段与停顿 ----
    def win_stats_placeholder():
        return {}

    segs, pauses, short_gaps = speech_and_pause_tables(speech, f0, voiced, db, cuts, windows, {})
    pauses = decorate_pauses(pauses)
    # formal invariants
    for p in pauses:
        for c in cuts:
            if p["start_frame"] < c < p["end_frame"]:
                raise AssertionError(f"pause {p['id']} crosses cut {c}")
        p["crosses_shot_cut"] = False
    for sg in short_gaps:
        sg["note"] = "低于最小停顿 (5 帧/0.167 s)，不列入 pause_segments。"
        if sg["window"] == "core" and sg["start_frame"] == 1200:
            sg["note"] = "低于最小停顿；与 P03 同属 40.000–40.367 的低能量，因 1204 切点被拆成 4 帧（本段）+ 7 帧（P03）。"
        elif sg["window"] == "core" and sg["start_frame"] == 1439:
            sg["note"] = "低于最小停顿；位于 1439 切镜后、D5 起音（1443）前，不列入 pause_segments。"

    # 逐段统计
    def seg_stats(a, b):
        f = f0[a:b]
        v = voiced[a:b]
        act = speech[a:b]
        return {
            "rms_db_all": describe(db[a:b]),
            "rms_db_speech": describe(db[a:b][act]),
            "f0_voiced_hz": {**(describe(f[v]) or {}), "voiced_frames": int(v.sum()), "speech_frames": int(act.sum()), "voiced_share_of_speech": rnd(v.sum() / max(act.sum(), 1), 3)},
            "spectral_centroid_hz_speech": describe(centroid[a:b][act]),
            "spectral_flatness_speech": describe(flatness[a:b][act], 4),
            "zcr_speech": describe(zcr[a:b][act], 4),
            "vad": {
                "active_frames": int(act.sum()), "active_ratio": rnd(float(act.mean()), 3),
                "quiet_frames": int((~act).sum()),
                "noise_floor_db": describe(noise[a:b]), "threshold_db": describe(thr[a:b]),
            },
        }

    ws = {name: seg_stats(lo, hi) for name, lo, hi in windows}
    all_stats = seg_stats(0, N_FRAMES)
    for name, lo, hi in windows:
        w = ws[name]
        w["start_frame"], w["end_frame"] = lo, hi
        w["start"], w["end"] = s_of(lo), s_of(hi)
        w["duration_s"] = round((hi - lo) / FPS, 3)
        w["speech_segment_ids"] = [s["id"] for s in segs if s["window"] == name]
        w["pause_segment_ids"] = [p["id"] for p in pauses if p["window"] == name]
        w["pause_duration_stats"] = pause_duration_stats(pauses, name)
        w["speech_activity_stats"] = {
            "speech_segments": len(w["speech_segment_ids"]),
            "active_frames": int(speech[lo:hi].sum()),
            "active_ratio": rnd(float(speech[lo:hi].mean()), 3),
            "pause_segments": len(w["pause_segment_ids"]),
            "reported_pause_total_s": round(sum(p["duration_s"] for p in pauses if p["window"] == name), 3),
            "subthreshold_gap_frames": int(sum(x["frames"] for x in short_gaps if x["window"] == name)),
        }

    # ---- 对话对齐 ----
    utterances = build_utterances(metrics, f0, voiced, speech, db)
    unattributed = build_unattributed(metrics, f0, voiced, speech, db)

    # 原始 blink 阈值 run（供“其他闭眼候选”，明确非人工复核）
    valid = metrics["valid"] > 0
    raw_blink = (metrics["blink"] >= 0.35) & valid
    blink_runs = []
    for a, b in global_runs(raw_blink):
        if b <= core_lo or a >= core_hi:
            if b <= ctrl_lo or a >= ctrl_hi:
                continue
        if b > core_lo and a < core_hi:
            lo, hi = max(a, core_lo), min(b, core_hi)
            inner = [c for c in cuts if lo < c < hi]
            bounds = [lo] + inner + [hi]
            for x, y in zip(bounds, bounds[1:]):
                blink_runs.append({"window": "core", "start_frame": x, "end_frame": y, "start": s_of(x), "end": s_of(y), "frames": y - x, "max_blink": rnd(np.nanmax(metrics["blink"][x:y]), 3), "cut_split": bool(inner)})
        if b > ctrl_lo and a < ctrl_hi:
            lo, hi = max(a, ctrl_lo), min(b, ctrl_hi)
            blink_runs.append({"window": "contrast", "start_frame": lo, "end_frame": hi, "start": s_of(lo), "end": s_of(hi), "frames": hi - lo, "max_blink": rnd(np.nanmax(metrics["blink"][lo:hi]), 3), "cut_split": False})

    # 兄弟模块的 smile_events / events 只读引用（存在时）
    smile_events = read_optional_json(SMILE_EVENTS_PATH)
    sibling_events = read_optional_json(EVENTS_PATH)
    smile_refs = []
    if isinstance(smile_events, list):
        for s in smile_events:
            smile_refs.append({
                "event_id": s.get("event_id"), "start_frame": s.get("start"), "apex_frame": s.get("apex"), "end_frame": s.get("end"),
                "start": s.get("start_s"), "apex": s.get("apex_s"), "end": s.get("end_s"),
                "smile_peak_smooth": s.get("smile_peak"), "smile_peak_raw": s.get("smile_peak_raw"),
                "shots": s.get("shots"), "cut_limited": s.get("cut_limited"), "cut_bridged": s.get("cut_bridged"),
            })
    event_refs = []
    if isinstance(sibling_events, list):
        for e in sibling_events:
            event_refs.append({
                "event_id": e.get("event_id"), "source_start": e.get("source_start"), "source_peak": e.get("source_peak"), "source_end": e.get("source_end"),
                "source_start_s": e.get("source_start_s"), "source_peak_s": e.get("source_peak_s"), "source_end_s": e.get("source_end_s"),
                "dialogue_ids": [d.get("id") for d in e.get("dialogue", [])],
            })

    # 人工复核的闭眼锚点（来自前轮 li90.json eye 块；与 events.json E01/E02 一致）
    b01_frames, b02_frames = (1224, 1230), (1285, 1316)  # 左闭右开；B02 仅算到切镜前
    b01 = {
        "id": "B01_short_close", "kind": "close_eye_manually_reviewed", "reviewed": True,
        "start_frame": b01_frames[0], "end_frame": b01_frames[1], "end_frame_inclusive": b01_frames[1] - 1,
        "start": s_of(b01_frames[0]), "end": s_of(b01_frames[1]), "frames": b01_frames[1] - b01_frames[0], "duration_s": round((b01_frames[1] - b01_frames[0]) / FPS, 3),
        "shot": int(metrics["shot"][1224]),
        "raw_blink_at_start": rnd(metrics["blink"][1224], 3), "raw_blink_max": rnd(np.nanmax(metrics["blink"][1224:1230]), 3),
        "ear_min": rnd(np.nanmin(metrics["ear"][1224:1230]), 3),
        "source": "前轮人工复核 li90.json eye 块 [1224,1230)；本次复核 raw blink 1224–1229 = 0.55/0.49/0.57/0.56/0.52/0.51，1230 = 0.28；与 events.json E01 的 6 帧一致。",
        "relation": "早于 D3 可闻起点 42.133 约 1.33 s，也早于旧窗起点 41.77 约 0.97 s；在 D2 长音“嗯”（41.10–42.03）期间；随后 S02 轻微笑意 1230–1248。",
    }
    b02 = {
        "id": "B02_long_close_cut_limited", "kind": "close_eye_manually_reviewed", "reviewed": True,
        "start_frame": b02_frames[0], "end_frame": b02_frames[1], "end_frame_inclusive": b02_frames[1] - 1,
        "start": s_of(b02_frames[0]), "end": s_of(b02_frames[1]), "frames": b02_frames[1] - b02_frames[0], "duration_s": round((b02_frames[1] - b02_frames[0]) / FPS, 3),
        "shot": int(metrics["shot"][1285]), "cut_limited": True, "cut_at_frame": 1316,
        "raw_blink_at_start": rnd(metrics["blink"][1285], 3), "raw_blink_max": rnd(np.nanmax(metrics["blink"][1285:1316]), 3),
        "ear_min": rnd(np.nanmin(metrics["ear"][1285:1316]), 3),
        "source": "前轮人工复核 li90.json eye 块 [1285,1316)；本次复核 raw blink 1284=0.333 → 1285=0.598，1315=0.625；只算到切镜前（31 帧），与 events.json E02 一致。",
        "relation": "起点 42.833 s 落在 D3 可闻发声段 42.133–42.933 的最后约 0.10 s；随后 1306（43.533）S03 笑意起、1330（44.333）达峰，眼睛仍近闭。",
        "continuation_after_cut": "1316 切近景后 raw blink 仍 ≥0.35 直至 1442（48.067 s；1316–1442 连段），跨 1365 切回全景仍高（1365=0.54、1405=0.68、1439=0.68）；1441→1443 由 0.37 → 0.26 → 0.18 回落，与 D5 发声起点 1443（48.100）重合。故不能把“闭眼时长”写成仅 1.03 s，也不能把切镜后的时长直接接到现场。",
    }
    reopen = {
        "id": "B02_eye_reopen_after_laugh", "kind": "eye_reopen_raw_threshold_crossing", "reviewed": False,
        "start_frame": 1441, "end_frame": 1443, "start": s_of(1441), "end": s_of(1443),
        "raw_blink": [rnd(metrics["blink"][f], 2) for f in (1440, 1441, 1442, 1443)],
        "note": "raw blink 1440=0.58、1441=0.37、1442=0.26、1443=0.18；仅说明睁眼过程，不是独立复核事件。",
    }
    other_blinks = [b for b in blink_runs if not (b["window"] == "core" and b["start_frame"] == 1224) and not (b["window"] == "core" and 1285 <= b["start_frame"] < 1316)]
    # 去掉 B02 在 1316–1442 的跨切点长段，它已写入 B02.continuation_after_cut；其余短 run 留作候选
    secondary_blinks = []
    for b in other_blinks:
        if b["window"] == "core" and 1316 <= b["start_frame"] < 1443 and b["end_frame"] <= 1443:
            continue
        # 窗口边缘截断标记：原 run 是否延伸到窗口外（从原始 blink 连段判断）
        secondary_blinks.append({**b, "reviewed": False, "truncated_by_window_edge": bool(b["window"] == "core" and b["start_frame"] == 1558), "note": "raw blink≥0.35 连段（未做前轮式人工复核，且未做眨眼/眯眼区分）；仅作候选。1558–1560 段在窗口 52.0 处截断（原连段到 1562）。"})

    # key alignments（人工撰写的跨模态对齐陈述）
    key_alignments = [
        {"id": "K01", "frames": [1020, 1027], "time": [34.0, 34.267], "kind": "pre_question_smile", "dialogue_ids": [], "facial_ref": "S01", "note": "问题提出前，S01 闭口笑意峰值 1024（34.133，平滑 smile 0.861 / 原始 0.858，见 smile_events.json）；1028 才切到提问者，不能把这次笑算成对任何提问的回答。"},
        {"id": "K02", "frames": [1044, 1127], "time": [34.8, 37.567], "kind": "question_1_audio_extent", "dialogue_ids": ["D1"], "note": "可闻语音 34.800 起；1108（36.933）切回李艺彤时问句仍在继续；约 37.50–37.57 短下探后由新音色接话。旧窗口 34.27–36.90 的起止都是剪辑点，不是声学句界。"},
        {"id": "K03", "frames": [1211, 1227], "time": [40.367, 40.933], "kind": "hesitation_first_sustained_voicing", "dialogue_ids": ["D2"], "note": "“就是……”段（按 li_story 词序推断）：音高约 370→220 Hz 下滑；vocalic，非笑声音效可判。"},
        {"id": "K04", "frames": [1224, 1230], "time": [40.8, 41.0], "kind": "close_eye_onset_and_reopen", "dialogue_ids": ["D2"], "facial_ref": "B01", "note": "第一次近闭眼 6 帧（40.80–41.00）；发生时 D2 长“嗯”（41.10–42.03）尚未开始，距 D3 可闻起点 42.133 还有 1.33 s，因此不是对“你谈过恋爱吗”的直接反应。"},
        {"id": "K05", "frames": [1230, 1248], "time": [41.0, 41.6], "kind": "brief_smile_after_close", "dialogue_ids": ["D2"], "facial_ref": "S02", "note": "S02 轻微笑意 1230–1248、峰值 1242（41.400，原始 smile 0.228 / 平滑 0.219），与长“嗯”（41.10–42.03）重叠；在追问之前。"},
        {"id": "K06", "frames": [1264, 1288], "time": [42.133, 42.933], "kind": "question_2_audio_extent", "dialogue_ids": ["D3"], "note": "可闻追问 42.133–42.933；旧窗口 41.77–42.83 前移约 0.36 s 起、提前 0.10 s 止。"},
        {"id": "K07", "frames": [1285, 1288], "time": [42.833, 42.933], "kind": "close_eye_onset_overlaps_question_tail", "dialogue_ids": ["D3"], "facial_ref": "B02", "note": "第二次近闭眼起点 1285（42.833）位于问句可闻段 42.133–42.933 的最后 3 帧（句尾“吗”弱周期段 42.73–42.93 内）；即闭眼开始于问句收尾，而不是问句完全结束后。"},
        {"id": "K08", "frames": [1306, 1354], "time": [43.533, 45.133], "kind": "smile_after_eye_close", "dialogue_ids": ["D3"], "facial_ref": "S03", "note": "S03 笑意 1306–1354，峰值 1330（44.333，平滑 0.572）；起点在 B02 起点后 0.70 s，峰值后 1.50 s；跨 1316 切近景；峰值时 raw blink≈0.65（眼仍近闭）。"},
        {"id": "K09", "frames": [1316, 1365], "time": [43.867, 45.5], "kind": "closeup_and_low_activity", "dialogue_ids": [], "note": "1316 切近景；原片 43.6–45.13 有低能量/弱周期活动与 1302–1308、1333–1343 等安静间隙。前轮称“音效和笑声把停顿放大”；无逐字依据，不应当作李艺彤台词或真实冷场长度。raw blink 仍 ≥0.35（至 1442）。"},
        {"id": "K10", "frames": [1365, 1439], "time": [45.5, 47.967], "kind": "wide_shot_laughter_and_aside", "dialogue_ids": ["D4"], "note": "1365 切回全景；45.73–47.97 连续高能量起伏，含现场笑声/打趣/音效；前轮 D4 记为常雷/旁观者“这个能问吗”；VAD 与 F0 无法分离短语或单人声源。45.133–45.733 的 0.60 s 低能量段被 1365 切点拆为 0.367+0.233 s，不合并计数或归因。"},
        {"id": "K11", "frames": [1439, 1443], "time": [47.967, 48.1], "kind": "cut_gap_then_speech", "dialogue_ids": ["D5"], "note": "1439 切镜；1439–1442 为 0.133 s 低能量间隙（低于最小停顿，不列 pause_segments）；1443 起发声。“面露难色”的可闻活动 48.10–49.40；raw blink 在 1441–1443 由 0.37 降到 0.18，睁眼与发声起点重合。"},
        {"id": "K12", "frames": [1462, 1471], "time": [48.733, 49.033], "kind": "brief_smile_during_self_description", "dialogue_ids": ["D5"], "facial_ref": "S05", "note": "S05 轻微笑意 1462–1471、峰值 1465（48.833，原始 0.430 / 平滑 0.357），落在 D5 可闻活动内；是“面露难色”话语期间的短暂笑意，不据此判定情绪。"},
        {"id": "K13", "frames": [1487, 1528], "time": [49.567, 50.933], "kind": "answer_activity", "dialogue_ids": ["D6"], "note": "弱起 49.57–49.83（可能“但是”/吸气）；主句明显能量 49.87 起；D6 活动段至 50.93。前轮手势 cue 1488/1490/1494（49.60–49.80）落在弱起段；raw blink 1493–1499（49.77–49.97）为短闭眼候选（未人工复核）。"},
        {"id": "K14", "frames": [1544, 1560], "time": [51.467, 52.0], "kind": "activity_resumes_after_pause", "dialogue_ids": ["D7"], "note": "50.93–51.47 停顿 0.533 s 后恢复活动；51.47–52.0 全为活动段，延续至 53.03。无逐字稿，D7 仅作上下文占位。"},
        {"id": "K15", "frames": [2340, 2348], "time": [78.0, 78.267], "kind": "control_precut_activity", "dialogue_ids": [], "note": "对照窗 78.00–78.27 是高能量过渡/前镜（metrics shot=-1，非李艺彤镜头）；之后 2348 才切回她。不可把此段声音对位到她的表情或当作她的发声。"},
        {"id": "K16", "frames": [2348, 2411], "time": [78.267, 80.367], "kind": "control_laugh_smile", "dialogue_ids": [], "facial_ref": "S07", "note": "2348 切回李艺彤；S07 笑意 2359–2411（起点 78.633，峰值 2368=78.933 平滑 0.830 / 原始 0.847；末 80.367），与 VAD 活动段 78.27–80.33 大体重叠。前轮在 2356/2368/2412 对时；raw blink 2400–2414 出现（笑眯/眨眼），S07 末段 2400–2411 嘴角从 0.67 回落到 0.08，坐直收敛。声音为现场笑声/人声/音效混合，不能整体归为她或当作真实快乐。"},
        {"id": "K17", "frames": [2410, 2425], "time": [80.333, 80.833], "kind": "control_lull", "dialogue_ids": [], "note": "对照窗内 0.50 s 相对安静（P11），随后 80.83 起再次活动并被窗口截断；全窗无逐字对话依据，不作话语事件。"},
    ]

    # 对照窗语境
    contrast_context = {
        "window": {"start": 78.0, "end": 81.0, "start_frame": ctrl_lo, "end_frame": ctrl_hi},
        "shot_structure": {"2340–2347": "shot -1（未测到李艺彤；过渡/前镜）", "2348–2460": "shot 24（李艺彤，78.267–82.033）"},
        "audible_events": "78.00–80.33 连续高能量活动（VAD），80.33–80.83 相对安静，80.83–81.00 再次活动（窗口截断；延续到 81.53）。",
        "prior_human_context": [
            "publish/Li90/分析与复现.md：现场喊出“沉默”前后，她俯身笑，再坐直；78.53、78.93、80.40 三个时点；音画不足以确认喊话者；数羊转场不能还原现场时长。",
            "li90.json cue@2348：有人喊了声“沉默”，她紧接着俯身笑了；cue@2409：旁边的人还在笑，她已经坐直，转头听下一句。",
            "li_story beats：2356（留意右边嘴角）、2361 开怀、2368 笑开、2387 身体前倾、2406 收敛。",
        ],
        "words_verified": None,
        "speaker_attribution": "无逐字稿；不能确认“沉默”喊话者，也不能把该窗活动归为李艺彤单人发声。",
        "note": "本窗只用于与核心段作可见动作/声音活动对照；不是话语事件表的一部分，也不用于推断她的真实情绪。",
    }

    dialogue = {
        "schema_version": "v5-dialogue-alignment-1",
        "run_id": RUN_ID,
        "generated_by": "scripts/v5/audio_analysis.py",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": "把前轮人工听校/原片字幕中的话语事件，与逐帧音频证据、镜头切点、面部动作锚点在时间上对齐。只覆盖核心段 34–52 s 的话语事件；78–81 s 仅作对照语境。",
        "scope": {
            "fps": FPS, "n_frames": N_FRAMES,
            "core_window": {"start": core_s[0], "end": core_s[1], "start_frame": core_lo, "end_frame": core_hi, "note": "左闭右开；含 34.0（1020）至 52.0（1560，不含）。"},
            "contrast_window": {"start": contrast_s[0], "end": contrast_s[1], "start_frame": ctrl_lo, "end_frame": ctrl_hi},
            "audio": wav_info["path"],
            "features_csv": "output/V5/20261217_0450_li_core/audio_features.csv",
            "audio_summary": "output/V5/20261217_0450_li_core/audio_summary.json",
        },
        "time_conventions": {
            "frame_time": "time = frame / 30 (s)；start 含、end 不含；duration = (end_frame-start_frame)/30。",
            "approx": "所有词级/短语级 start、end 均为 approximate：音频分辨率 33.3 ms，VAD 只能给活动段；没有 ASR、声纹或说话人分离。",
            "prior_window": "旧稿（configs/v5/analysis.json known_dialogue）时点，仅作对照；本轮 audio-refined start/end 见各事件的 start/end。",
            "sources": "source 帧以 30 fps 原片 frame 计；'卡黄问答' 的剪辑时间表是成片时间，未直接当作 source 帧使用。",
        },
        "speaker_disclaimer": "说话人来自前轮人工听校与原片字幕归属，未做声纹/说话人自动分离。D4 的常雷归属尤其只是原字幕标法；控制窗的“沉默”喊话者未知。",
        "utterances": utterances,
        "unattributed_or_secondary_activity": unattributed,
        "facial_action_anchors": {
            "close_eye_verified": [b01, b02],
            "eye_reopen_transition": reopen,
            "smile_events_ref": {
                "source": "output/V5/20261217_0450_li_core/smile_events.json（兄弟模块；存在时只读引用）",
                "events": smile_refs,
                "note": "平滑 smile 与原始 smile 均列出（smile_peak_smooth / smile_peak_raw）；S01/S02/S03/S05/S07 的起止/峰值以该文件为准。",
            },
            "other_raw_blink_candidates": secondary_blinks,
            "definitions": {
                "blink_verified": "前轮人工复核的两次近闭眼区间（li90.json eye 块）：B01 [1224,1230)、B02 [1285,1316)（B02 只算到切镜前）。",
                "raw_blink_run": "metrics.csv 的原始 blink 列 ≥0.35 且 valid=1 的连段；只作候选，不区分眨眼/眯眼/笑眯，也未做前轮式人工复核。",
                "smile": "smile_events.json 的事件（平滑/原始均列）；不是情绪判定。",
            },
        },
        "key_alignments": key_alignments,
        "review_cue_points": REVIEW_CUE_POINTS,
        "contrast_window_context": contrast_context,
        "v5_sibling_event_refs": event_refs,
        "evidence_sources": {
            "audio_features": "output/V5/20261217_0450_li_core/audio_features.csv（本轮实算）",
            "audio_summary": "output/V5/20261217_0450_li_core/audio_summary.json（本轮实算）",
            "face_metrics": "output/20261216_142907_li90c/metrics.csv（只读；blink/smile/ear/shot/valid）",
            **SRC,
        },
        "limitations": [
            "没有 ASR、声纹或说话人自动分离：text、speaker 与前轮时点来自人工听校/字幕资料；本文件只提供信号证据与近似边界，不能确认逐字内容、词序或说话人身份。",
            "词级时间不可核实：所有事件 start/end 为近似段界；同一 VAD 活动段可能含两个人（D1 跨切点延续、D2+D3 连续 40.37–42.93）。",
            "D4 “这个能问吗”无法从 45.73–47.97 的笑声/打趣/音效混合段中分离；45.5–47.9 只是旧稿窗口。",
            "D2 词序/词形在旧稿间不一致（“就是……嗯……” vs “嗯……就是……”）；本表按 li_story 与声学特征暂记，未由 ASR 核实。",
            "D6 的“但是”只见于 V5 计划文本；前轮核实的逐字稿是“不想总是提这个事情”。",
            "D5/D6 的起止按 VAD 活动段近似（48.10–49.40、49.57–50.93），不等于词界；D5 后的低能量弱起可能被归入 D6 或停顿。",
            "节目剪辑：36.93 切回李艺彤时问句仍在继续；41.8 前后有 1250–1254 快速过渡；43.87、45.50、47.97、78.27 均切镜。跨切点的声音/动作不能直接拼成同一现场时长；45.13–45.73 的安静段已按切点拆分。",
            "画面对齐只引用已复核的两次闭眼（B01/B02）与前轮 smile 事件；其余 raw blink 连段未经人工复核，不应当作新的情绪事件。",
            "控制窗 78–81 s 无逐字稿，且是李艺彤笑脸、旁人笑声、现场喊话/音乐/音效混合；不能把整窗响度或笑声当作她的个人情绪。",
            "前轮时点（特别是 configs/v5 的 D1–D7）是编辑/听校近似值；本轮 start/end 是依据能量/音高/谱特征的再估计，仍非词级真值。",
        ],
    }

    # 把对白对齐压缩引用放进 summary（避免 summary 依赖 dialogue 文件）
    summary = {
        "schema_version": "v5-audio-summary-1",
        "run_id": RUN_ID,
        "generated_by": "scripts/v5/audio_analysis.py",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": {
            "wav": wav_info,
            "source_mp4": str(SOURCE_MP4.relative_to(ROOT)).replace("\\", "/"),
            "metrics_csv": str(METRICS_PATH.relative_to(ROOT)).replace("\\", "/"),
            "configs_v5_analysis": str(CONFIG_PATH.relative_to(ROOT)).replace("\\", "/") if CONFIG_PATH.exists() else None,
            "note": "metrics.csv 只取 shot/valid/blink/ear/smile 等列用于镜头切点与动作对齐；不对其做任何修改。",
        },
        "windows": {
            "core": {"name": "核心测试段", "start": core_s[0], "end": core_s[1], "start_frame": core_lo, "end_frame": core_hi},
            "contrast": {"name": "对照组（笑意/现场笑）", "start": contrast_s[0], "end": contrast_s[1], "start_frame": ctrl_lo, "end_frame": ctrl_hi},
        },
        "methods": {
            "frame_alignment": "30 fps；每帧 1600 样本（48000 Hz）= 33.333 ms；frame f 对应样本 [1600f, 1600f+1600)。time = f/30。",
            "rms": "rms_db = 20*log10(sqrt(mean(x^2))/32768)，PCM16 满幅为 0 dBFS，底限 -100 dBFS。",
            "rms_norm": RMS_NORM_NOTE,
            "vad": {**VAD_PARAMS, "threshold_formula": "speech = median3(rms_db) > percentile10(rms_db, 301-frame centered window) + 10.0 dB", "edge_handling": "percentile_filter / median_filter mode=nearest", "cut_rule": "镜头切换用 metrics.csv 的 shot 列；相邻帧 shot 不同即切点（连续 -1 段 <3 帧视为旧镜头内过渡而忽略，本片仅帧 1252–1253）；跨切点不桥接短间隙；停顿与活动段一律在切点拆分。"},
            "f0": F0_PARAMS,
            "spectral": SPECTRAL_PARAMS,
        },
        "shot_cuts": {
            "all_90s": cuts,
            "core": [c for c in cuts if core_lo < c < core_hi],
            "contrast": [c for c in cuts if ctrl_lo < c < ctrl_hi],
            "core_detail": [
                {"frame": 1028, "time": 34.267, "kind": "cutaway_to_asker", "note": "镜头 8 → -1（提问者，未测李艺彤）；旧稿 D1 起点。"},
                {"frame": 1108, "time": 36.933, "kind": "cut_to_li", "note": "提问仍在继续；旧稿把 36.9 当作 D1 end。"},
                {"frame": 1204, "time": 40.133, "kind": "cut_within_li", "note": "镜头 9 → 10；D2 起音 1211 在其后。"},
                {"frame": 1254, "time": 41.8, "kind": "cut_within_li_after_fast_transition", "note": "1250–1254 有快速运动（帧差 33–46），1252–1253 无法跟踪；本脚本取 1254 为新镜头首帧，长音跨越此切点（1211–1288）。"},
                {"frame": 1316, "time": 43.867, "kind": "cut_to_closeup", "note": "B02 只算到切镜前；raw blink 在切后仍高。"},
                {"frame": 1365, "time": 45.5, "kind": "cut_to_wide", "note": "现场笑声/打趣/音效段起点；45.133–45.733 安静段被此切点拆开。"},
                {"frame": 1439, "time": 47.967, "kind": "cut", "note": "切后 4 帧低能量（0.133 s，低于最小停顿）→ D5 起音 1443。"},
            ],
            "contrast_detail": [
                {"frame": 2348, "time": 78.267, "kind": "cut_to_li", "note": "之前 2340–2347 为 shot -1 过渡/前镜；窗口起点 78.0 不在李艺彤镜头内。"},
            ],
            "note": "切点来自 metrics 的 shot 列（新镜头首帧）；帧差另以 cv2 抽查核对：1028/1108/1204/1316/1365/1439/2348 为硬切，1250–1254 为快速过渡，2345–2347 为过渡尾声。",
        },
        "speech_segments": segs,
        "pause_segments": pauses,
        "core_pauses": [p for p in pauses if p["window"] == "core"],
        "contrast_pauses": [p for p in pauses if p["window"] == "contrast"],
        "subthreshold_gaps": short_gaps,
        "pause_notes": {
            "minimum_reported_pause": "5 帧 = 0.167 s；更短的低能量间隙若不在切点处会被 VAD 桥接；在切点处保持为非活动但不列入 pause_segments。",
            "cut_splitting": "任何停顿/活动段都在镜头切点拆分；pause_segments 中不存在跨切点的停顿（程序断言）。",
            "current_cut_straddling_gap": "45.133–45.733（0.600 s）低能量段被 1365（45.500）拆成 P 两段（0.367 s + 0.233 s），共享 same_gap_group=G_45.133-45.733；不合并为一次停顿。",
            "subthreshold_cut_gap": "两处 4 帧（0.133 s）低谷低于最小停顿、不列入 pause_segments：1200–1204（1204 切点前，与 P03 同属 40.000–40.367 低能量，跨 1204 切点拆成 4+7 帧）与 1439–1443（1439 切镜后、D5 起音前）。",
            "pause_duration_stats": "只统计 complete_speech_bounded 且非切点拆分、非窗口截断的停顿；核心段 5 个（P04/P05/P06/P09/P10，合计 1.799 s，见 quick_facts.core_complete_pauses），另含切点边界/窗口边缘片段（P01–P03、P07–P08）。",
            "warning": "能量低≠对话停顿：43.87–45.50 近景中的安静间隙混有音乐/音效/呼吸；控制窗的 lull 也处于笑声/人声混合段。",
        },
        "volume_stats": {
            "core": {"all_frames": ws["core"]["rms_db_all"], "speech_frames": ws["core"]["rms_db_speech"], "non_speech_frames": describe(db[core_lo:core_hi][~speech[core_lo:core_hi]]), "rms_norm_all": describe(rms_norm[core_lo:core_hi])},
            "contrast": {"all_frames": ws["contrast"]["rms_db_all"], "speech_frames": ws["contrast"]["rms_db_speech"], "non_speech_frames": describe(db[ctrl_lo:ctrl_hi][~speech[ctrl_lo:ctrl_hi]]), "rms_norm_all": describe(rms_norm[ctrl_lo:ctrl_hi])},
            "all_90s": {"all_frames": all_stats["rms_db_all"], "speech_frames": all_stats["rms_db_speech"], "rms_norm_all": describe(rms_norm)},
            "reference": "rms_db 相对 PCM16 满幅；rms_norm 相对全 90 s 最大帧 RMS（见 source.wav.rms_peak_frame）。",
        },
        "f0_stats": {
            "core": ws["core"]["f0_voiced_hz"],
            "contrast": ws["contrast"]["f0_voiced_hz"],
            "all_90s": all_stats["f0_voiced_hz"],
            "units": "Hz; only voiced frames; mixed speakers (靳梦佳 / 李艺彤 / 现场其他人 / 可能背景音)",
            "warning": "F0 是逐帧周期候选；不等于说话人音高基线；在笑声、重叠语音、气声、音乐处可能缺失或出错；未做 jitter/shimmer、情绪或性别判断。",
        },
        "spectral_stats": {
            "core": {"spectral_centroid_hz_speech": ws["core"]["spectral_centroid_hz_speech"], "spectral_flatness_speech": ws["core"]["spectral_flatness_speech"], "zcr_speech": ws["core"]["zcr_speech"]},
            "contrast": {"spectral_centroid_hz_speech": ws["contrast"]["spectral_centroid_hz_speech"], "spectral_flatness_speech": ws["contrast"]["spectral_flatness_speech"], "zcr_speech": ws["contrast"]["zcr_speech"]},
            "all_90s": {"spectral_centroid_hz_speech": all_stats["spectral_centroid_hz_speech"], "spectral_flatness_speech": all_stats["spectral_flatness_speech"], "zcr_speech": all_stats["zcr_speech"]},
            "note": "只汇总 speech=true 帧；逐帧全量值见 audio_features.csv（静音帧的谱值受底噪/音乐支配，不应解读）。",
        },
        "vad_by_window": {
            "core": ws["core"]["vad"], "contrast": ws["contrast"]["vad"], "all_90s": all_stats["vad"],
            "note": "控制窗的噪声底较高（约 -39 dBFS → 阈值约 -29 dBFS），VAD 只说明“有较高能量活动”，无法把笑声/人声/音效分开。",
        },
        "activity_stats": {name: {**ws[name]["speech_activity_stats"], "pause_duration_stats": ws[name]["pause_duration_stats"]} for name, _, _ in windows},
        "laughter_test": laughter_exploration(blocks, windows),
        "dialogue_alignment_file": "output/V5/20261217_0450_li_core/dialogue_alignment.json",
        "prior_human_evidence": {
            "speech_windows": "前轮听校：D1 34.27–36.90；D2 40.6–41.77；D3 41.77–42.83；D4 45.5–47.9；D5 47.97–49.3；D6 49.5–50.9；D7 51.0–52.0（configs/v5/analysis.json，approximate）。",
            "control": "前轮记录：78.53 / 78.93 / 80.40（Li90 复核说明）与 78.0–78.4 附近“沉默”喊话、随后她俯身笑；喊话者未确认。",
            "sources": [SRC["li_story"], SRC["ask"], SRC["li90"], SRC["liask_json"], SRC["kh_cut"], SRC["li90_md"], SRC["config"]],
        },
        "limitations": [
            "没有 ASR、声纹或说话人分离。speech_segments 是“语音/活动候选段”：背景音乐、现场笑声、后期音效、呼吸都可能被标为活动；pause_segments 是能量上的非活动段，不等于句法/对话停顿。",
            "词级时点、说话人归属、逐字内容都不能由本模块确认；语音事件与台词/字幕的对应表见 dialogue_alignment.json，全部标 approximate。",
            "控制窗 78–81 s 是高能量笑声/人声/音乐/音效混合，且 78.00–78.27 属于切到李艺彤之前的过渡画面；VAD 的“活动”不能区分声源，“安静”也不能读作现场冷场或她的情绪回落。",
            "F0：仅在 VAD 活动且 YIN CMNDF<0.12 + NCCF≥0.60、70<f0<400 Hz 时输出；语音辅音/气声、笑、多人重叠、音乐处常为空白；可能存在倍频/半频误差；400 Hz 边界峰被丢弃。统计混合不同说话人，不能当作李艺彤个人声学基线。",
            "34–52 s 含多个说话人且部分镜头未测李艺彤脸（1028–1107 为 -1）；本模块只按 shot 切点拆分音频活动，不判断“这句话是谁说的”。",
            "节目剪辑/后期：切点会改变画面与声音的现场对应（36.93 切回时问句继续；43.87/45.50 近景与全景交替；47.97、78.27 切镜）；后期音效/配乐会抬高能量、盖住气声，停顿长度不能还原现场真实时长。",
            "音频 89.985 s，比 90.000 s 的 2700 帧短 718 样本（约 15 ms）：仅末帧 2699 末尾 718 样本补零，对 34–52、78–81 s 无影响。",
            "未自动输出笑声候选：包络 2.5–9 Hz 调制测试不足以区分笑声与正常音节/音乐/音效（结果见 laughter_test）；前轮人工记录的现场笑声只作语境提示，且不专属李艺彤。",
            "rms_norm 是相对显示量（除以 90 s 内最大帧 RMS），不是 LUFS/响度校准；rms_db 是 PCM16 满幅相对值，未经麦克风/节目混音校准。",
            "F0/能量/谱特征不能读心，不能判谎或推断关系；情绪观感必须结合话语内容、动作、镜头与语境人工判断。",
        ],
        "quick_facts": {},
    }

    # quick_facts：便于上游直接引用
    cs = ws["core"]
    ct = ws["contrast"]
    summary["quick_facts"] = {
        "core_speech_segments": len(cs["speech_segment_ids"]),
        "core_active_frames": cs["vad"]["active_frames"], "core_active_ratio": cs["vad"]["active_ratio"],
        "core_pause_count": len([p for p in pauses if p["window"] == "core"]),
        "core_complete_pauses": cs["pause_duration_stats"],
        "core_rms_db_median_all": cs["rms_db_all"]["median"], "core_rms_db_median_speech": cs["rms_db_speech"]["median"],
        "core_rms_db_range_speech": [cs["rms_db_speech"]["min"], cs["rms_db_speech"]["max"]],
        "core_f0_voiced_frames": cs["f0_voiced_hz"]["voiced_frames"], "core_f0_median_hz": cs["f0_voiced_hz"].get("median"),
        "core_f0_range_hz": [cs["f0_voiced_hz"].get("min"), cs["f0_voiced_hz"].get("max")],
        "contrast_speech_segments": len(ct["speech_segment_ids"]),
        "contrast_active_frames": ct["vad"]["active_frames"], "contrast_active_ratio": ct["vad"]["active_ratio"],
        "contrast_pause_count": len([p for p in pauses if p["window"] == "contrast"]),
        "contrast_rms_db_median_all": ct["rms_db_all"]["median"], "contrast_rms_db_median_speech": ct["rms_db_speech"]["median"],
        "contrast_f0_voiced_frames": ct["f0_voiced_hz"]["voiced_frames"], "contrast_f0_median_hz": ct["f0_voiced_hz"].get("median"),
        "cut_frames_core": [c for c in cuts if core_lo < c < core_hi],
        "cut_frames_contrast": [c for c in cuts if ctrl_lo < c < ctrl_hi],
        "f0_voiced_total": int(voiced.sum()),
        "speech_frames_total": int(speech.sum()),
    }

    # 校验关键不变量
    assert len(segs) > 0 and len(pauses) > 0
    for p in pauses:
        assert not any(p["start_frame"] < c < p["end_frame"] for c in cuts)
        assert p["window"] in ("core", "contrast")
    for p in pauses:
        if p["window"] == "core":
            assert core_lo <= p["start_frame"] < p["end_frame"] <= core_hi
        else:
            assert ctrl_lo <= p["start_frame"] < p["end_frame"] <= ctrl_hi
    # 段/停顿不重叠覆盖窗口
    covered = np.zeros(N_FRAMES, dtype=int)
    for s in segs:
        covered[s["start_frame"]:s["end_frame"]] += 1
    for p in pauses:
        covered[p["start_frame"]:p["end_frame"]] += 1
    for sg in short_gaps:
        covered[sg["start_frame"]:sg["end_frame"]] += 1
    for name, lo, hi in windows:
        assert np.all(covered[lo:hi] == 1), f"{name}: segment/pause coverage mismatch"
    assert np.array_equal(voiced & ~speech, np.zeros(N_FRAMES, dtype=bool))

    # ---- 写 JSON ----
    summary_path = OUT_DIR / "audio_summary.json"
    dialogue_path = OUT_DIR / "dialogue_alignment.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    dialogue_path.write_text(json.dumps(dialogue, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # ---- 打印关键统计 ----
    def rng(st, k="median"):
        return "n/a" if not st else f"{st.get(k)}"

    print("\n== KEY STATS ==")
    print(f"core  34–52 s: active {int(speech[core_lo:core_hi].sum())}/{core_hi-core_lo} frames ({speech[core_lo:core_hi].mean()*100:.1f}%), speech segments {len(cs['speech_segment_ids'])}, pauses {len([p for p in pauses if p['window']=='core'])}")
    print(f"  complete speech-bounded pauses: n={cs['pause_duration_stats'].get('n')}, total {cs['pause_duration_stats'].get('total_s')} s, median {cs['pause_duration_stats'].get('median_s')} s, range {cs['pause_duration_stats'].get('min_s')}–{cs['pause_duration_stats'].get('max_s')} s")
    print(f"  RMS dBFS all: median {cs['rms_db_all']['median']}, range {cs['rms_db_all']['min']}..{cs['rms_db_all']['max']}; speech: median {cs['rms_db_speech']['median']}, range {cs['rms_db_speech']['min']}..{cs['rms_db_speech']['max']}")
    print(f"  F0 voiced {cs['f0_voiced_hz']['voiced_frames']}/{cs['f0_voiced_hz']['speech_frames']} speech frames ({cs['f0_voiced_hz']['voiced_share_of_speech']*100:.1f}%), median {cs['f0_voiced_hz'].get('median')} Hz, range {cs['f0_voiced_hz'].get('min')}..{cs['f0_voiced_hz'].get('max')} Hz")
    print(f"contrast 78–81 s: active {int(speech[ctrl_lo:ctrl_hi].sum())}/{ctrl_hi-ctrl_lo} frames ({speech[ctrl_lo:ctrl_hi].mean()*100:.1f}%), segments {len(ct['speech_segment_ids'])}, pauses {len([p for p in pauses if p['window']=='contrast'])}")
    print(f"  RMS dBFS all: median {ct['rms_db_all']['median']}, range {ct['rms_db_all']['min']}..{ct['rms_db_all']['max']}")
    print(f"  F0 voiced {ct['f0_voiced_hz']['voiced_frames']}/{ct['f0_voiced_hz']['speech_frames']} speech frames, median {ct['f0_voiced_hz'].get('median')} Hz, range {ct['f0_voiced_hz'].get('min')}..{ct['f0_voiced_hz'].get('max')} Hz")
    print(f"F0 all 90 s: voiced {int(voiced.sum())}/{int(speech.sum())} speech frames ({voiced.sum()/max(speech.sum(),1)*100:.1f}%); median {all_stats['f0_voiced_hz'].get('median')} Hz, range {all_stats['f0_voiced_hz'].get('min')}..{all_stats['f0_voiced_hz'].get('max')} Hz")
    print("\ncore speech segments:")
    for s in segs:
        if s["window"] == "core":
            print(f"  {s['id']} {s['start']:7.3f}–{s['end']:7.3f} ({s['frames']:2d}f, {s['duration_s']:.3f}s) shot {s['shots']} mean {s['mean_rms_db']} dBFS voiced {s['voiced_frames']}")
    print("core pauses (all, incl. edge/cut-bounded):")
    for p in pauses:
        if p["window"] == "core":
            print(f"  {p['id']} {p['start']:7.3f}–{p['end']:7.3f} ({p['frames']:2d}f, {p['duration_s']:.3f}s) {p['role']} edges {p['start_edge']}→{p['end_edge']} counted={p['count_in_pause_duration_stats']}")
    print("contrast speech segments:")
    for s in segs:
        if s["window"] == "contrast":
            print(f"  {s['id']} {s['start']:7.3f}–{s['end']:7.3f} ({s['frames']:2d}f, {s['duration_s']:.3f}s) shot {s['shots']}")
    print("contrast pauses:", [(p["id"], p["start"], p["end"], p["duration_s"]) for p in pauses if p["window"] == "contrast"])
    print("short gaps:", [(g["start_frame"], g["end_frame"], g["frames"]) for g in short_gaps])
    print(f"\nwrote {feat_path.relative_to(ROOT)}")
    print(f"wrote {summary_path.relative_to(ROOT)}")
    print(f"wrote {dialogue_path.relative_to(ROOT)}")
    print("laughter_test reliable:", summary["laughter_test"]["reliable"], "; candidates:", summary["laughter_test"]["candidates_emitted"])


if __name__ == "__main__":
    main()
