"""Local audio measurements for the Huang Tingting source and dialogue alignment to the V3 film clock."""
import csv
import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from .config import ROOT, load_all

SR = 48000
FS = 1600  # 30 fps


def _extract():
    out = ROOT / "tmp" / "v5_huang" / "source_voice.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = ROOT / "output" / "20261216_094929_42985851554-1-192" / "source.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(out)], check=True)
    with wave.open(str(out), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768.0
    return x


def _f0(seg):
    """Autocorrelation pitch (70-400 Hz) with a simple voiced/confidence guard."""
    seg = seg - seg.mean()
    if np.sqrt(np.mean(seg ** 2)) < 0.003:
        return None, 0.0
    n = len(seg)
    ac = np.correlate(seg, seg, "full")[n - 1:]
    ac /= max(ac[0], 1e-12)
    lo, hi = SR // 400, SR // 70
    if hi >= n:
        hi = n - 2
    k = lo + int(np.argmax(ac[lo:hi]))
    conf = float(ac[k])
    if conf < 0.35:
        return None, round(conf, 3)
    return round(SR / k, 2), round(conf, 3)


def _parse_srt(path):
    txt = Path(path).read_text(encoding="utf-8-sig")
    out = []
    for block in re.split(r"\n\s*\n", txt.strip()):
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        if len(lines) < 3:
            continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", lines[1])
        if not m:
            continue
        g = list(map(int, m.groups()))
        a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        text = " ".join(lines[2:])
        speaker, _, words = text.partition("　")
        if not words:
            speaker, words = "", text
        out.append({"film_start_s": a, "film_end_s": b, "speaker": speaker.strip(), "text": words.strip()})
    return out


def main():
    cfg = load_all()
    out = ROOT / cfg["analysis"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    x = _extract()
    n = len(x) // FS
    rms = np.zeros(n)
    f0 = np.full(n, np.nan)
    conf = np.zeros(n)
    cent = np.zeros(n)
    flat = np.zeros(n)
    zcr = np.zeros(n)
    for i in range(n):
        seg = x[i * FS:(i + 1) * FS]
        if len(seg) < FS:
            break
        rms[i] = np.sqrt(np.mean(seg ** 2))
        zcr[i] = np.mean(np.abs(np.diff(np.signbit(seg).astype(int))))
        sp = np.abs(np.fft.rfft(seg * np.hanning(FS)))
        fr = np.fft.rfftfreq(FS, 1 / SR)
        cent[i] = float((sp * fr).sum() / max(sp.sum(), 1e-12))
        p = sp ** 2 + 1e-12
        flat[i] = float(np.exp(np.mean(np.log(p))) / np.mean(p))
    rms_db = 20 * np.log10(np.maximum(rms, 1e-9))
    # 3-frame median then a fixed conservative speech gate; the source is an edited programme with music,
    # so this is an activity gate, not a speaker or emotion classifier.
    sm = np.copy(rms_db)
    for i in range(2, n - 1):
        sm[i] = np.median(rms_db[i - 1:i + 2])
    gate = -42.0
    vad = (sm > gate).astype(int)
    # drop 1-2 frame blips; fill tiny 1-frame holes
    for i in range(1, n - 1):
        if vad[i] == 0 and vad[i - 1] == 1 and vad[i + 1] == 1:
            vad[i] = 1
    for i in range(1, n - 1):
        if vad[i] == 1 and sm[i] < gate - 3 and vad[i - 1] == 0 and vad[i + 1] == 0:
            vad[i] = 0
    # F0 only on voiced activity frames
    for i in range(n):
        if vad[i] and sm[i] > -38:
            f0[i], conf[i] = _f0(x[i * FS:(i + 1) * FS])
    with open(out / "audio_features.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "rms_db", "rms_norm", "vad_active", "rms_smooth_db", "spectral_centroid_hz", "spectral_flatness", "zcr", "f0_hz", "f0_confidence"])
        for i in range(n):
            w.writerow([i, round(i / 30, 4), round(float(rms_db[i]), 3), round(float(rms[i] / max(rms.max(), 1e-9)), 5), int(vad[i]),
                        round(float(sm[i]), 3), round(float(cent[i]), 1), round(float(flat[i]), 5), round(float(zcr[i]), 4),
                        "" if not np.isfinite(f0[i]) else round(float(f0[i]), 2), round(float(conf[i]), 3)])
    # pauses / speech activity segments, split at shot/cut boundaries (do not merge edits)
    shot = np.genfromtxt(ROOT / cfg["analysis"]["data_dir"] / "metrics.csv", names=True, delimiter=",")["shot"].astype(int)
    def runs(mask):
        idx = np.flatnonzero(mask)
        if not len(idx):
            return []
        return [list(map(int, r)) for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)]
    speech = runs(vad == 1)
    pauses = []
    for r in runs(vad == 0):
        if len(r) >= 4:
            pauses.append({"start_frame": r[0], "end_frame": r[-1], "start_s": round(r[0] / 30, 3), "end_s": round((r[-1] + 1) / 30, 3), "duration_s": round(len(r) / 30, 3), "shot": int(shot[r[0]])})
    active = int(vad.sum())
    summary = {
        "schema": "v5-huang-audio-1", "generated_by": "scripts/v5_huang/audio_analysis.py", "target": "黄婷婷",
        "source": {"video": "output/20261216_094929_42985851554-1-192/source.mp4", "duration_s": round(n / 30, 3), "frames": n, "sample_rate": SR, "channels": "mono (ffmpeg downmix)"},
        "film_audio": {"source": "publish/V3/黄婷婷_表情细读_V3.mp4", "note": "成片沿用 V3 已验收的原声+慢放器乐混音；未重新混音；本文件分析的是原片音轨，不是带器乐的成片音轨。"},
        "methods": {"frame_samples": FS, "rms": "20log10(RMS/1.0); PCM16 normalized", "vad": "3-frame median RMS > -42 dBFS; tiny blips removed; activity gate not speaker/emotion", "f0": "autocorrelation 70–400 Hz; only VAD+voiced frames; 70/400 boundaries may be missed; no jitter/shimmer", "spectral": "Hann-window FFT centroid/flatness, ZCR"},
        "quick_facts": {
            "active_frames": active, "total_frames": n, "active_ratio": round(active / n, 4),
            "speech_segments": len(speech), "pause_segments_ge_0.133s": len(pauses),
            "complete_pauses_inside_speech": [p for p in pauses if p["start_frame"] > 0 and p["end_frame"] < n - 1],
            "rms_db_all": {"median": round(float(np.median(rms_db)), 2), "p10": round(float(np.percentile(rms_db, 10)), 2), "p90": round(float(np.percentile(rms_db, 90)), 2), "min": round(float(rms_db.min()), 2), "max": round(float(rms_db.max()), 2)},
            "rms_db_vad": {"median": round(float(np.median(rms_db[vad == 1])), 2), "p10": round(float(np.percentile(rms_db[vad == 1], 10)), 2), "p90": round(float(np.percentile(rms_db[vad == 1], 90)), 2)},
            "f0_voiced_frames": int(np.isfinite(f0).sum()), "f0_median_hz": round(float(np.nanmedian(f0)), 2) if np.isfinite(f0).any() else None,
            "f0_p10_p90_hz": [round(float(np.nanpercentile(f0, 10)), 2), round(float(np.nanpercentile(f0, 90)), 2)] if np.isfinite(f0).any() else None,
        },
        "speech_segments": [{"start_frame": r[0], "end_frame": r[-1], "start_s": round(r[0] / 30, 3), "end_s": round((r[-1] + 1) / 30, 3), "shot": int(shot[r[0]])} for r in speech],
        "pauses": pauses,
        "window_checks": {},
        "limitations": [
            "无 ASR、无声纹/自动说话人分离；VAD 是能量活动门，会把人声、音乐、笑声、现场音效一起标为活动；不能按活动判定谁在说话或情绪。",
            "F0 为混合说话人（张泉灵/苏醒/黄婷婷/现场），不是黄婷婷个人音高基线；70–400Hz 外/弱音/气声可能缺失；未做 jitter/shimmer。",
            "原片 70.74s 与 V3 成片 95.57s 不同；成片含 5 段慢放器乐，不能把成片音轨当作原声停顿或说话人证据。",
            "台词语速、停顿与标点来自 V3 原字幕/前轮听校；词级边界为 approximate，未本轮逐词听审。",
        ],
    }
    windows = {"dui_yeshi": [888, 960], "long_close_bulianxi": [1180, 1230], "wobizhi": [960, 1056], "suanleba": [1440, 1550], "bieren": [1800, 1890], "disgust_1158": [1140, 1180], "disgust_1454": [1440, 1470]}
    for k, (a, b) in windows.items():
        v = vad[a:b]
        segs = runs(v == 1)
        ps = [p for p in pauses if a <= p["start_frame"] < b]
        summary["window_checks"][k] = {"source_frames": [a, b], "source_s": [round(a / 30, 2), round(b / 30, 2)], "active_frames": int(v.sum()), "active_ratio": round(float(v.mean()), 3), "pause_segments": ps, "rms_db_median": round(float(np.median(rms_db[a:b])), 2), "rms_db_active_median": round(float(np.median(rms_db[a:b][v == 1])), 2) if v.any() else None, "f0_voiced_frames": int(np.isfinite(f0[a:b]).sum())}
    (out / "audio_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    # Dialogue alignment: V3 SRT is on the film clock; map endpoints to source via the known 2867-frame cut.
    tl = json.loads((out / "timeline.json").read_text(encoding="utf-8"))
    frames = tl["frames"]
    srt = _parse_srt(ROOT / "publish" / "V3" / "原声字幕.srt")
    def to_source(t):
        n = int(round(t * 30))
        n = max(0, min(len(frames) - 1, n))
        return frames[n]["source"], n
    utt = []
    for k, u in enumerate(srt, 1):
        sf, fn0 = to_source(u["film_start_s"]); ef, fn1 = to_source(max(u["film_start_s"], u["film_end_s"] - 1 / 30))
        utt.append({"id": f"U{k:02d}", **u, "film_start_frame": fn0, "film_end_frame": fn1, "source_start_frame": sf, "source_end_frame": ef,
                    "source_start_s": round(sf / 30, 3), "source_end_s": round((ef + 1) / 30, 3), "approximate": True,
                    "note": "film times from V3 原声字幕.srt (成片时间线); source mapping uses the V3 cut; SRT is original-audio dialogue only; replays have no subtitles."})
    align = {"schema": "v5-huang-dialogue-1", "generated_by": "scripts/v5_huang/audio_analysis.py", "target": "黄婷婷",
             "time_bases": {"film": "V3 成片 2867 帧 / 95.5667 s", "source": "原片 2122 帧 / 70.7413 s"}, "utterances": utt,
             "speakers": "张泉灵/苏醒/黄婷婷 from V3 原字幕 labels; no diarisation; off-camera/overlap approximate",
             "key_film_windows": {"dui_yeshi_replay": [37.87, 42.87], "wobizhi_replay": [49.47, 54.27], "bulianxi_replay": [60.7, 64.03], "bieren_replay": [90.4, 92.9]},
             "limitations": ["无 ASR/声纹/自动说话人分离；文本、说话人标签来自 V3 原字幕/前轮听校；词级边界不是本轮逐词听审。", "V3 成片回放段无字幕（器乐）；live 段原声保留。", "成片 2867 帧与源 2122 帧非一一对应；source 映射取首个出现帧，慢放段只作近似。"]}
    (out / "dialogue_alignment.json").write_text(json.dumps(align, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["quick_facts"], ensure_ascii=False))
    print("utterances", len(utt), "features rows", n)


if __name__ == "__main__":
    main()

