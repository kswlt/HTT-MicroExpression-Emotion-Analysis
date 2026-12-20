"""Offline Silero + optional local CTranslate2 Whisper; never guess a speaker."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import time
import subprocess

import numpy as np


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asr_mode(device, compute_type=None):
    """Resolve only exact device/type pairs; never ask CTranslate2 to auto-convert."""
    expected = {"cpu": "int8", "cuda": "int8_float16"}.get(device)
    if expected is None:
        raise ValueError("Whisper ASR device must be cpu or cuda")
    if compute_type is not None and compute_type != expected:
        raise ValueError(f"Whisper ASR on {device} requires compute_type={expected}; no fallback")
    return expected


def _check_asr_backend(device, compute_type, ctranslate2):
    """Fail before inference when the exact requested CTranslate2 mode cannot run."""
    message = (f"Whisper ASR requested {device}/{compute_type}, but CTranslate2 cannot use it; "
               "no alternative device or precision was selected.")
    try:
        if device == "cuda" and ctranslate2.get_cuda_device_count() < 1:
            raise RuntimeError("no CUDA device is visible to CTranslate2")
        supported = ctranslate2.get_supported_compute_types(device)
    except (RuntimeError, OSError, ValueError) as exc:
        raise RuntimeError(f"{message} {exc}") from exc
    if compute_type not in supported:
        raise RuntimeError(f"{message} Supported on this runtime: {', '.join(sorted(supported))}")


def analyze_audio(video, model_dir=None, *, language="zh", device="cpu", compute_type=None):
    asr_settings = {}
    if model_dir is not None:
        compute_type = asr_mode(device, compute_type)
        import ctranslate2
        _check_asr_backend(device, compute_type, ctranslate2)
        asr_settings = {"asr_device_requested": device, "asr_compute_type_requested": compute_type}
    elif device != "cpu" or compute_type is not None:
        raise ValueError("ASR device and compute type require a local Whisper model")
    from faster_whisper import vad
    st = time.monotonic()
    probe = subprocess.check_output(["ffprobe","-v","error","-select_streams","a:0",
                                     "-show_entries","stream=index","-of","csv=p=0",str(video)])
    if not probe.strip():
        return [], [], {"vad": "unavailable", "transcript_status": "no_audio_stream", "speaker_status": "unknown", **asr_settings}
    pcm = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(video),"-map","0:a:0",
                                   "-af","aresample=async=1:first_pts=0","-ac","1","-ar","16000",
                                   "-f","f32le","-"])
    audio = np.frombuffer(pcm,dtype="<f4").copy()
    if not audio.size:
        return [], [], {"vad": "unavailable", "transcript_status": "empty_audio", "speaker_status": "unknown", **asr_settings}
    speech = vad.get_speech_timestamps(audio, vad.VadOptions())
    windows = [{"start_sec": round(v["start"] / 16000, 6),
                "end_sec": round(v["end"] / 16000, 6), "scope": "global_audio"}
               for v in speech]
    turns = []
    meta = {"vad": "silero_vad_faster_whisper", "sample_rate": 16000,
            "faster_whisper_version": version("faster-whisper"), "speaker_status": "unknown",
            "transcript_status": "model_not_configured", "duration_s": len(audio)/16000,
            "vad_device": "cpu", **asr_settings}
    assets = Path(vad.__file__).resolve().parent / "assets"
    meta["vad_assets_sha256"] = {p.name: _sha(p) for p in sorted(assets.glob("*vad*.onnx"))}
    if windows and model_dir is not None:
        from faster_whisper import WhisperModel
        path = Path(model_dir).resolve()
        if not (path / "model.bin").is_file() or not (path / "tokenizer.json").is_file():
            raise FileNotFoundError("operator-supplied local Whisper model or tokenizer is missing")
        meta["asr_model_sha256"] = _sha(path / "model.bin")
        # local path and required tokenizer prevent an implicit model download.
        model = WhisperModel(str(path), device=device, compute_type=compute_type, cpu_threads=3,
                             local_files_only=True)
        segments, info = model.transcribe(audio, language=language, vad_filter=True,
                                          beam_size=3, condition_on_previous_text=False)
        for segment in segments:
            score = segment.avg_logprob
            text = segment.text.strip()
            if not text:
                continue
            a, b = max(0., segment.start), min(len(audio)/16000, segment.end)
            if b <= a:
                continue
            turns.append({"start_sec": a, "end_sec": b, "text": text, "speaker_id": "unknown",
                          "scope": "global_audio", "avg_logprob": score if math.isfinite(score) else None,
                          "quality": "uncertain" if score < -1 or segment.no_speech_prob >= .6 else "unverified"})
        meta["transcript_status"] = "unverified" if turns else "no_segments"
        meta["language"] = info.language
        meta["asr_device"] = device
        meta["asr_compute_type"] = compute_type
    elif model_dir is not None:
        meta["transcript_status"] = "no_speech_windows"
    meta["elapsed_s"] = round(time.monotonic()-st, 3)
    return windows, turns, meta


def contextualize(events, windows, turns):
    for e in events:
        a, b = e["start_s"], e["end_s"]
        e["global_speech_overlap"] = any(v["start_sec"] < b and v["end_sec"] > a for v in windows)
        e["nearby_transcript_ids"] = [i for i, v in enumerate(turns) if v["start_sec"] < b+10 and v["end_sec"] > a-10]
        # Raw global speech remains distinct from participant-specific speech fields.


def main(argv=None):
    """Run and persist only the local voice stage, independently of AU/rendering."""
    import argparse
    import json

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path, help="new output directory")
    p.add_argument("--whisper-dir", type=Path, help="local CTranslate2 model with its tokenizer")
    p.add_argument("--language", default="zh")
    p.add_argument("--asr-device", choices=("cpu", "cuda"))
    p.add_argument("--asr-compute-type", choices=("int8", "int8_float16"))
    args = p.parse_args(argv)
    if (args.asr_device or args.asr_compute_type) and not args.whisper_dir:
        p.error("--asr-device/--asr-compute-type require --whisper-dir")
    if args.whisper_dir:
        try:
            args.asr_compute_type = asr_mode(args.asr_device or "cpu", args.asr_compute_type)
        except ValueError as exc:
            p.error(str(exc))
    if args.out.exists():
        p.error("output directory already exists")
    source_sha256 = _sha(args.video)
    windows, turns, meta = analyze_audio(
        args.video, args.whisper_dir, language=args.language,
        device=args.asr_device or "cpu", compute_type=args.asr_compute_type,
    )
    if _sha(args.video) != source_sha256:
        raise RuntimeError("the source video changed during audio inference; no result saved")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "4.4-global-audio", "source_sha256": source_sha256,
                "audio": meta, "scope": "global_audio_not_speaker_bound", "outputs": {}}
    for name, records in (("global_speech", windows), ("audio_turns", turns)):
        path = args.out / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
        manifest["outputs"][name] = {"file": path.name, "sha256": _sha(path), "rows":len(records)}
    with (args.out / "manifest.json").open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, allow_nan=False, ensure_ascii=False)
        output.write("\n")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
