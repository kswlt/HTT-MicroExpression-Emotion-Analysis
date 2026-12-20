import hashlib
import json
from types import SimpleNamespace

import pytest

from behavior_engine.v4 import au, audio, cli


def test_au_cuda_unavailable_never_falls_back():
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert au._check_au_device("cpu", torch) is None
    with pytest.raises(RuntimeError, match="no CPU fallback"):
        au._check_au_device("cuda", torch)
    with pytest.raises(ValueError, match="must be cpu or cuda"):
        au._check_au_device("auto", torch)


def test_asr_strict_modes_and_unavailable_cuda():
    assert audio.asr_mode("cpu") == "int8"
    assert audio.asr_mode("cuda") == "int8_float16"
    for device, other in [("cpu","int8_float16"),("cuda","int8")]:
        with pytest.raises(ValueError, match="no fallback"):
            audio.asr_mode(device, other)

    def no_compute_type_call(*args):
        raise AssertionError("must not query a missing CUDA device")

    ct = SimpleNamespace(get_cuda_device_count=lambda:0,
                         get_supported_compute_types=no_compute_type_call)
    with pytest.raises(RuntimeError, match="no CUDA device"):
        audio._check_asr_backend("cuda", "int8_float16", ct)
    ct.get_cuda_device_count = lambda: 1
    ct.get_supported_compute_types = lambda device: {"int8"} if device == "cpu" else {"float16"}
    assert audio._check_asr_backend("cpu", "int8", ct) is None
    with pytest.raises(RuntimeError, match="no alternative"):
        audio._check_asr_backend("cuda", "int8_float16", ct)


def test_observation_cli_forwards_devices_without_changing_au_scope(tmp_path, monkeypatch):
    video, features, dest = [tmp_path / name for name in ("video.mp4","features.jsonl","out")]
    video.write_bytes(b"source")
    features.write_text("")
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    features.with_name("manifest.json").write_text(json.dumps({"data_version":{"source_sha256":digest}}))
    captured = {}

    def audio_probe(*args, **kwargs):
        captured["audio"] = kwargs
        return [], [], {"asr_device": "cuda"}

    def au_probe(*args, **kwargs):
        captured["au"] = kwargs
        return [], {"device": "cuda"}

    monkeypatch.setattr(audio, "analyze_audio", audio_probe)
    monkeypatch.setattr(au, "predict", au_probe)
    monkeypatch.setattr(cli, "build_review", lambda *args, **kwargs: {})
    ret = cli.main([str(features),str(dest),"--video",str(video),
                    "--whisper-dir","weights","--asr-device","cuda","--asr-compute-type","int8_float16",
                    "--libreface-arch","arch.py","--libreface-weights","weights.pt",
                    "--au-device","cuda","--au-audit","--au-stride","1","--au-window","4","6"])
    assert ret == 0
    assert captured["audio"]["device"] == "cuda"
    assert captured["audio"]["compute_type"] == "int8_float16"
    assert captured["au"]["device"] == "cuda"
    assert captured["au"]["stride"] == 1
    assert captured["au"]["pts_windows"] == [[4.0,6.0]]
    manifest=json.loads((dest/"manifest.json").read_text())
    assert manifest["face_au"]["source_sha256"] == digest
    assert manifest["face_au"]["output_sha256"] == hashlib.sha256(b"").hexdigest()


def test_standalone_audio_uses_source_and_output_hashes(tmp_path, monkeypatch):
    video, out = tmp_path / "video.mp4", tmp_path / "out"
    video.write_bytes(b"archive")
    seen = {}

    def predict(v, source, **kwargs):
        seen.update(kwargs)
        return [{"start_sec":0.1,"end_sec":0.2,"scope":"global_audio"}], [], {"asr_device": "cuda"}

    monkeypatch.setattr(audio, "analyze_audio", predict)
    assert audio.main([str(video), str(out), "--whisper-dir","weights","--asr-device","cuda"]) == 0
    assert seen["compute_type"] == "int8_float16"
    manifest = json.loads((out/"manifest.json").read_text())
    assert manifest["source_sha256"] == hashlib.sha256(b"archive").hexdigest()
    speech = manifest["outputs"]["global_speech"]
    assert speech["sha256"] == hashlib.sha256((out/"global_speech.jsonl").read_bytes()).hexdigest()
    assert speech["rows"] == 1


def test_whisper_model_opens_requested_pair_locally(tmp_path, monkeypatch):
    import sys
    import numpy as np

    fields = {}
    def model_factory(path, **kwargs):
        fields.update(kwargs)
        segments = [SimpleNamespace(start=.1, end=.2, text="文本", avg_logprob=-.2, no_speech_prob=.01)]
        return SimpleNamespace(transcribe=lambda *args, **kwargs: (segments, SimpleNamespace(language="zh")))

    ct = SimpleNamespace(get_cuda_device_count=lambda: 1,
                         get_supported_compute_types=lambda device: {"int8_float16"})
    vad = SimpleNamespace(__file__=str(tmp_path/"vad.py"), VadOptions=lambda: None,
                          get_speech_timestamps=lambda *args: [{"start":0,"end":16000}])
    monkeypatch.setitem(sys.modules, "ctranslate2", ct)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(vad=vad, WhisperModel=model_factory))
    monkeypatch.setattr(audio, "version", lambda *args: "test")
    monkeypatch.setattr(audio.subprocess, "check_output", lambda cmd: b"1\n" if cmd[0]=="ffprobe" else np.zeros(16000,dtype="<f4").tobytes())
    (tmp_path/"model.bin").write_bytes(b"model")
    (tmp_path/"tokenizer.json").write_text("{}")
    _, turns, meta = audio.analyze_audio(tmp_path/"video.mp4", tmp_path, device="cuda")
    assert fields["device"] == "cuda"
    assert fields["compute_type"] == "int8_float16"
    assert fields["local_files_only"] is True
    assert meta["vad_device"] == "cpu"
    assert meta["asr_device"] == "cuda" and meta["asr_compute_type"] == "int8_float16"
    assert turns[0]["speaker_id"] == "unknown"
