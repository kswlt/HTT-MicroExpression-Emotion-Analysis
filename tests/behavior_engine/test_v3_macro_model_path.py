from pathlib import Path

import pytest

from behavior_engine.v3.macro import resolve_model_path


def test_macro_model_path_resolves_relative_to_repository_root(tmp_path, monkeypatch):
    model = tmp_path / "weights.onnx"
    model.write_bytes(b"local checkpoint")
    import behavior_engine.v3.macro as macro_module
    monkeypatch.setattr(macro_module, "ROOT", tmp_path)

    assert resolve_model_path("weights.onnx") == model


def test_macro_model_path_requires_existing_local_checkpoint(tmp_path, monkeypatch):
    import behavior_engine.v3.macro as macro_module
    monkeypatch.setattr(macro_module, "ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="HSEmotion ONNX model not found"):
        resolve_model_path("missing.onnx")
    with pytest.raises(ValueError, match="pass --macro-model"):
        resolve_model_path(None)


def test_ort_provider_auto_prefers_cuda_and_keeps_cpu_fallback():
    from behavior_engine.stage1.macro.hsemotion_b2 import select_ort_providers
    assert select_ort_providers("auto", ["CPUExecutionProvider", "CUDAExecutionProvider"]) == [
        "CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_ort_providers("auto", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_ort_provider_cuda_request_fails_clearly_when_unavailable():
    from behavior_engine.stage1.macro.hsemotion_b2 import select_ort_providers
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider is unavailable"):
        select_ort_providers("cuda", ["CPUExecutionProvider"])


def test_ort_provider_cpu_mode_never_selects_cuda():
    from behavior_engine.stage1.macro.hsemotion_b2 import select_ort_providers
    assert select_ort_providers("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CPUExecutionProvider"]
