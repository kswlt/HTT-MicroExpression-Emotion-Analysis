"""HSEmotion B2 macro-expression inference (window context only, never micro labels)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ...core.schemas import MacroExpression
from ...core.config import REPO_ROOT

DEFAULT_CLASSES = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


def select_ort_providers(requested: str, available: list[str]) -> list[str]:
    if requested == "cpu":
        if "CPUExecutionProvider" not in available:
            raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")
        return ["CPUExecutionProvider"]
    if requested == "cuda" and "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDA requested but ONNX Runtime CUDAExecutionProvider is unavailable")
    ordered = ("CUDAExecutionProvider", "CPUExecutionProvider") if requested in ("auto", "cuda") else None
    if ordered is None:
        raise ValueError(f"unknown ONNX Runtime provider mode: {requested}")
    providers = [name for name in ordered if name in available]
    if not providers:
        raise RuntimeError("No supported ONNX Runtime execution provider is available")
    return providers


def _crop(im: np.ndarray, landmarks: np.ndarray, size: int = 260, scale: float = 1.08) -> np.ndarray:
    xy = np.asarray(landmarks)[:468, :2]
    a, b = xy.min(0), xy.max(0)
    center = (a + b) / 2.0
    side = max(float(b[0] - a[0]), float(b[1] - a[1])) * scale
    side = max(side, 2.0)
    m = np.column_stack((np.eye(2) * side / float(size), center - side / 2.0))
    return cv.warpAffine(im, m, (int(size), int(size)),
                         flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                         borderMode=cv.BORDER_REPLICATE)


class MacroExpressionPerceiver:
    def __init__(self, cfg: dict[str, Any]):
        m = cfg.get("macro_expression", {})
        self.cfg = cfg
        self.enabled = bool(m.get("enabled", True))
        self.classes = list(m.get("classes") or DEFAULT_CLASSES)
        self.size = int(m.get("input_size", 260))
        self.mirror_tta = bool(m.get("mirror_tta", True))
        raw_path = m.get("model_path")
        self.path = Path(raw_path) if raw_path else None
        if self.path is not None and not self.path.is_absolute():
            self.path = (REPO_ROOT / self.path).resolve()
        self.available = False
        self.reason = None
        self.net = None
        self.sha256 = None
        self.providers = []
        if not self.enabled:
            self.reason = "disabled"
            return
        if self.path is None or not self.path.is_file():
            self.reason = f"model_missing:{self.path}"
            return
        try:
            import sys
            try:
                import onnxruntime as rt
            except ImportError:
                extra = m.get("ort_extra_path")
                if extra:
                    p = Path(extra)
                    if not p.is_absolute():
                        p = (REPO_ROOT / p).resolve()
                    if p.exists():
                        sys.path.insert(0, str(p))
                import onnxruntime as rt
            opt = rt.SessionOptions()
            opt.intra_op_num_threads = int(m.get("intra_op_threads", 4))
            opt.inter_op_num_threads = int(m.get("inter_op_threads", 1))
            content = self.path.read_bytes()
            import hashlib
            self.sha256 = hashlib.sha256(content).hexdigest()
            expected = m.get("expected_sha256")
            if expected and self.sha256 != expected:
                self.reason = f"sha256_mismatch:{self.sha256}"
                return
            requested_provider = m.get("provider", "auto")
            self.providers = select_ort_providers(requested_provider, rt.get_available_providers())
            if "CUDAExecutionProvider" in self.providers and hasattr(rt, "preload_dlls"):
                rt.preload_dlls(directory="")
            try:
                self.net = rt.InferenceSession(content, opt, providers=self.providers)
            except Exception as cuda_error:
                if requested_provider != "auto" or "CUDAExecutionProvider" not in self.providers:
                    raise
                self.reason = f"cuda_unavailable_fallback:{type(cuda_error).__name__}:{cuda_error}"
                self.net = rt.InferenceSession(content, opt, providers=["CPUExecutionProvider"])
            self.providers = self.net.get_providers()
            self.available = True
        except Exception as exc:
            self.reason = f"unavailable:{type(exc).__name__}:{exc}"

    def _infer_tile(self, tile: np.ndarray) -> np.ndarray:
        from scipy.special import softmax
        im = (tile[:, :, ::-1].astype("float32") / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        inp = np.ascontiguousarray(im.transpose(2, 0, 1)[None])
        out = self.net.run(None, {self.net.get_inputs()[0].name: inp})[0].reshape(-1)
        if out.shape != (7,) or not np.isfinite(out).all():
            raise ValueError("invalid HSEmotion output")
        return softmax(out)

    def infer(self, frame: np.ndarray, face: Any, landmarks: np.ndarray | None) -> MacroExpression | None:
        if not self.available or self.net is None or landmarks is None or not face.valid:
            return None
        try:
            tile = _crop(frame, landmarks, self.size)
            probs = self._infer_tile(tile)
            if self.mirror_tta:
                probs = (probs + self._infer_tile(cv.flip(tile, 1))) / 2.0
            dist = {self.classes[i]: float(probs[i]) for i in range(len(self.classes))}
            top = max(dist, key=dist.get)
            return MacroExpression(
                pts_sec=face.pts_sec, person_id=face.person_id, probabilities=dist,
                top1=top, top1_prob=round(float(dist[top]), 5),
                model_id="hsemotion_b2", role="macro_context_only",
                window=None,
            ).validate()
        except Exception:
            return None

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "available": self.available,
                "providers": self.providers,
                "backend": "hsemotion_b2", "reason": self.reason,
                "model_path": str(self.path) if self.path else None,
                "sha256": self.sha256, "classes": self.classes,
                "role": "macro_context_only"}
