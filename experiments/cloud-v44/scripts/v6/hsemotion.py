"""HSEmotion B2 local seven-class macro-expression inference.

The crop/preprocess/mirror-TTA/softmax logic is adapted from scripts/v5/hse54.py,
with configurable model path and no hard-coded edit timeline.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from scipy.special import softmax

from .config import model_path, sha256_file


def crop(im: np.ndarray, landmarks: np.ndarray, size: int = 260, scale: float = 1.08) -> np.ndarray:
    xy = np.asarray(landmarks)[:468, :2]
    a, b = xy.min(0), xy.max(0)
    center = (a + b) / 2.0
    side = max(float(b[0] - a[0]), float(b[1] - a[1])) * scale
    side = max(side, 2.0)
    m = np.column_stack((np.eye(2) * side / float(size), center - side / 2.0))
    return cv.warpAffine(im, m, (int(size), int(size)),
                         flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                         borderMode=cv.BORDER_REPLICATE)


def preprocess(tile: np.ndarray) -> np.ndarray:
    im = (tile[:, :, ::-1].astype("float32") / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(im.transpose(2, 0, 1)[None])


def infer(net: Any, tile: np.ndarray) -> np.ndarray:
    result = net.run(None, {net.get_inputs()[0].name: preprocess(tile)})[0].reshape(-1)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError(f"invalid HSEmotion output: shape={result.shape}")
    return softmax(result)


class HSEmotionB2:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        h = cfg.get("hsemotion", {})
        self.classes = list(h.get("classes") or ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"])
        if len(self.classes) != 7:
            raise ValueError("HSEmotion B2 config must define exactly 7 classes")
        self.size = int(h.get("input_size", 260))
        self.mirror_tta = bool(h.get("mirror_tta", True))
        self.path = model_path(cfg)
        self.sha256: str | None = None
        self.net: Any = None

    def load(self) -> "HSEmotionB2":
        if not self.path.is_file():
            raise FileNotFoundError(f"HSEmotion B2 model not found: {self.path}")
        content = self.path.read_bytes()
        self.sha256 = hashlib.sha256(content).hexdigest()
        expected = self.cfg.get("hsemotion", {}).get("expected_sha256")
        if expected and self.sha256 != expected:
            raise ValueError(f"HSEmotion model sha256 mismatch: {self.sha256} != {expected}")
        try:
            import onnxruntime as rt
        except ImportError:
            extra = self.cfg.get("hsemotion", {}).get("ort_extra_path")
            if extra:
                from .config import resolve_path
                p = resolve_path(extra)
                if p.exists():
                    sys.path.insert(0, str(p))
            import onnxruntime as rt
        opt = rt.SessionOptions()
        opt.intra_op_num_threads = int(self.cfg.get("hsemotion", {}).get("intra_op_threads", 4))
        opt.inter_op_num_threads = int(self.cfg.get("hsemotion", {}).get("inter_op_threads", 1))
        self.net = rt.InferenceSession(content, opt, providers=["CPUExecutionProvider"])
        return self

    def infer_frame(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        if self.net is None:
            self.load()
        tile = crop(frame, landmarks, self.size)
        probs = infer(self.net, tile)
        if self.mirror_tta:
            probs = (probs + infer(self.net, cv.flip(tile, 1))) / 2.0
        return probs

    def model_info(self) -> dict[str, Any]:
        return {"path": str(self.path), "sha256": self.sha256, "classes": self.classes,
                "mirror_tta": self.mirror_tta, "input_size": self.size}
