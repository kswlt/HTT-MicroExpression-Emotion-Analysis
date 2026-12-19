"""8GB-VRAM-aware ModelManager: serial GPU loading, unload, CPU fallback, peak memory audit."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

from .io import write_json


class ModelManager:
    def __init__(self, cfg: dict[str, Any]):
        m = cfg.get("model_manager", {})
        self.cfg = cfg
        self.device = m.get("device", "cuda")
        self.vram_budget_gb = float(m.get("vram_budget_gb", 8.0))
        self.serial_gpu = bool(m.get("serial_gpu", True))
        self.unload_after_stage = bool(m.get("unload_after_stage", True))
        self.allow_cpu_fallback = bool(m.get("allow_cpu_fallback", True))
        self.dtype_options = list(m.get("dtype_options", ["fp16", "int8", "int4"]))
        self.adaptive_batch_size = bool(m.get("adaptive_batch_size", True))
        self._lock = threading.RLock()
        self._loaded: dict[str, dict[str, Any]] = {}
        self.audit: list[dict[str, Any]] = []
        self.peak_vram_mb = self._read_peak_vram_mb()

    @staticmethod
    def _read_peak_vram_mb() -> float | None:
        try:
            import torch
            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        except Exception:
            pass
        return None

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        text = str(exc).lower()
        return ("out of memory" in text or "cuda oom" in text or
                type(exc).__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError"))

    def _unload(self, key: str) -> None:
        item = self._loaded.pop(key, None)
        if not item:
            return
        backend = item.get("backend")
        for meth in ("close", "release", "unload"):
            if hasattr(backend, meth):
                try:
                    getattr(backend, meth)()
                except Exception:
                    pass
                break
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload_all(self) -> None:
        with self._lock:
            for k in list(self._loaded):
                self._unload(k)

    def _instantiate(self, loader: Callable, device: str, dtype: str = "fp16") -> Any:
        try:
            return loader(device=device, dtype=dtype)
        except TypeError:
            try:
                return loader(device=device)
            except TypeError:
                return loader()

    def run(self, model_key: str, loader: Callable, fn: Callable[[Any], Any], *,
            requires_gpu: bool = True, dtype: str = "fp16") -> Any:
        """Load model serially, execute fn, unload; fall back to CPU on GPU OOM/unavailable."""
        with self._lock:
            device = self.device if requires_gpu else "cpu"
            if requires_gpu and self.serial_gpu:
                for other in list(self._loaded):
                    if self._loaded[other].get("device") != "cpu":
                        self._unload(other)
            if model_key not in self._loaded or self._loaded[model_key].get("device") != device:
                if model_key in self._loaded:
                    self._unload(model_key)
                t0 = time.time()
                try:
                    backend = self._instantiate(loader, device, dtype)
                except Exception as exc:
                    if device != "cpu" and (self.allow_cpu_fallback or self._is_oom(exc)):
                        self.audit.append({"model": model_key, "event": "gpu_load_failed_fallback_cpu",
                                           "error": type(exc).__name__ + ": " + str(exc)[:300],
                                           "load_sec": round(time.time() - t0, 3)})
                        device = "cpu"
                        backend = self._instantiate(loader, device, dtype)
                    else:
                        self.audit.append({"model": model_key, "event": "load_failed",
                                           "error": type(exc).__name__ + ": " + str(exc)[:300]})
                        raise
                self._loaded[model_key] = {"backend": backend, "device": device,
                                           "dtype": dtype if device != "cpu" else "cpu",
                                           "loaded_at": time.time()}
            item = self._loaded[model_key]
            t0 = time.time()
            try:
                result = fn(item["backend"])
                self.audit.append({"model": model_key, "event": "run_ok", "device": item["device"],
                                   "dtype": item["dtype"], "elapsed_sec": round(time.time() - t0, 4),
                                   "peak_vram_mb": self._read_peak_vram_mb()})
                return result
            except Exception as exc:
                if item["device"] != "cpu" and (self.allow_cpu_fallback or self._is_oom(exc)):
                    self.audit.append({"model": model_key, "event": "run_failed_fallback_cpu",
                                       "error": type(exc).__name__ + ": " + str(exc)[:300],
                                       "elapsed_sec": round(time.time() - t0, 4)})
                    self._unload(model_key)
                    backend = self._instantiate(loader, "cpu", "cpu")
                    self._loaded[model_key] = {"backend": backend, "device": "cpu", "dtype": "cpu",
                                               "loaded_at": time.time()}
                    result = fn(backend)
                    self.audit.append({"model": model_key, "event": "run_ok_cpu_fallback",
                                       "device": "cpu", "elapsed_sec": round(time.time() - t0, 4)})
                    if self.unload_after_stage:
                        self._unload(model_key)
                    return result
                self.audit.append({"model": model_key, "event": "run_failed",
                                   "error": type(exc).__name__ + ": " + str(exc)[:300]})
                raise
            finally:
                if self.unload_after_stage:
                    self._unload(model_key)

    def audit_summary(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "vram_budget_gb": self.vram_budget_gb,
            "serial_gpu": self.serial_gpu,
            "unload_after_stage": self.unload_after_stage,
            "allow_cpu_fallback": self.allow_cpu_fallback,
            "dtype_options": self.dtype_options,
            "adaptive_batch_size": self.adaptive_batch_size,
            "peak_vram_mb": self.peak_vram_mb,
            "records": list(self.audit),
        }

    def write_audit(self, path: str | Path) -> Path:
        return write_json(path, self.audit_summary())
