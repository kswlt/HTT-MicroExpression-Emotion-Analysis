"""8GB-VRAM-aware ModelManager: serial GPU loading, unload, CPU fallback, adaptive batching, audit."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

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
        self.initial_batch_size = int(m.get("initial_batch_size", 8))
        self.min_batch_size = int(m.get("min_batch_size", 1))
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

    def _ensure_loaded(self, model_key: str, loader: Callable, requires_gpu: bool, dtype: str) -> dict[str, Any]:
        device = self.device if requires_gpu else "cpu"
        if requires_gpu and self.serial_gpu:
            for other in list(self._loaded):
                if self._loaded[other].get("device") != "cpu":
                    self._unload(other)
        if model_key not in self._loaded or self._loaded[model_key].get("device") != device:
            if model_key in self._loaded:
                self._unload(model_key)
            t0 = time.time()
            dtypes = [dtype] + [d for d in self.dtype_options if d != dtype]
            last_exc: Exception | None = None
            backend = None
            used_dtype = dtype if device != "cpu" else "cpu"
            if device != "cpu":
                # Try lower-precision dtypes on GPU OOM before falling back to CPU.
                for attempt in dtypes:
                    try:
                        backend = self._instantiate(loader, device, attempt)
                        used_dtype = attempt
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        if self._is_oom(exc):
                            self.audit.append({"model": model_key, "event": "gpu_load_dtype_failed",
                                               "dtype": attempt,
                                               "error": type(exc).__name__ + ": " + str(exc)[:250]})
                            continue
                        break
            else:
                try:
                    backend = self._instantiate(loader, device, "cpu")
                    used_dtype = "cpu"
                except Exception as exc:
                    last_exc = exc
            if backend is None and last_exc is not None:
                if device != "cpu" and (self.allow_cpu_fallback or self._is_oom(last_exc)):
                    self.audit.append({"model": model_key, "event": "gpu_load_failed_fallback_cpu",
                                       "error": type(last_exc).__name__ + ": " + str(last_exc)[:300],
                                       "load_sec": round(time.time() - t0, 3)})
                    device = "cpu"
                    used_dtype = "cpu"
                    backend = self._instantiate(loader, device, "cpu")
                else:
                    self.audit.append({"model": model_key, "event": "load_failed",
                                       "error": type(last_exc).__name__ + ": " + str(last_exc)[:300]})
                    raise last_exc
            self._loaded[model_key] = {"backend": backend, "device": device,
                                       "dtype": used_dtype, "loaded_at": time.time()}
            self.audit.append({"model": model_key, "event": "load_ok", "device": device,
                               "dtype": used_dtype,
                               "load_sec": round(time.time() - t0, 4)})
        return self._loaded[model_key]

    def run(self, model_key: str, loader: Callable, fn: Callable[[Any], Any], *,
            requires_gpu: bool = True, dtype: str = "fp16") -> Any:
        """Load model serially, execute fn, unload; fall back to CPU on GPU OOM/unavailable."""
        with self._lock:
            item = self._ensure_loaded(model_key, loader, requires_gpu, dtype)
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
                    return result
                self.audit.append({"model": model_key, "event": "run_failed",
                                   "error": type(exc).__name__ + ": " + str(exc)[:300]})
                raise
            finally:
                if self.unload_after_stage:
                    self._unload(model_key)

    def run_batched(self, model_key: str, loader: Callable,
                    fn: Callable[[Any, list[Any]], list[Any]], items: Iterable[Any], *,
                    batch_size: int | None = None, requires_gpu: bool = True,
                    dtype: str = "fp16") -> list[Any]:
        """Run batches with adaptive batch-size reduction and CPU fallback on OOM."""
        data = list(items)
        results: list[Any] = []
        if not data:
            return results
        with self._lock:
            item = self._ensure_loaded(model_key, loader, requires_gpu, dtype)
            size = max(1, int(batch_size or self.initial_batch_size))
            idx = 0
            try:
                while idx < len(data):
                    batch = data[idx:idx + size]
                    t0 = time.time()
                    try:
                        out = fn(item["backend"], batch)
                        results.extend(out)
                        self.audit.append({"model": model_key, "event": "batch_ok",
                                           "batch_size": len(batch), "device": item["device"],
                                           "elapsed_sec": round(time.time() - t0, 4),
                                           "peak_vram_mb": self._read_peak_vram_mb()})
                        idx += len(batch)
                    except Exception as exc:
                        if self.adaptive_batch_size and size > self.min_batch_size and (
                                self._is_oom(exc) or "batch" in str(exc).lower()):
                            new_size = max(self.min_batch_size, size // 2)
                            self.audit.append({"model": model_key, "event": "batch_reduced",
                                               "from": size, "to": new_size,
                                               "error": type(exc).__name__ + ": " + str(exc)[:200]})
                            size = new_size
                            continue
                        if item["device"] != "cpu" and (self.allow_cpu_fallback or self._is_oom(exc)):
                            self.audit.append({"model": model_key, "event": "batch_failed_fallback_cpu",
                                               "error": type(exc).__name__ + ": " + str(exc)[:200]})
                            self._unload(model_key)
                            backend = self._instantiate(loader, "cpu", "cpu")
                            item = {"backend": backend, "device": "cpu", "dtype": "cpu",
                                    "loaded_at": time.time()}
                            self._loaded[model_key] = item
                            size = max(self.min_batch_size, min(size, 2))
                            continue
                        self.audit.append({"model": model_key, "event": "batch_failed",
                                           "batch_size": len(batch),
                                           "error": type(exc).__name__ + ": " + str(exc)[:300]})
                        raise
            finally:
                if self.unload_after_stage:
                    self._unload(model_key)
            return results

    def audit_summary(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "vram_budget_gb": self.vram_budget_gb,
            "serial_gpu": self.serial_gpu,
            "unload_after_stage": self.unload_after_stage,
            "allow_cpu_fallback": self.allow_cpu_fallback,
            "dtype_options": self.dtype_options,
            "adaptive_batch_size": self.adaptive_batch_size,
            "initial_batch_size": self.initial_batch_size,
            "peak_vram_mb": self.peak_vram_mb,
            "records": list(self.audit),
        }

    def write_audit(self, path: str | Path) -> Path:
        return write_json(path, self.audit_summary())
