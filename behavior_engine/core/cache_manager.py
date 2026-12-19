"""Stage cache, resume manifests and data-version-aware invalidation."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .io import read_json, write_json
from .schemas.common import DataVersion
from .schemas.manifest import StageManifest


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_fingerprint(inputs: list[str | Path], config: dict[str, Any] | None = None,
                        extra: dict[str, Any] | None = None) -> str:
    h = hashlib.sha256()
    for p in inputs:
        path = Path(p)
        h.update(str(path.name).encode("utf-8"))
        h.update(file_sha256(path).encode("ascii") if path.is_file() else b"<missing>")
    cfg_raw = json.dumps(config or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h.update(cfg_raw)
    if extra:
        h.update(json.dumps(extra, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


class CacheManager:
    def __init__(self, output_root: str | Path, *, cache_enabled: bool = True, resume: bool = True):
        self.output_root = Path(output_root)
        self.cache_enabled = bool(cache_enabled)
        self.resume = bool(resume)

    def stage_dir(self, stage: str) -> Path:
        p = self.output_root / stage
        p.mkdir(parents=True, exist_ok=True)
        return p

    def manifest_path(self, stage: str) -> Path:
        return self.stage_dir(stage) / "manifest.json"

    def load_manifest(self, stage: str) -> StageManifest | None:
        p = self.manifest_path(stage)
        if not p.is_file():
            return None
        try:
            return StageManifest.from_dict(read_json(p))
        except Exception:
            return None

    def is_fresh(self, stage: str, fingerprint: str) -> bool:
        if not self.cache_enabled:
            return False
        m = self.load_manifest(stage)
        return bool(m and m.status == "completed" and m.fingerprint == fingerprint)

    def begin(self, stage: str, run_id: str, fingerprint: str,
              data_version: DataVersion | None = None,
              inputs: dict[str, Any] | None = None) -> StageManifest:
        m = StageManifest(stage=stage, run_id=run_id, fingerprint=fingerprint,
                          data_version=data_version or DataVersion(),
                          inputs=inputs or {})
        m.mark_running()
        write_json(self.manifest_path(stage), m.to_dict())
        return m

    def complete(self, manifest: StageManifest, outputs: dict[str, Any] | None = None) -> StageManifest:
        manifest.mark_completed(outputs)
        write_json(self.manifest_path(manifest.stage), manifest.to_dict())
        return manifest

    def fail(self, manifest: StageManifest, error_type: str, message: str,
             context: dict[str, Any] | None = None) -> StageManifest:
        manifest.mark_failed({"type": error_type, "message": message,
                              "context": context or {}, "at": time.time()})
        write_json(self.manifest_path(manifest.stage), manifest.to_dict())
        return manifest
