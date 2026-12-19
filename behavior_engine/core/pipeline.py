"""Minimal pipeline context, stage interface and resumable runner."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .cache_manager import CacheManager, compute_fingerprint
from .config import config_sha256
from .logging import StageLogger
from .schemas.common import DataVersion


@dataclass
class PipelineContext:
    video_id: str
    source_path: str
    output_dir: Path
    config: dict[str, Any]
    cache: CacheManager
    data_version: DataVersion
    logger: StageLogger
    metadata: dict[str, Any] = field(default_factory=dict)


class PipelineStage:
    name: str = "base_stage"

    def fingerprint(self, ctx: PipelineContext) -> str:
        inputs = [ctx.source_path] if Path(ctx.source_path).is_file() else []
        return compute_fingerprint(inputs, {"config_sha256": config_sha256(ctx.config),
                                            "stage": self.name})

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        raise NotImplementedError


def run_stage(stage: PipelineStage, ctx: PipelineContext,
              work: Callable[[PipelineContext], dict[str, Any]]) -> dict[str, Any]:
    """Run with cache hit, manifest lifecycle and error isolation."""
    fp = stage.fingerprint(ctx)
    if ctx.cache.is_fresh(stage.name, fp):
        ctx.logger.info("stage cache hit", stage=stage.name, fingerprint=fp)
        m = ctx.cache.load_manifest(stage.name)
        return {"cached": True, "outputs": m.outputs if m else {}, "manifest": m.to_dict() if m else None}
    manifest = ctx.cache.begin(stage.name, ctx.data_version.pipeline_version, fp,
                               ctx.data_version, {"source_path": ctx.source_path})
    try:
        outputs = work(ctx) or {}
        ctx.cache.complete(manifest, outputs)
        ctx.logger.info("stage completed", stage=stage.name, fingerprint=fp)
        return {"cached": False, "outputs": outputs, "manifest": manifest.to_dict()}
    except Exception as exc:
        ctx.cache.fail(manifest, type(exc).__name__, str(exc))
        ctx.logger.error("stage failed", stage=stage.name, error=str(exc), error_type=type(exc).__name__)
        raise
