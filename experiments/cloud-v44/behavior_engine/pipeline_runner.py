"""Full V2 pipeline orchestration with per-stage manifests, cache and error isolation."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .core.config import config_sha256, ensure_cloud_disabled, load_config
from .core.logging import StageLogger
from .core.model_manager import ModelManager


def run_pipeline(video_path: str | Path, cfg: dict[str, Any] | None = None, *,
                 output_root: str | Path = "outputs", config_path: str | Path | None = None,
                 stages: list[int] | None = None, force: bool = False,
                 manual_shots: str | Path | None = None) -> dict[str, Any]:
    cfg = cfg or load_config(config_path)
    ensure_cloud_disabled(cfg)
    src = Path(video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(str(video_path))
    video_name = src.stem
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    logs = v2_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    logger = StageLogger(logs / "pipeline.log.jsonl", stage="pipeline", run_id="2.0")
    stages = stages or [1, 2, 3, 4]
    mgr = ModelManager(cfg)
    results: dict[str, Any] = {"video": str(src), "video_name": video_name, "v2_root": str(v2_root),
                               "config_sha256": config_sha256(cfg), "stages": {},
                               "cloud_api_used": False}
    t0 = time.time()
    logger.info("pipeline start", video=str(src), stages=stages)
    try:
        if 1 in stages:
            from .stage1.runner import run_stage1
            results["stages"]["stage1"] = run_stage1(
                src, cfg, output_root=output_root, force=force, manual_shots=manual_shots)
        if 2 in stages:
            from .stage2.runner import run_stage2
            results["stages"]["stage2"] = run_stage2(
                video_name, cfg, output_root=output_root, force=force)
        if 3 in stages:
            from .stage3.runner import run_stage3
            results["stages"]["stage3"] = run_stage3(
                video_name, cfg, output_root=output_root, force=force)
        if 4 in stages:
            from .stage4.runner import run_stage4
            results["stages"]["stage4"] = run_stage4(
                video_name, cfg, output_root=output_root, force=force)
        results["ok"] = True
    except Exception as exc:
        results["ok"] = False
        results["error"] = f"{type(exc).__name__}: {exc}"
        logger.error("pipeline failed", error=results["error"])
    finally:
        results["elapsed_sec"] = round(time.time() - t0, 3)
        results["model_manager"] = mgr.audit_summary()
        mgr.unload_all()
        (v2_root / "model_manager_audit.json").parent.mkdir(parents=True, exist_ok=True)
        mgr.write_audit(v2_root / "model_manager_audit.json")
        logger.info("pipeline end", ok=results.get("ok"), elapsed=results["elapsed_sec"])
        if (v2_root / "stage4" / "timeline.json").is_file():
            results["timeline"] = str(v2_root / "stage4" / "timeline.json")
            results["report_md"] = str(v2_root / "stage4" / "report.md")
            results["report_html"] = str(v2_root / "stage4" / "report.html")
    return results
