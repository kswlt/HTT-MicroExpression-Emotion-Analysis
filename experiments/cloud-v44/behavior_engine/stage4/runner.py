"""Stage4 V2 runner: timeline JSON, observations/assessments/rejected, Markdown/HTML reports."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..core.cache_manager import CacheManager, compute_fingerprint
from ..core.config import config_sha256, load_config
from ..core.io import read_json
from ..core.logging import StageLogger
from ..core.schemas import DataVersion
from .reports import build_html_report, build_markdown_report
from .timeline import build_timeline_artifacts


def run_stage4(video_or_name: str | Path, cfg: dict[str, Any] | None = None, *,
               output_root: str | Path = "outputs", config_path: str | Path | None = None,
               force: bool = False) -> dict[str, Any]:
    cfg = cfg or load_config(config_path)
    p = Path(video_or_name)
    video_name = p.stem if p.is_file() else p.name
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    stage_name = "stage4"
    cache = CacheManager(v2_root, cache_enabled=bool(cfg.get("pipeline", {}).get("cache", True)),
                         resume=bool(cfg.get("pipeline", {}).get("resume", True)))
    s4 = cache.stage_dir(stage_name)
    logs_dir = v2_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = StageLogger(logs_dir / "stage4.log.jsonl", stage=stage_name, run_id="2.0")
    s1, s2, s3 = v2_root / "stage1", v2_root / "stage2", v2_root / "stage3"
    for sub in (s1, s2, s3):
        if not sub.is_dir():
            raise FileNotFoundError(f"required stage dir missing: {sub}")
    inputs = [s2 / "event_clusters.jsonl", s3 / "reasoner_outputs.jsonl", s3 / "assessments.jsonl"]
    fp = compute_fingerprint([x for x in inputs if x.is_file()],
                             {"config_sha256": config_sha256(cfg), "stage": stage_name, "version": "2.0"})
    if not force and cache.is_fresh(stage_name, fp):
        m = cache.load_manifest(stage_name)
        logger.info("stage4 cache hit", fingerprint=fp)
        return {"cached": True, "stage_dir": str(s4), "outputs": m.outputs if m else {},
                "manifest": m.to_dict() if m else None}
    manifest1 = read_json(s1 / "manifest.json") if (s1 / "manifest.json").is_file() else {}
    data_version = DataVersion(source_sha256=manifest1.get("data_version", {}).get("source_sha256"),
                               config_sha256=config_sha256(cfg), metadata={"video_name": video_name})
    manifest = cache.begin(stage_name, "2.0", fp, data_version, {"inputs": [str(x) for x in inputs]})
    logger.info("stage4 start", fingerprint=fp)
    t0 = time.time()
    try:
        timeline = build_timeline_artifacts(v2_root, cfg)
        report_cfg = cfg.get("report", {})
        outputs: dict[str, Any] = {
            "timeline": "stage4/timeline.json",
            "observations": "stage4/observations.json",
            "assessments": "stage4/assessments.json",
            "rejected_events": "stage4/rejected_events.json",
            "manifest": "stage4/manifest.json",
        }
        if report_cfg.get("markdown", True):
            md = build_markdown_report(timeline, s4 / "report.md")
            outputs["report_md"] = "stage4/" + md.name
        if report_cfg.get("html", True):
            hp = build_html_report(timeline, s4 / "report.html")
            outputs["report_html"] = "stage4/" + hp.name
        manifest.metadata.update({
            "clusters": len(timeline.get("event_clusters", [])),
            "atomic_events": len(timeline.get("atomic_events", [])),
            "observations": len(timeline.get("observations", [])),
            "assessments": len(timeline.get("assessments", [])),
            "rejected_events": len(timeline.get("rejected_events", [])),
            "html_features": ["video_seek", "multi_person_lanes", "curves", "audio_curves",
                              "pose_overlay", "transcript_sync", "event_details", "review_compare",
                              "manual_annotation_local_storage_export"],
            "elapsed_sec": round(time.time() - t0, 3),
        })
        cache.complete(manifest, outputs)
        logger.info("stage4 completed", elapsed=round(time.time() - t0, 3))
        return {"cached": False, "stage_dir": str(s4), "outputs": outputs,
                "manifest": manifest.to_dict()}
    except Exception as exc:
        cache.fail(manifest, type(exc).__name__, str(exc))
        logger.error("stage4 failed", error=str(exc), error_type=type(exc).__name__)
        raise
