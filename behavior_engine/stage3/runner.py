"""Stage3 V2 runner: rule engine default + local adapters + router + Codex file bridge."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..core.cache_manager import CacheManager, compute_fingerprint
from ..core.config import config_sha256, load_config
from ..core.io import read_json, read_jsonl, write_json, write_jsonl
from ..core.logging import StageLogger
from ..core.schemas import (Assessment, AtomicEvent, ContextBundle, DataVersion, EventCluster, EventStatus,
                            EvidencePack, ReasonerInput, ReasonerOutput, ReviewStatus, TemporalEventGraph)
from .codex_bridge import CodexBridge
from .context import ContextRetriever
from .reasoners import LocalLLMReasoner, LocalVLMReasoner
from .router import ModelRouter
from .rule_engine import RuleEngineReasoner


def _available_modalities(manifest1: dict[str, Any]) -> list[str]:
    backend = (manifest1.get("metadata") or {}).get("backend") or {}
    avail = []
    face_b = (backend.get("face") or {}).get("backend")
    if face_b and face_b != "unavailable":
        avail.append("face_motion")
        if face_b == "mediapipe":
            avail.append("head_motion")
    if (backend.get("optical_flow") or {}).get("available"):
        avail.append("optical_flow")
    if (backend.get("pose") or {}).get("backend") not in (None, "unavailable"):
        avail.append("body_pose")
    if (backend.get("hands") or {}).get("backend") not in (None, "unavailable"):
        avail.append("gesture")
    audio_b = backend.get("audio") or {}
    if audio_b.get("available"):
        avail.extend(["audio", "speech"])
    if (audio_b.get("transcript") or {}).get("available"):
        avail.append("dialogue")
    return sorted(set(avail))


def run_stage3(video_or_name: str | Path, cfg: dict[str, Any] | None = None, *,
               output_root: str | Path = "outputs", config_path: str | Path | None = None,
               force: bool = False) -> dict[str, Any]:
    cfg = cfg or load_config(config_path)
    p = Path(video_or_name)
    video_name = p.stem if p.is_file() else p.name
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    stage_name = "stage3"
    cache = CacheManager(v2_root, cache_enabled=bool(cfg.get("pipeline", {}).get("cache", True)),
                         resume=bool(cfg.get("pipeline", {}).get("resume", True)))
    s2 = v2_root / "stage2"
    s1 = v2_root / "stage1"
    s3dir = cache.stage_dir(stage_name)
    logs_dir = v2_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = StageLogger(logs_dir / "stage3.log.jsonl", stage=stage_name, run_id="2.0")
    manifest2_path = s2 / "manifest.json"
    if not manifest2_path.is_file():
        raise FileNotFoundError(f"stage2 manifest missing: {manifest2_path}")
    manifest2 = read_json(manifest2_path)
    manifest1_path = s1 / "manifest.json"
    manifest1 = read_json(manifest1_path) if manifest1_path.is_file() else {}
    inputs = [manifest2_path, s2 / "atomic_events.jsonl", s2 / "event_clusters.jsonl",
              s2 / "evidence_packs.jsonl", s2 / "context_bundles.jsonl", s2 / "temporal_event_graph.json"]
    q_cfg = cfg.get("reasoning", {}).get("codex_bridge", {})
    queue_dir = Path(q_cfg.get("queue_dir", "review_queue"))
    if not queue_dir.is_absolute():
        queue_dir = v2_root / queue_dir
    completed_inputs = sorted((queue_dir / "completed").glob("*.json")) if (queue_dir / "completed").is_dir() else []
    inputs = inputs + completed_inputs
    fp = compute_fingerprint(inputs, {"config_sha256": config_sha256(cfg), "stage": stage_name, "version": "2.0"})
    if not force and cache.is_fresh(stage_name, fp):
        m = cache.load_manifest(stage_name)
        logger.info("stage3 cache hit", fingerprint=fp)
        return {"cached": True, "stage_dir": str(s3dir), "outputs": m.outputs if m else {},
                "manifest": m.to_dict() if m else None}
    data_version = DataVersion(source_sha256=manifest1.get("data_version", {}).get("source_sha256"),
                               config_sha256=config_sha256(cfg),
                               metadata={"video_name": video_name,
                                         "available_modalities": _available_modalities(manifest1)})
    manifest = cache.begin(stage_name, "2.0", fp, data_version, {"stage2_manifest": str(manifest2_path)})
    logger.info("stage3 start", fingerprint=fp)
    t0 = time.time()
    try:
        atomic_events = [AtomicEvent.from_dict(d) for d in read_jsonl(s2 / "atomic_events.jsonl")]
        ev_by_id = {e.event_id: e for e in atomic_events}
        clusters = [EventCluster.from_dict(d) for d in read_jsonl(s2 / "event_clusters.jsonl")]
        packs = {}
        for d in read_jsonl(s2 / "evidence_packs.jsonl"):
            pk = EvidencePack.from_dict(d)
            packs[pk.pack_id] = pk
        contexts = {}
        for d in read_jsonl(s2 / "context_bundles.jsonl"):
            cb = ContextBundle.from_dict(d)
            contexts[cb.bundle_id] = cb
        graph_path = s2 / "temporal_event_graph.json"
        graph = TemporalEventGraph.from_dict(read_json(graph_path)) if graph_path.is_file() else None
        transcript = read_jsonl(s1 / "transcript.jsonl") if (s1 / "transcript.jsonl").is_file() else []
        video_meta = read_json(s1 / "video_meta.json") if (s1 / "video_meta.json").is_file() else {}
        duration = video_meta.get("duration_sec")

        rules = RuleEngineReasoner(cfg)
        local_llm = LocalLLMReasoner(cfg)
        local_vlm = LocalVLMReasoner(cfg, v2_root=v2_root)
        router = ModelRouter(cfg, local_llm=local_llm, local_vlm=local_vlm)
        bridge = CodexBridge(queue_dir, v2_root, cfg) if cfg.get("reasoning", {}).get("codex_review_enabled", True) else None
        imported = {}
        if bridge is not None:
            for item in bridge.import_completed():
                imported[item["output"].cluster_id] = item["output"]

        retriever = ContextRetriever(cfg)
        outputs: list[ReasonerOutput] = []
        routing_rows = []
        all_obs = []
        all_assess = []
        rejected = []
        for cluster in clusters:
            evs = [ev_by_id[i] for i in cluster.atomic_event_ids if i in ev_by_id]
            pack = packs.get(cluster.evidence_pack_id)
            if pack is None:
                raise ValueError(f"evidence pack missing for cluster {cluster.cluster_id}")
            cb = contexts.get(pack.context_bundle_id or f"ctx_{cluster.cluster_id}")
            if cb is None:
                cb = retriever.retrieve(cluster.cluster_id, cluster.time_range.start_sec,
                                        cluster.time_range.end_sec, transcript,
                                        cluster.atomic_event_ids, duration=duration)
            payload = ReasonerInput(cluster=cluster, atomic_events=evs, evidence_pack=pack,
                                    context_bundle=cb, temporal_graph=graph,
                                    data_version=data_version.to_dict()).validate()
            rule_out = rules.reason(payload)
            decision = router.decide(payload, rule_out)
            chosen = rule_out
            route = decision["route"]
            error = None
            if route == "local_llm" and local_llm.available:
                try:
                    chosen = local_llm.reason(payload)
                except Exception as exc:
                    error = f"local_llm_failed:{type(exc).__name__}:{exc}"
                    chosen = rule_out
                    route = "rule_fallback"
            elif route == "local_vlm" and local_vlm.available:
                try:
                    chosen = local_vlm.reason(payload)
                except Exception as exc:
                    error = f"local_vlm_failed:{type(exc).__name__}:{exc}"
                    chosen = rule_out
                    route = "rule_fallback"
            elif route == "codex" and bridge is not None:
                bridge.export_task(cluster, evs, pack, cb, rule_out, data_version.to_dict(), decision["reasons"])
                chosen = ReasonerOutput.from_dict(rule_out.to_dict())
                chosen.review_status = ReviewStatus.CODEX_PENDING.value
            if cluster.cluster_id in imported:
                chosen = imported[cluster.cluster_id]
                route = "codex_imported"
            chosen.metadata = {**(chosen.metadata or {}), "route": route,
                               "route_reasons": decision["reasons"],
                               "route_error": error,
                               "codex_pending": route == "codex",
                               "no_cloud_api_used": True}
            chosen.validate()
            outputs.append(chosen)
            routing_rows.append({"cluster_id": cluster.cluster_id, "rule_status": rule_out.assessments[0].status if rule_out.assessments else None,
                                 "route": route, "reasons": decision["reasons"], "error": error,
                                 "final_review_status": chosen.review_status,
                                 "final_reasoner_id": chosen.reasoner_id})
            for o in chosen.observations:
                all_obs.append({"cluster_id": cluster.cluster_id, "reasoner_id": chosen.reasoner_id,
                                "review_status": chosen.review_status, **o.to_dict()})
            for a in chosen.assessments:
                rec = {"cluster_id": cluster.cluster_id, "reasoner_id": chosen.reasoner_id,
                       "review_status": chosen.review_status, **a.to_dict()}
                all_assess.append(rec)
                if a.status in (EventStatus.ARTIFACT.value, EventStatus.REJECTED.value):
                    rejected.append({"cluster_id": cluster.cluster_id, "reasoner_id": chosen.reasoner_id,
                                     "assessment": a.to_dict(), "time_range": cluster.time_range.to_dict(),
                                     "atomic_event_ids": cluster.atomic_event_ids})

        write_jsonl(s3dir / "reasoner_outputs.jsonl", outputs)
        write_jsonl(s3dir / "routing_decisions.jsonl", routing_rows)
        write_jsonl(s3dir / "observations.jsonl", all_obs)
        write_jsonl(s3dir / "assessments.jsonl", all_assess)
        write_jsonl(s3dir / "rejected_events.jsonl", rejected)
        if bridge is not None:
            write_json(s3dir / "review_queue_summary.json", {
                "queue_dir": str(queue_dir),
                "pending": len(list((queue_dir / "pending").glob("*.json"))),
                "completed": len(list((queue_dir / "completed").glob("*.json"))),
                "rejected": len(list((queue_dir / "rejected").glob("*.json"))),
                "codex_enabled": True,
            })
        outputs_map = {
            "reasoner_outputs": "stage3/reasoner_outputs.jsonl",
            "routing_decisions": "stage3/routing_decisions.jsonl",
            "observations": "stage3/observations.jsonl",
            "assessments": "stage3/assessments.jsonl",
            "rejected_events": "stage3/rejected_events.jsonl",
            "manifest": "stage3/manifest.json",
        }
        if bridge is not None:
            outputs_map["review_queue_summary"] = "stage3/review_queue_summary.json"
        manifest.metadata.update({
            "clusters_reviewed": len(outputs),
            "routes": {r: sum(1 for x in routing_rows if x["route"] == r) for r in sorted({x["route"] for x in routing_rows})},
            "rule_engine": rules.name,
            "local_llm": {"enabled": local_llm.enabled, "available": local_llm.available, "reason": local_llm.availability_reason},
            "local_vlm": {"enabled": local_vlm.enabled, "available": local_vlm.available, "reason": local_vlm.availability_reason},
            "codex_bridge_enabled": bridge is not None,
            "cloud_api_used": False,
            "elapsed_sec": round(time.time() - t0, 3),
        })
        cache.complete(manifest, outputs_map)
        logger.info("stage3 completed", clusters=len(outputs), elapsed=round(time.time() - t0, 3))
        return {"cached": False, "stage_dir": str(s3dir), "outputs": outputs_map,
                "manifest": manifest.to_dict()}
    except Exception as exc:
        cache.fail(manifest, type(exc).__name__, str(exc))
        logger.error("stage3 failed", error=str(exc), error_type=type(exc).__name__)
        raise
