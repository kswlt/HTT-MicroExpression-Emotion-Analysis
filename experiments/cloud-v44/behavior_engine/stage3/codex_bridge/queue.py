"""File-only Codex review bridge: pending/completed/rejected/schemas + guides, no API key/web scraping."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...core.io import write_json
from ...core.schemas import (Assessment, CounterEvidence, DataVersion, EventCluster, EvidencePack,
                             EvidenceQuality, Observation, ReasonerOutput, ReviewStatus)
from ..validators.result_validator import CODEX_RESULT_SCHEMA, validate_codex_result

REVIEW_GUIDE = """# Review Queue Guide

1. Pick one JSON task from `pending/` and inspect all referenced keyframes, clips, and structured features.
2. Codex is an optional external reviewer. It must not overwrite `v2/stage1/` or `v2/stage2/` raw artifacts.
3. If native video reading is unavailable, fall back to keyframes (L0), structured features, and timestamped transcript.
4. Separate directly visible actions, detector candidates, contextual interpretations, counter-evidence and unknowns.
5. Do not output lie probability, hidden emotion probability, personality or psychological certainty.
6. Write a result matching `schemas/codex_result.schema.json` to `completed/<task_id>.json`.
7. Keep `task_id`, `event_id`, `data_version`, and evidence references exact.
"""

AGENTS_GUIDE = """# AGENTS.md for Review Queue

- Only read files in this review queue and referenced evidence paths.
- Never modify `v2/stage1`, `v2/stage2`, or source videos.
- Output valid JSON only to `completed/<task_id>.json`.
- Use the provided queue JSON Schema and REVIEW_GUIDE.
- If evidence is insufficient, state limitations and use status `uncertain` or `artifact`.
- Do not make causal, psychological, or deception claims.
"""


class CodexBridge:
    def __init__(self, queue_dir: str | Path, v2_root: str | Path, cfg: dict[str, Any] | None = None):
        self.queue_dir = Path(queue_dir)
        self.v2_root = Path(v2_root)
        self.cfg = cfg or {}
        for sub in ("pending", "completed", "rejected", "schemas"):
            (self.queue_dir / sub).mkdir(parents=True, exist_ok=True)
        write_json(self.queue_dir / "schemas" / "codex_result.schema.json", CODEX_RESULT_SCHEMA)
        (self.queue_dir / "REVIEW_GUIDE.md").write_text(REVIEW_GUIDE, encoding="utf-8")
        (self.queue_dir / "AGENTS.md").write_text(AGENTS_GUIDE, encoding="utf-8")

    def _abs_uri(self, uri: str) -> str:
        p = Path(uri)
        return str(p.resolve()) if p.is_absolute() else str((self.v2_root / p).resolve())

    def export_task(self, cluster: EventCluster, atomic_events: list[Any], pack: EvidencePack,
                    context_bundle: Any, rule_output: ReasonerOutput,
                    data_version: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
        task_id = f"review_{cluster.cluster_id}"
        evidence_refs = []
        keyframes = []
        local_videos = []
        for ref in pack.all_refs():
            item = ref.to_dict()
            item["absolute_path"] = self._abs_uri(ref.uri)
            evidence_refs.append(item)
            if ref.kind == "image" and item["absolute_path"] not in keyframes:
                keyframes.append(item["absolute_path"])
            if ref.kind == "video":
                local_videos.append(item["absolute_path"])
        dialogue = []
        if context_bundle is not None:
            dialogue = [s.to_dict() for s in context_bundle.dialogue_windows]
        task = {
            "task_id": task_id,
            "event_id": cluster.cluster_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "question": "复核该事件簇的直接可见动作、候选边界、宏微反差与干扰/伪影可能性，区分事实/候选/解释/反证/未知。",
            "route_reasons": reasons,
            "cluster": cluster.to_dict(),
            "atomic_event_ids": list(cluster.atomic_event_ids),
            "time_range_sec": cluster.time_range.to_dict(),
            "evidence_refs": evidence_refs,
            "allowed_evidence_refs": [r["ref_id"] for r in evidence_refs],
            "keyframes": keyframes,
            "local_video_paths": local_videos,
            "dialogue_context": dialogue,
            "transcript_available": bool(dialogue),
            "local_analysis_result": rule_output.to_dict(),
            "evidence_conflicts": [c.to_dict() for c in rule_output.counter_evidence],
            "output_schema": CODEX_RESULT_SCHEMA,
            "output_path": f"completed/{task_id}.json",
            "data_version": data_version,
            "notes": [
                "Codex external review is optional and file-based; no API key or web session is used.",
                "If unable to read video directly, rely on keyframes + structured features + transcript.",
                "Do not overwrite v2/stage1 or v2/stage2 artifacts.",
            ],
        }
        write_json(self.queue_dir / "pending" / f"{task_id}.json", task)
        return task

    def import_completed(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for result_path in sorted((self.queue_dir / "completed").glob("*.json")):
            if result_path.name.endswith(".errors.json"):
                continue
            try:
                result = json.loads(result_path.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                self._reject(result_path, None, [f"invalid JSON: {exc}"])
                continue
            task_id = result.get("task_id") if isinstance(result, dict) else None
            task_path = self.queue_dir / "pending" / f"{task_id}.json" if task_id else None
            if task_path is None or not task_path.is_file():
                self._reject(result_path, result, [f"pending task not found for task_id={task_id}"])
                continue
            task = json.loads(task_path.read_text(encoding="utf-8-sig"))
            errors = validate_codex_result(result, task)
            if errors:
                self._reject(result_path, result, errors)
                continue
            out = self._to_reasoner_output(result, task)
            target = self.v2_root / "stage3" / "codex_imported" / f"{task_id}.validated.json"
            write_json(target, {"task_id": task_id, "event_id": result.get("event_id"),
                                "validated_at": datetime.now(timezone.utc).isoformat(),
                                "result": result, "reasoner_output": out.to_dict()})
            results.append({"task_id": task_id, "path": str(target), "output": out})
        return results

    def _reject(self, result_path: Path, result: Any, errors: list[str]) -> None:
        target = self.queue_dir / "rejected" / result_path.name
        shutil.move(str(result_path), str(target))
        write_json(self.queue_dir / "rejected" / (result_path.stem + ".errors.json"),
                   {"errors": errors, "result": result,
                    "rejected_at": datetime.now(timezone.utc).isoformat()})

    def _to_reasoner_output(self, result: dict[str, Any], task: dict[str, Any]) -> ReasonerOutput:
        observations = [Observation(text=str(o["text"]),
                                    evidence_refs=[str(x) for x in (o.get("evidence_refs") or [])],
                                    timestamps_sec=[float(x) for x in (o.get("timestamps_sec") or [])],
                                    metadata={"source": "codex_review"}).validate()
                        for o in result.get("observations", [])]
        assessments = [Assessment(
            label=str(a["label"]), explanation=str(a.get("explanation", "")),
            status=str(a["status"]), evidence_refs=[str(x) for x in (a.get("evidence_refs") or [])],
            alternative_explanations=[str(x) for x in (a.get("alternative_explanations") or [])],
            confidence=None, metadata={"source": "codex_review", "model_confidence_not_used": True},
        ).validate() for a in result.get("assessments", [])]
        counter = [CounterEvidence(
            description=str(c["description"]),
            evidence_refs=[str(x) for x in (c.get("evidence_refs") or [])],
            alternative_explanation=str(c.get("alternative_explanation", "")),
            metadata={"source": "codex_review"},
        ).validate() for c in result.get("counter_evidence", [])]
        # Preserve task rule evidence quality score as baseline; codex limitations in warnings.
        rule_eq = (task.get("local_analysis_result") or {}).get("evidence_quality") or {}
        eq = EvidenceQuality(
            score=rule_eq.get("score"), coverage=dict(rule_eq.get("coverage") or {}),
            missing_modalities=list(rule_eq.get("missing_modalities") or []),
            warnings=list(result.get("evidence_limitations") or []),
            metadata={"source": "codex_review_summary", "summary": result.get("summary")},
        ).validate()
        return ReasonerOutput(
            cluster_id=str(result["event_id"]), reasoner_id="codex_external",
            observations=observations, assessments=assessments, counter_evidence=counter,
            evidence_quality=eq, review_status=ReviewStatus.CODEX_REVIEWED.value,
            metadata={"task_id": result["task_id"], "codex_summary": result.get("summary"),
                      "file_based_external_review": True, "no_cloud_api_in_engine": True},
        ).validate()
