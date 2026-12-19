"""Shared prompt/schema/parsing for optional local LLM/VLM reasoners."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

from ...core.schemas import (Assessment, CounterEvidence, EvidenceQuality, Observation,
                             ReasonerInput, ReasonerOutput, ReviewStatus, SchemaError)

LOCAL_OUTPUT_INSTRUCTIONS = """你是本地推理模块，只做证据复核，不得依赖任何云 API。
固定规则：
1. 只依据输入的结构化事件、证据引用、对话上下文与时序图；不要编造画面外事实。
2. 不推断真实情绪、撒谎、人格、私人关系或心理状态，不输出心理概率。
3. 明确区分：直接观察事实、算法候选事件、可能解释、反证/替代解释、当前无法确定信息。
4. 如果证据冲突或质量不足，选择 uncertain 或 artifact，并列出 limitations。
5. 仅输出 JSON 对象，字段：
{"observations":[{"text":"...","evidence_refs":["..."],"timestamps_sec":[0.0]}],
 "assessments":[{"label":"...","explanation":"...","status":"confirmed|probable|uncertain|artifact|rejected","evidence_refs":["..."],"alternative_explanations":["..."]}],
 "counter_evidence":[{"description":"...","evidence_refs":["..."],"alternative_explanation":"..."}],
 "evidence_limitations":["..."]}
"""

_VISUAL_PREFIX = """先独立描述你在关键帧中看到的可见动作（只写可见事实），再结合本地触发器结果进行验证。
不要把视觉模型作为微表情检测的唯一依据；如看不到明确动作或图像缺失，必须在 limitations 中说明。
"""


def is_local_url(url: str | None) -> bool:
    if not url:
        return True
    try:
        host = urlparse(url).hostname or ""
    except Exception:
        return False
    return host in ("localhost", "127.0.0.1", "::1", "") or host.startswith("127.")


def input_to_json(payload: ReasonerInput, max_graph_edges: int = 40) -> dict[str, Any]:
    d = payload.to_dict()
    if d.get("temporal_graph"):
        d["temporal_graph"]["edges"] = d["temporal_graph"].get("edges", [])[:max_graph_edges]
    return d


def parse_local_output(text: str, payload: ReasonerInput, reasoner_id: str,
                       review_status: ReviewStatus) -> ReasonerOutput:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        obj = json.loads(text)
    except Exception as exc:
        raise SchemaError(f"local model output is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise SchemaError("local model output must be JSON object")
    allowed_refs = {r.ref_id for r in payload.evidence_pack.all_refs()}
    observations = []
    for o in obj.get("observations") or []:
        if isinstance(o, str):
            o = {"text": o, "evidence_refs": [], "timestamps_sec": []}
        if not isinstance(o, dict) or not o.get("text"):
            raise SchemaError("observation item requires text")
        refs = [str(x) for x in (o.get("evidence_refs") or [])]
        bad = [r for r in refs if allowed_refs and r not in allowed_refs]
        if bad:
            raise SchemaError(f"observation references unknown evidence: {bad}")
        observations.append(Observation(text=str(o["text"]), evidence_refs=refs,
                                        timestamps_sec=[float(x) for x in (o.get("timestamps_sec") or [])]).validate())
    assessments = []
    for a in obj.get("assessments") or []:
        if not isinstance(a, dict):
            raise SchemaError("assessment item must be object")
        refs = [str(x) for x in (a.get("evidence_refs") or [])]
        bad = [r for r in refs if allowed_refs and r not in allowed_refs]
        if bad:
            raise SchemaError(f"assessment references unknown evidence: {bad}")
        assessments.append(Assessment(
            label=str(a.get("label", "uncertain_candidate")),
            explanation=str(a.get("explanation", "")),
            status=str(a.get("status", "uncertain")),
            evidence_refs=refs,
            alternative_explanations=[str(x) for x in (a.get("alternative_explanations") or [])],
            confidence=None,
            metadata={"source": "local_model", "model_confidence_not_used": True},
        ).validate())
    if not assessments:
        raise SchemaError("local output requires at least one assessment")
    counter = []
    for c in obj.get("counter_evidence") or []:
        if not isinstance(c, dict):
            raise SchemaError("counter_evidence item must be object")
        refs = [str(x) for x in (c.get("evidence_refs") or [])]
        bad = [r for r in refs if allowed_refs and r not in allowed_refs]
        if bad:
            raise SchemaError(f"counter_evidence references unknown evidence: {bad}")
        counter.append(CounterEvidence(
            description=str(c.get("description", "")),
            evidence_refs=refs,
            alternative_explanation=str(c.get("alternative_explanation", "")),
        ).validate())
    limitations = [str(x) for x in (obj.get("evidence_limitations") or [])]
    payload.validate()
    return ReasonerOutput(
        cluster_id=payload.cluster.cluster_id,
        reasoner_id=reasoner_id,
        observations=observations,
        assessments=assessments,
        counter_evidence=counter,
        evidence_quality=EvidenceQuality(
            score=None, coverage={}, missing_modalities=[], warnings=limitations,
            metadata={"evidence_limitations": limitations,
                      "model_self_confidence_not_used": True}),
        review_status=review_status.value,
        metadata={"local_inference": True, "no_cloud_api": True},
    ).validate()
