"""Pluggable reasoning input/output protocol. Cloud APIs are never required."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .common import SchemaError, _finite, utc_now
from .events import AtomicEvent, EventCluster, EventStatus, TemporalEventGraph
from .evidence import ContextBundle, EvidencePack


class ReviewStatus(str, Enum):
    PENDING = "pending"
    RULE_REVIEWED = "rule_reviewed"
    LOCAL_LLM_REVIEWED = "local_llm_reviewed"
    LOCAL_VLM_REVIEWED = "local_vlm_reviewed"
    CODEX_PENDING = "codex_pending"
    CODEX_REVIEWED = "codex_reviewed"
    REJECTED = "rejected"


@dataclass
class Observation:
    """Directly observed facts grounded in feature/evidence references."""
    text: str
    evidence_refs: list[str] = field(default_factory=list)
    timestamps_sec: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "Observation":
        if not str(self.text).strip():
            raise SchemaError("Observation.text is required")
        for t in self.timestamps_sec:
            _finite("timestamps_sec", t)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Observation":
        return cls(text=d["text"], evidence_refs=list(d.get("evidence_refs") or []),
                   timestamps_sec=[float(x) for x in d.get("timestamps_sec", [])],
                   metadata=dict(d.get("metadata") or {})).validate()


@dataclass
class Assessment:
    label: str
    explanation: str
    status: str = EventStatus.UNCERTAIN.value
    evidence_refs: list[str] = field(default_factory=list)
    alternative_explanations: list[str] = field(default_factory=list)
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "Assessment":
        if not str(self.label).strip():
            raise SchemaError("Assessment.label is required")
        if self.status not in {s.value for s in EventStatus}:
            raise SchemaError(f"invalid event status: {self.status}")
        if self.confidence is not None:
            _finite("confidence", self.confidence)
            if not (0 <= self.confidence <= 1):
                raise SchemaError("Assessment.confidence must be in [0,1]")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Assessment":
        return cls(**{**d, "evidence_refs": list(d.get("evidence_refs") or []),
                      "alternative_explanations": list(d.get("alternative_explanations") or []),
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class CounterEvidence:
    description: str
    evidence_refs: list[str] = field(default_factory=list)
    alternative_explanation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "CounterEvidence":
        if not str(self.description).strip():
            raise SchemaError("CounterEvidence.description is required")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CounterEvidence":
        return cls(**{**d, "evidence_refs": list(d.get("evidence_refs") or []),
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class EvidenceQuality:
    score: float | None = None
    coverage: dict[str, float] = field(default_factory=dict)
    missing_modalities: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "EvidenceQuality":
        if self.score is not None:
            _finite("score", self.score)
            if not (0 <= self.score <= 1):
                raise SchemaError("EvidenceQuality.score must be in [0,1]")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceQuality":
        return cls(score=d.get("score"), coverage=dict(d.get("coverage") or {}),
                   missing_modalities=list(d.get("missing_modalities") or []),
                   warnings=list(d.get("warnings") or []),
                   metadata=dict(d.get("metadata") or {})).validate()


@dataclass
class ReasonerInput:
    cluster: EventCluster
    atomic_events: list[AtomicEvent]
    evidence_pack: EvidencePack
    context_bundle: ContextBundle | None = None
    temporal_graph: TemporalEventGraph | None = None
    data_version: dict[str, Any] | None = None

    def validate(self) -> "ReasonerInput":
        self.cluster.validate()
        for ev in self.atomic_events:
            ev.validate()
        self.evidence_pack.validate()
        if self.context_bundle:
            self.context_bundle.validate()
        if self.temporal_graph:
            self.temporal_graph.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "cluster": self.cluster.to_dict(),
            "atomic_events": [e.to_dict() for e in self.atomic_events],
            "evidence_pack": self.evidence_pack.to_dict(),
            "context_bundle": self.context_bundle.to_dict() if self.context_bundle else None,
            "temporal_graph": self.temporal_graph.to_dict() if self.temporal_graph else None,
            "data_version": self.data_version,
        }


@dataclass
class ReasonerOutput:
    cluster_id: str
    reasoner_id: str
    observations: list[Observation] = field(default_factory=list)
    assessments: list[Assessment] = field(default_factory=list)
    counter_evidence: list[CounterEvidence] = field(default_factory=list)
    evidence_quality: EvidenceQuality = field(default_factory=EvidenceQuality)
    review_status: str = ReviewStatus.PENDING.value
    schema_version: str = "2.0"
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "ReasonerOutput":
        if not str(self.cluster_id).strip() or not str(self.reasoner_id).strip():
            raise SchemaError("ReasonerOutput cluster_id/reasoner_id required")
        if self.review_status not in {s.value for s in ReviewStatus}:
            raise SchemaError(f"invalid review_status: {self.review_status}")
        for o in self.observations:
            o.validate()
        for a in self.assessments:
            a.validate()
        for c in self.counter_evidence:
            c.validate()
        self.evidence_quality.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "cluster_id": self.cluster_id, "reasoner_id": self.reasoner_id,
            "observations": [o.to_dict() for o in self.observations],
            "assessments": [a.to_dict() for a in self.assessments],
            "counter_evidence": [c.to_dict() for c in self.counter_evidence],
            "evidence_quality": self.evidence_quality.to_dict(),
            "review_status": self.review_status, "schema_version": self.schema_version,
            "created_at": self.created_at, "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReasonerOutput":
        return cls(
            cluster_id=d["cluster_id"], reasoner_id=d["reasoner_id"],
            observations=[Observation.from_dict(x) for x in d.get("observations", [])],
            assessments=[Assessment.from_dict(x) for x in d.get("assessments", [])],
            counter_evidence=[CounterEvidence.from_dict(x) for x in d.get("counter_evidence", [])],
            evidence_quality=EvidenceQuality.from_dict(d.get("evidence_quality") or {}),
            review_status=d.get("review_status", ReviewStatus.PENDING.value),
            schema_version=d.get("schema_version", "2.0"),
            created_at=d.get("created_at") or utc_now(),
            metadata=dict(d.get("metadata") or {}),
        ).validate()
