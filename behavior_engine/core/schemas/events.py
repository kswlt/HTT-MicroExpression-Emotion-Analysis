"""Unified atomic events, clusters and causal-agnostic temporal event graph."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .common import EvidenceRef, SchemaError, TimeRange, _finite, utc_now


class Modality(str, Enum):
    FACE_MOTION = "face_motion"
    OPTICAL_FLOW = "optical_flow"
    HEAD_MOTION = "head_motion"
    BODY_POSE = "body_pose"
    GESTURE = "gesture"
    AUDIO = "audio"
    SPEECH = "speech"
    DIALOGUE = "dialogue"
    INTERACTION = "interaction"
    MACRO_EXPRESSION = "macro_expression"


class EventStatus(str, Enum):
    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    UNCERTAIN = "uncertain"
    ARTIFACT = "artifact"
    REJECTED = "rejected"


class EdgeRelation(str, Enum):
    BEFORE = "BEFORE"
    AFTER = "AFTER"
    OVERLAP = "OVERLAP"
    CO_OCCUR = "CO_OCCUR"
    SAME_PERSON = "SAME_PERSON"
    DEVIATION_FROM_BASELINE = "DEVIATION_FROM_BASELINE"
    RESPONSE_CANDIDATE = "RESPONSE_CANDIDATE"


@dataclass
class AtomicEvent:
    """Single detector candidate. onset/apex/offset are PTS seconds; incomplete shapes allowed."""
    event_id: str
    person_id: str
    shot_id: int
    modality: str
    event_type: str
    onset_sec: float
    detector_id: str
    onset_frame: int | None = None
    apex_sec: float | None = None
    offset_sec: float | None = None
    apex_frame: int | None = None
    offset_frame: int | None = None
    complete_shape: bool = True
    multi_peak: bool = False
    truncated_by_occlusion: bool = False
    speaking_during_event: bool | None = None
    feature_refs: list[str] = field(default_factory=list)
    quality_score: float | None = None
    evidence_refs: list[EvidenceRef] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)
    schema_version: str = "2.0"
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "AtomicEvent":
        if not str(self.event_id).strip():
            raise SchemaError("AtomicEvent.event_id is required")
        if not str(self.person_id).strip():
            raise SchemaError("AtomicEvent.person_id is required (use 'unknown' when unresolved)")
        if int(self.shot_id) < 0:
            raise SchemaError("AtomicEvent.shot_id must be >= 0 or an explicit unresolved sentinel")
        if not str(self.detector_id).strip():
            raise SchemaError("AtomicEvent.detector_id is required")
        _finite("onset_sec", self.onset_sec)
        for name in ("apex_sec", "offset_sec"):
            val = getattr(self, name)
            if val is not None:
                _finite(name, val)
                if val < self.onset_sec:
                    raise SchemaError(f"{name} must be >= onset_sec")
        if self.offset_sec is not None and self.apex_sec is not None and self.apex_sec > self.offset_sec:
            raise SchemaError("apex_sec must be <= offset_sec")
        for ref in self.evidence_refs:
            ref.validate()
        if self.quality_score is not None:
            _finite("quality_score", self.quality_score)
        return self

    @property
    def time_range(self) -> TimeRange:
        end = self.offset_sec if self.offset_sec is not None else self.onset_sec
        return TimeRange(self.onset_sec, end).validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["evidence_refs"] = [r.to_dict() for r in self.evidence_refs]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AtomicEvent":
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in d.items() if k in known}
        payload["evidence_refs"] = [EvidenceRef.from_dict(x) for x in d.get("evidence_refs", [])]
        payload.setdefault("feature_refs", [])
        payload.setdefault("features", {})
        payload.setdefault("metadata", {})
        return cls(**payload).validate()


@dataclass
class EventCluster:
    """Organizes related atomic events without destroying their original boundaries."""
    cluster_id: str
    atomic_event_ids: list[str]
    time_range: TimeRange
    person_ids: list[str] = field(default_factory=list)
    shot_ids: list[int] = field(default_factory=list)
    summary: str = ""
    score: float | None = None
    mismatch_flag: bool = False
    evidence_pack_id: str | None = None
    schema_version: str = "2.0"
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "EventCluster":
        if not str(self.cluster_id).strip():
            raise SchemaError("EventCluster.cluster_id is required")
        if not self.atomic_event_ids:
            raise SchemaError("EventCluster must reference at least one atomic event")
        self.time_range.validate()
        if len(set(self.atomic_event_ids)) != len(self.atomic_event_ids):
            raise SchemaError("EventCluster atomic_event_ids must be unique")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["time_range"] = self.time_range.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EventCluster":
        return cls(
            cluster_id=d["cluster_id"], atomic_event_ids=list(d["atomic_event_ids"]),
            time_range=TimeRange.from_dict(d["time_range"]),
            person_ids=list(d.get("person_ids") or []), shot_ids=[int(x) for x in d.get("shot_ids", [])],
            summary=d.get("summary", ""), score=d.get("score"),
            mismatch_flag=bool(d.get("mismatch_flag", False)),
            evidence_pack_id=d.get("evidence_pack_id"), schema_version=d.get("schema_version", "2.0"),
            created_at=d.get("created_at") or utc_now(), metadata=dict(d.get("metadata") or {}),
        ).validate()


@dataclass
class GraphNode:
    node_id: str
    node_type: str
    ref_id: str
    start_sec: float
    end_sec: float
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "GraphNode":
        if not str(self.node_id).strip() or not str(self.ref_id).strip():
            raise SchemaError("GraphNode node_id/ref_id are required")
        _finite("start_sec", self.start_sec)
        _finite("end_sec", self.end_sec)
        if self.end_sec < self.start_sec:
            raise SchemaError("GraphNode end_sec must be >= start_sec")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GraphNode":
        return cls(**{**d, "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class GraphEdge:
    edge_id: str
    source_node_id: str
    target_node_id: str
    relation: str
    evidence_refs: list[str] = field(default_factory=list)
    time_justification: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "GraphEdge":
        if self.relation not in {e.value for e in EdgeRelation}:
            raise SchemaError(f"unsupported graph relation: {self.relation}")
        if not self.source_node_id or not self.target_node_id:
            raise SchemaError("GraphEdge source/target required")
        if not self.time_justification and not self.evidence_refs:
            raise SchemaError("GraphEdge requires time_justification or evidence_refs")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GraphEdge":
        return cls(**{**d, "evidence_refs": list(d.get("evidence_refs") or []),
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class TemporalEventGraph:
    graph_id: str
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    schema_version: str = "2.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: GraphNode) -> None:
        node.validate()
        if any(n.node_id == node.node_id for n in self.nodes):
            raise SchemaError(f"duplicate node_id: {node.node_id}")
        self.nodes.append(node)

    def add_edge(self, edge: GraphEdge) -> None:
        edge.validate()
        ids = {n.node_id for n in self.nodes}
        if edge.source_node_id not in ids or edge.target_node_id not in ids:
            raise SchemaError("GraphEdge endpoints must exist in graph nodes")
        if any(e.edge_id == edge.edge_id for e in self.edges):
            raise SchemaError(f"duplicate edge_id: {edge.edge_id}")
        self.edges.append(edge)

    def validate(self) -> "TemporalEventGraph":
        for n in self.nodes:
            n.validate()
        node_ids = {n.node_id for n in self.nodes}
        if len(node_ids) != len(self.nodes):
            raise SchemaError("duplicate graph node_id")
        for e in self.edges:
            e.validate()
            if e.source_node_id not in node_ids or e.target_node_id not in node_ids:
                raise SchemaError("GraphEdge endpoint not found in nodes")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "graph_id": self.graph_id, "schema_version": self.schema_version,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges], "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TemporalEventGraph":
        g = cls(graph_id=d["graph_id"], schema_version=d.get("schema_version", "2.0"),
                metadata=dict(d.get("metadata") or {}))
        g.nodes = [GraphNode.from_dict(x) for x in d.get("nodes", [])]
        g.edges = [GraphEdge.from_dict(x) for x in d.get("edges", [])]
        return g.validate()
