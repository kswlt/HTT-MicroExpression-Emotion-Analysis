"""Multi-scale evidence packs and context bundles (reference-sharing by default)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .common import EvidenceRef, SchemaError, TimeRange, utc_now
from .perception import TranscriptSegment


@dataclass
class ContextBundle:
    bundle_id: str
    time_range: TimeRange
    transcript_segment_ids: list[str] = field(default_factory=list)
    speaker_ids: list[str] = field(default_factory=list)
    related_event_ids: list[str] = field(default_factory=list)
    topic_index: list[dict[str, Any]] = field(default_factory=list)
    person_info: dict[str, Any] = field(default_factory=dict)
    dialogue_windows: list[TranscriptSegment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "ContextBundle":
        if not str(self.bundle_id).strip():
            raise SchemaError("ContextBundle.bundle_id is required")
        self.time_range.validate()
        for seg in self.dialogue_windows:
            seg.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["time_range"] = self.time_range.to_dict()
        d["dialogue_windows"] = [s.to_dict() for s in self.dialogue_windows]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ContextBundle":
        return cls(
            bundle_id=d["bundle_id"], time_range=TimeRange.from_dict(d["time_range"]),
            transcript_segment_ids=list(d.get("transcript_segment_ids") or []),
            speaker_ids=list(d.get("speaker_ids") or []),
            related_event_ids=list(d.get("related_event_ids") or []),
            topic_index=list(d.get("topic_index") or []),
            person_info=dict(d.get("person_info") or {}),
            dialogue_windows=[TranscriptSegment.from_dict(x) for x in d.get("dialogue_windows", [])],
            metadata=dict(d.get("metadata") or {}),
        ).validate()


@dataclass
class EvidencePack:
    """L0 micro, L1 behavior clip, L2 interaction context, L3 global context.

    All evidence is referenced through shared file URIs to avoid duplicating large media.
    """
    pack_id: str
    cluster_id: str
    l0_micro: list[EvidenceRef] = field(default_factory=list)
    l1_behavior: list[EvidenceRef] = field(default_factory=list)
    l2_context: list[EvidenceRef] = field(default_factory=list)
    l3_global: list[EvidenceRef] = field(default_factory=list)
    context_bundle_id: str | None = None
    shared_refs_only: bool = True
    schema_version: str = "2.0"
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def all_refs(self) -> list[EvidenceRef]:
        return self.l0_micro + self.l1_behavior + self.l2_context + self.l3_global

    def validate(self) -> "EvidencePack":
        if not str(self.pack_id).strip() or not str(self.cluster_id).strip():
            raise SchemaError("EvidencePack pack_id/cluster_id are required")
        if not self.shared_refs_only:
            raise SchemaError("EvidencePack must reference shared files instead of embedding media")
        seen: set[str] = set()
        for ref in self.all_refs():
            ref.validate()
            if ref.ref_id in seen:
                raise SchemaError(f"duplicate EvidenceRef.ref_id in pack: {ref.ref_id}")
            seen.add(ref.ref_id)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "pack_id": self.pack_id, "cluster_id": self.cluster_id,
            "l0_micro": [r.to_dict() for r in self.l0_micro],
            "l1_behavior": [r.to_dict() for r in self.l1_behavior],
            "l2_context": [r.to_dict() for r in self.l2_context],
            "l3_global": [r.to_dict() for r in self.l3_global],
            "context_bundle_id": self.context_bundle_id,
            "shared_refs_only": self.shared_refs_only,
            "schema_version": self.schema_version,
            "created_at": self.created_at, "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidencePack":
        return cls(
            pack_id=d["pack_id"], cluster_id=d["cluster_id"],
            l0_micro=[EvidenceRef.from_dict(x) for x in d.get("l0_micro", [])],
            l1_behavior=[EvidenceRef.from_dict(x) for x in d.get("l1_behavior", [])],
            l2_context=[EvidenceRef.from_dict(x) for x in d.get("l2_context", [])],
            l3_global=[EvidenceRef.from_dict(x) for x in d.get("l3_global", [])],
            context_bundle_id=d.get("context_bundle_id"),
            shared_refs_only=bool(d.get("shared_refs_only", True)),
            schema_version=d.get("schema_version", "2.0"),
            created_at=d.get("created_at") or utc_now(),
            metadata=dict(d.get("metadata") or {}),
        ).validate()
