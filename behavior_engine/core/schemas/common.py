"""Common protocol primitives: real-PTS time ranges, evidence refs and versions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = "2.0"


class SchemaError(ValueError):
    """Raised when protocol objects violate required fields or invariants."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite(name: str, value: Any, *, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise SchemaError(f"{name} is required")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{name} must be numeric") from exc
    if f != f or f in (float("inf"), float("-inf")):
        raise SchemaError(f"{name} must be finite")
    return f


@dataclass
class TimeRange:
    start_sec: float
    end_sec: float

    def validate(self) -> "TimeRange":
        _finite("start_sec", self.start_sec)
        _finite("end_sec", self.end_sec)
        if self.end_sec < self.start_sec:
            raise SchemaError("TimeRange.end_sec must be >= start_sec")
        return self

    @property
    def duration_sec(self) -> float:
        return float(self.end_sec) - float(self.start_sec)

    def contains(self, sec: float) -> bool:
        return float(self.start_sec) <= float(sec) < float(self.end_sec)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"start_sec": float(self.start_sec), "end_sec": float(self.end_sec)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TimeRange":
        return cls(float(d["start_sec"]), float(d["end_sec"])).validate()


@dataclass
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float | None = None

    def validate(self) -> "BBox":
        for name in ("x0", "y0", "x1", "y1"):
            _finite(name, getattr(self, name))
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise SchemaError("BBox requires x1>=x0 and y1>=y0")
        if self.confidence is not None:
            _finite("confidence", self.confidence)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BBox":
        return cls(**{k: d.get(k) for k in ("x0", "y0", "x1", "y1", "confidence")}).validate()


@dataclass
class EvidenceRef:
    """Reference to a shared evidence file; never copies large media by default."""
    ref_id: str
    kind: str
    uri: str
    time_range: TimeRange | None = None
    checksum: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "EvidenceRef":
        if not str(self.ref_id).strip():
            raise SchemaError("EvidenceRef.ref_id is required")
        if not str(self.kind).strip():
            raise SchemaError("EvidenceRef.kind is required")
        if not str(self.uri).strip():
            raise SchemaError("EvidenceRef.uri is required")
        if self.time_range is not None:
            self.time_range.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "ref_id": self.ref_id, "kind": self.kind, "uri": self.uri,
            "time_range": self.time_range.to_dict() if self.time_range else None,
            "checksum": self.checksum, "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceRef":
        tr = TimeRange.from_dict(d["time_range"]) if d.get("time_range") else None
        return cls(d["ref_id"], d["kind"], d["uri"], tr, d.get("checksum"),
                   dict(d.get("metadata") or {})).validate()


@dataclass
class DataVersion:
    schema_version: str = SCHEMA_VERSION
    pipeline_version: str = "2.0.0.dev0"
    created_at: str = field(default_factory=utc_now)
    source_sha256: str | None = None
    config_sha256: str | None = None
    model_versions: dict[str, str] = field(default_factory=dict)
    git_commit: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "DataVersion":
        if not self.schema_version:
            raise SchemaError("DataVersion.schema_version is required")
        if not self.created_at:
            raise SchemaError("DataVersion.created_at is required")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DataVersion":
        return cls(
            schema_version=d.get("schema_version", SCHEMA_VERSION),
            pipeline_version=d.get("pipeline_version", "2.0.0.dev0"),
            created_at=d.get("created_at") or utc_now(),
            source_sha256=d.get("source_sha256"),
            config_sha256=d.get("config_sha256"),
            model_versions=dict(d.get("model_versions") or {}),
            git_commit=d.get("git_commit"),
            metadata=dict(d.get("metadata") or {}),
        ).validate()

    def is_compatible(self, other: "DataVersion") -> bool:
        return self.schema_version.split(".")[0] == other.schema_version.split(".")[0]
