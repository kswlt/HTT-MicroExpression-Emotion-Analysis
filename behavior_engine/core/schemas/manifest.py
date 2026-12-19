"""Stage manifest for data versioning, resume and cache validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .common import DataVersion, SchemaError, utc_now


@dataclass
class StageManifest:
    stage: str
    run_id: str
    status: str = "pending"  # pending/running/completed/failed
    fingerprint: str | None = None
    data_version: DataVersion = field(default_factory=DataVersion)
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "StageManifest":
        if not str(self.stage).strip() or not str(self.run_id).strip():
            raise SchemaError("StageManifest stage/run_id required")
        if self.status not in ("pending", "running", "completed", "failed"):
            raise SchemaError(f"invalid manifest status: {self.status}")
        self.data_version.validate()
        return self

    def mark_running(self) -> "StageManifest":
        self.status = "running"
        self.started_at = utc_now()
        return self

    def mark_completed(self, outputs: dict[str, Any] | None = None) -> "StageManifest":
        self.status = "completed"
        self.finished_at = utc_now()
        if outputs:
            self.outputs.update(outputs)
        return self

    def mark_failed(self, error: dict[str, Any]) -> "StageManifest":
        self.status = "failed"
        self.finished_at = utc_now()
        self.errors.append(error)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["data_version"] = self.data_version.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StageManifest":
        return cls(
            stage=d["stage"], run_id=d["run_id"], status=d.get("status", "pending"),
            fingerprint=d.get("fingerprint"),
            data_version=DataVersion.from_dict(d.get("data_version") or {}),
            inputs=dict(d.get("inputs") or {}), outputs=dict(d.get("outputs") or {}),
            errors=list(d.get("errors") or []), started_at=d.get("started_at"),
            finished_at=d.get("finished_at"), metadata=dict(d.get("metadata") or {}),
        ).validate()
