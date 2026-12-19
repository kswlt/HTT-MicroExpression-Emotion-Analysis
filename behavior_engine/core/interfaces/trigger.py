"""Unified Trigger interface for Stage2 independent channels."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..schemas.events import AtomicEvent


@dataclass
class TriggerContext:
    """Read-only view over persisted Stage1 features and baselines."""
    video_id: str
    fps_nominal: float | None
    features: dict[str, Any] = field(default_factory=dict)
    baselines: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class Trigger(ABC):
    """Every trigger emits independent candidates; no modality is mandatory for all events."""
    name: str = "base_trigger"
    modality: str = "unknown"
    detector_id: str = "base_trigger.v1"

    @abstractmethod
    def detect(self, context: TriggerContext) -> list[AtomicEvent]:
        raise NotImplementedError
