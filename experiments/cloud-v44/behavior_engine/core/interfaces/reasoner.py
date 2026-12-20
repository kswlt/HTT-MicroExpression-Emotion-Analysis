"""Unified pluggable Reasoner interface for Stage3."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..schemas.reasoning import ReasonerInput, ReasonerOutput


class Reasoner(ABC):
    name: str = "base_reasoner"
    level: str = "rule"

    @abstractmethod
    def reason(self, payload: ReasonerInput) -> ReasonerOutput:
        raise NotImplementedError
