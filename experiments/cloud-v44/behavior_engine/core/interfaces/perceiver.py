"""Interface for Stage1 perception backends (face/flow/pose/audio/...)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Perceiver(ABC):
    name: str = "base_perceiver"
    version: str = "0.0"

    @abstractmethod
    def run(self, input_path: str, output_dir: str, config: dict[str, Any]) -> dict[str, Any]:
        """Extract features and return persisted output references + metrics."""
        raise NotImplementedError
