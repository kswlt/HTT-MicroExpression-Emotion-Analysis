"""Structured JSONL stage logging without third-party dependencies."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .schemas.common import utc_now


class StageLogger:
    def __init__(self, log_path: str | Path, *, stage: str = "engine", run_id: str | None = None):
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stage = stage
        self.run_id = run_id

    def log(self, level: str, message: str, **fields: Any) -> dict[str, Any]:
        rec = {"ts": utc_now(), "epoch": time.time(), "level": level,
               "stage": self.stage, "run_id": self.run_id,
               "message": message, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec

    def info(self, message: str, **fields: Any) -> dict[str, Any]:
        return self.log("INFO", message, **fields)

    def warn(self, message: str, **fields: Any) -> dict[str, Any]:
        return self.log("WARNING", message, **fields)

    def error(self, message: str, **fields: Any) -> dict[str, Any]:
        return self.log("ERROR", message, **fields)
