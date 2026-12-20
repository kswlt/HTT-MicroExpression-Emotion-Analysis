"""Persistence helpers: strict JSON/JSONL and explicit-missing feature tables."""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .schemas.common import DataVersion


def _clean(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def write_json(path: str | Path, obj: Any, *, atomic: bool = True) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if not atomic:
        p.write_text(text, encoding="utf-8")
        return p
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_jsonl(path: str | Path, items: Iterable[Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for item in items:
            obj = item.to_dict() if hasattr(item, "to_dict") else item
            f.write(json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False) + "\n")
    return p


def read_jsonl(path: str | Path) -> list[Any]:
    out = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_feature_table(path: str | Path, rows: list[dict[str, Any]],
                        data_version: DataVersion | None = None) -> dict[str, Any]:
    """Persist feature rows. Uses Parquet when pyarrow exists, else JSONL with explicit metadata.

    Missing values are serialized as JSON null, never as zero-filled numbers.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    missing = sorted({k for r in rows for k, v in r.items() if v is None})
    meta = {
        "rows": len(rows),
        "missing_policy": "explicit_null_never_zero_filled",
        "columns_with_nulls": missing,
        "data_version": data_version.to_dict() if data_version else None,
    }
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            p = p.with_suffix(".jsonl")
            write_jsonl(p, rows)
            meta.update({"format": "jsonl_fallback", "requested_format": "parquet",
                         "reason": "pyarrow_not_installed", "path": str(p)})
            return meta
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, p)
        meta.update({"format": "parquet", "path": str(p)})
        return meta
    write_jsonl(p, rows)
    meta.update({"format": "jsonl", "path": str(p)})
    return meta
