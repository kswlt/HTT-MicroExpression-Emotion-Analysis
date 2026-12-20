"""Stage1 feature store: raw_* immutable, detect_* light denoise, smooth_* visualization."""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from ...core.io import write_feature_table, write_json
from ...core.schemas import DataVersion


def _median(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return float(statistics.median(v)) if v else None


def _mean(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return float(sum(v) / len(v)) if v else None


class FeatureStore:
    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or {}

    def add_tracks(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Add detect_* (rolling median 3) and smooth_* (rolling mean 5) within person+shot."""
        if not rows:
            return rows
        raw_keys = [k for k in rows[0].keys() if k.startswith("raw_")]
        # Sort by person, shot, frame for rolling windows.
        order = sorted(range(len(rows)), key=lambda i: (str(rows[i].get("person_id")),
                                                      int(rows[i].get("shot_id", -1)),
                                                      int(rows[i].get("frame_index", 0))))
        grouped: dict[tuple[str, int, str], list[int]] = {}
        for idx in order:
            r = rows[idx]
            for k in raw_keys:
                grouped.setdefault((str(r.get("person_id")), int(r.get("shot_id", -1)), k), []).append(idx)
        for (pid, sid, key), idxs in grouped.items():
            for pos, ridx in enumerate(idxs):
                vals3 = [rows[idxs[j]].get(key) if 0 <= j < len(idxs) else None
                         for j in range(pos - 1, pos + 2)]
                vals5 = [rows[idxs[j]].get(key) if 0 <= j < len(idxs) else None
                         for j in range(pos - 2, pos + 3)]
                rows[ridx]["detect_" + key[4:]] = _median(vals3)
                rows[ridx]["smooth_" + key[4:]] = _mean(vals5)
        return rows


def write_stage1_features(rows: list[dict[str, Any]], stage1_dir: str | Path,
                          data_version: DataVersion | None, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    store = FeatureStore(cfg)
    rows = store.add_tracks(rows)
    s1 = Path(stage1_dir)
    s1.mkdir(parents=True, exist_ok=True)
    target = s1 / "frame_features.parquet"
    meta = write_feature_table(target, rows, data_version)
    if meta.get("path"):
        meta["path"] = Path(meta["path"]).name
    if rows:
        meta["columns"] = sorted(rows[0].keys())
        meta["raw_columns"] = sorted(k for k in rows[0].keys() if k.startswith("raw_"))
        meta["detect_columns"] = sorted(k for k in rows[0].keys() if k.startswith("detect_"))
        meta["smooth_columns"] = sorted(k for k in rows[0].keys() if k.startswith("smooth_"))
    write_json(s1 / "frame_features.meta.json", meta)
    return meta
