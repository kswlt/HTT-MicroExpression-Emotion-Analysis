"""Optional OpenFace FACS AU adapter (kept separate from MediaPipe blendshapes).

Only loads user-supplied OpenFace CSV or runs a locally configured OpenFace
`FeatureExtraction` binary. Never downloads weights or fabricates AU values.
"""
from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path
from typing import Any


class OpenFaceAdapter:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        f = cfg.get("face", {})
        self.enabled = bool(f.get("openface_enabled", False))
        self.binary = f.get("openface_binary")
        self.csv_path = f.get("openface_csv")
        self.frame_offset = int(f.get("openface_frame_offset", 0))
        self.available = False
        self.reason = None
        self.au_by_frame: dict[int, dict[str, float]] = {}

    def prepare(self, video_path: str | Path, work_dir: str | Path) -> dict[str, Any]:
        if not self.enabled:
            self.reason = "disabled"
            return self.info()
        csv_file = Path(self.csv_path).expanduser() if self.csv_path else None
        if csv_file and csv_file.is_file():
            self.au_by_frame = self._parse_csv(csv_file)
            self.available = bool(self.au_by_frame)
            if not self.available:
                self.reason = "csv_no_au_columns_or_empty"
            return self.info()
        if not self.binary or not Path(self.binary).is_file():
            self.reason = "openface_binary_or_csv_not_configured"
            return self.info()
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        try:
            cmd = [str(self.binary), "-f", str(video_path), "-out_dir", str(work)]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600)
            candidates = sorted(work.glob("*.csv"))
            if not candidates:
                self.reason = "openface_no_csv_output"
                return self.info()
            self.au_by_frame = self._parse_csv(candidates[0])
            self.available = bool(self.au_by_frame)
            if not self.available:
                self.reason = "openface_csv_no_au_columns"
        except Exception as exc:
            self.reason = f"openface_failed:{type(exc).__name__}:{str(exc)[:200]}"
        return self.info()

    def _parse_csv(self, path: Path) -> dict[int, dict[str, float]]:
        out: dict[int, dict[str, float]] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            au_fields = [c for c in fields if c.startswith("AU") and (c.endswith("_r") or c.endswith("_c"))]
            if not au_fields or "frame" not in fields:
                return {}
            for row in reader:
                try:
                    fi = int(float(row["frame"])) + self.frame_offset
                except (TypeError, ValueError):
                    continue
                vals = {}
                for c in au_fields:
                    v = row.get(c)
                    if v in (None, ""):
                        continue
                    try:
                        vals[c] = float(v)
                    except ValueError:
                        continue
                if vals:
                    out[fi] = vals
        return out

    def for_frame(self, frame_idx: int) -> dict[str, float]:
        return dict(self.au_by_frame.get(frame_idx, {}))

    def info(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "available": self.available,
                "backend": "openface", "reason": self.reason,
                "frames_with_au": len(self.au_by_frame),
                "separate_from_mediapipe_blendshapes": True}
