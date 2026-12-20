"""Config and path helpers for the v6 four-stage pipeline."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.yaml"


def load_yaml(path: str | Path | None = None) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("PyYAML is required for configs/pipeline.yaml (pip install PyYAML)") from exc
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.is_absolute():
        p = ROOT / p
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {p}")
    return data


def resolve_path(value: str | Path, base: Path = ROOT) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def model_path(cfg: dict[str, Any], key: str = "model_path") -> Path:
    raw = cfg["hsemotion"][key]
    # Relative model paths are anchored at the repository root so configs remain portable.
    return resolve_path(raw, ROOT)


def output_dir(cfg: dict[str, Any], video_name: str, root: str | Path | None = None) -> Path:
    out_root = Path(root) if root else resolve_path(cfg["pipeline"].get("output_root", "outputs"), ROOT)
    return (out_root / video_name).resolve()


def stage_dir(out: Path, stage: str) -> Path:
    p = out / stage
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_json_sha(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return p


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def env_first(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None
