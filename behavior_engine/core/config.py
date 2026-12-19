"""YAML config loading with deep merge and config fingerprinting."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parent
DEFAULT_CONFIG = ENGINE_ROOT / "configs" / "default.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML required (pip install PyYAML)") from exc
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {p}")
    return data


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_yaml(DEFAULT_CONFIG)
    if path:
        cfg = deep_merge(cfg, load_yaml(path))
    return cfg


def config_sha256(cfg: dict[str, Any]) -> str:
    raw = json.dumps(cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def ensure_cloud_disabled(cfg: dict[str, Any]) -> None:
    """V2 core cannot make a paid cloud API a required path."""
    reasoning = cfg.get("reasoning", {})
    if reasoning.get("cloud_api_enabled", False):
        raise ValueError("Behavior Engine V2 forbids enabling paid cloud APIs as a required module")
