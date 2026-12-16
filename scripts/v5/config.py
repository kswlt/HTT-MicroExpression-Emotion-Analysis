"""Config loading. V5 uses JSON configs so the existing .venv needs no new YAML dependency."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "v5"

def _load(name):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))

def load_all():
    return {
        "analysis": _load("analysis.json"),
        "models": _load("models.json"),
        "thresholds": _load("thresholds.json"),
        "colors": _load("colors.json"),
        "layout": _load("layout.json"),
        "typography": _load("typography.json"),
        "rendering": _load("rendering.json"),
        "storyboard": _load("storyboard.json"),
    }

def out_dir(cfg):
    return ROOT / cfg["analysis"]["output_dir"]

def pub_dir(cfg):
    return ROOT / cfg["analysis"]["publish_dir"]

