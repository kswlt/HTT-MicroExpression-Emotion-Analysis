"""Ablation configs for incremental capability evaluation."""
from __future__ import annotations

import copy
from typing import Any

ABLATION_LEVELS = [
    "face_only",
    "face_optical_flow",
    "face_optical_flow_pose",
    "face_optical_flow_pose_audio",
    "face_optical_flow_pose_audio_dialogue",
    "plus_local_llm",
    "plus_codex_review",
]


def ablation_configs(base_cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for level in ABLATION_LEVELS:
        cfg = copy.deepcopy(base_cfg)
        t = cfg.setdefault("triggers", {})
        # Base face-only starts with all extra modalities disabled.
        def set_enabled(key: str, val: bool):
            t.setdefault(key, {})["enabled"] = val
        # Face always on.
        set_enabled("face", True)
        set_enabled("optical_flow", level not in ("face_only",))
        set_enabled("head", level not in ("face_only",))
        pose_on = level not in ("face_only", "face_optical_flow")
        set_enabled("pose", pose_on)
        set_enabled("gesture", pose_on)
        audio_on = level not in ("face_only", "face_optical_flow", "face_optical_flow_pose")
        set_enabled("audio", audio_on)
        set_enabled("speech", audio_on)
        dialogue_on = audio_on and level not in ("face_only", "face_optical_flow",
                                                 "face_optical_flow_pose", "face_optical_flow_pose_audio")
        set_enabled("dialogue", dialogue_on)
        set_enabled("interaction", dialogue_on)
        if level in ("face_only", "face_optical_flow", "face_optical_flow_pose"):
            cfg.setdefault("optical_flow", {})["enabled"] = level != "face_only"
            cfg.setdefault("pose", {})["enabled"] = pose_on
            cfg.setdefault("hands", {})["enabled"] = pose_on
            cfg.setdefault("audio", {})["enabled"] = audio_on
        elif level == "face_optical_flow_pose_audio":
            cfg.setdefault("optical_flow", {})["enabled"] = True
            cfg.setdefault("pose", {})["enabled"] = True
            cfg.setdefault("hands", {})["enabled"] = True
            cfg.setdefault("audio", {})["enabled"] = True
        else:
            cfg.setdefault("optical_flow", {})["enabled"] = True
            cfg.setdefault("pose", {})["enabled"] = True
            cfg.setdefault("hands", {})["enabled"] = True
            cfg.setdefault("audio", {})["enabled"] = True
        reasoning = cfg.setdefault("reasoning", {})
        reasoning["local_llm_enabled"] = level == "plus_local_llm"
        reasoning["local_vlm_enabled"] = False
        reasoning["codex_review_enabled"] = level == "plus_codex_review"
        out.append((level, cfg))
    return out
