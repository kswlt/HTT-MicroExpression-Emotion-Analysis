"""Optional local VLM visual review over keyframes (localhost OpenAI-compatible server)."""
from __future__ import annotations

import base64
import json
import mimetypes
import urllib.request
from pathlib import Path
from typing import Any

from ...core.interfaces.reasoner import Reasoner
from ...core.schemas import ReasonerInput, ReasonerOutput, ReviewStatus
from .common import LOCAL_OUTPUT_INSTRUCTIONS, input_to_json, is_local_url, parse_local_output

_VISUAL_INSTRUCTIONS = """你是本地视觉复核模块，只分析与证据引用对应的关键帧图像。
先独立描述可见动作，再对照本地触发器结果；不得把视觉模型作为微表情检测唯一依据。
不推断真实情绪、撒谎、人格或心理状态，仅输出规定 JSON Schema。
"""


class LocalVLMReasoner(Reasoner):
    name = "local_vlm"
    level = "local_vlm"

    def __init__(self, cfg: dict[str, Any], v2_root: str | Path | None = None):
        self.cfg = cfg
        self.v2_root = Path(v2_root) if v2_root else None
        r = cfg.get("reasoning", {}).get("local_vlm", {})
        self.enabled = bool(cfg.get("reasoning", {}).get("local_vlm_enabled", False))
        self.backend = r.get("backend", "openai_compatible_local")
        self.api_base = r.get("api_base", "http://127.0.0.1:8080")
        self.model_name = r.get("model_name") or r.get("model_path") or "local-vlm"
        self.max_frames = int(r.get("max_frames_per_event", 8))
        self.max_tokens = int(r.get("max_output_tokens", 1200))
        self.temperature = float(r.get("temperature", 0.0))
        self.available = False
        self.availability_reason = None
        if not self.enabled:
            self.availability_reason = "disabled"
            return
        if not is_local_url(self.api_base):
            self.availability_reason = f"non_local_api_base_rejected:{self.api_base}"
            return
        if self.backend not in ("openai_compatible_local", "llama_cpp_server"):
            self.availability_reason = f"unsupported_local_vlm_backend:{self.backend}"
            return
        self.available = True

    def _image_refs(self, payload: ReasonerInput) -> list[Path]:
        paths = []
        for ref in payload.evidence_pack.l0_micro:
            if ref.kind != "image":
                continue
            p = Path(ref.uri)
            if not p.is_absolute() and self.v2_root is not None:
                p = self.v2_root / p
            if p.is_file():
                paths.append(p)
            if len(paths) >= self.max_frames:
                break
        return paths

    def reason(self, payload: ReasonerInput) -> ReasonerOutput:
        if not self.available:
            raise RuntimeError(f"local VLM unavailable: {self.availability_reason}")
        payload.validate()
        images = self._image_refs(payload)
        if not images:
            raise RuntimeError("no local L0 keyframes available for VLM review")
        content: list[dict[str, Any]] = [
            {"type": "text", "text": _VISUAL_INSTRUCTIONS + "\n" + LOCAL_OUTPUT_INSTRUCTIONS +
             "\n事件与证据：\n" + json.dumps(input_to_json(payload), ensure_ascii=False, indent=1)}
        ]
        for p in images:
            mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "low"}})
        url = self.api_base.rstrip("/") + "/v1/chat/completions"
        body = {"model": self.model_name,
                "messages": [{"role": "user", "content": content}],
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        out = parse_local_output(text, payload, self.name, ReviewStatus.LOCAL_VLM_REVIEWED)
        out.metadata["keyframes"] = [str(p) for p in images]
        return out
