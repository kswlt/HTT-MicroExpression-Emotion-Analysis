"""Optional local text LLM reasoner (llama.cpp / Ollama / localhost OpenAI-compatible)."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from ...core.interfaces.reasoner import Reasoner
from ...core.schemas import ReasonerInput, ReasonerOutput, ReviewStatus
from .common import LOCAL_OUTPUT_INSTRUCTIONS, input_to_json, is_local_url, parse_local_output


class LocalLLMReasoner(Reasoner):
    name = "local_llm"
    level = "local_llm"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        r = cfg.get("reasoning", {}).get("local_llm", {})
        self.enabled = bool(cfg.get("reasoning", {}).get("local_llm_enabled", False))
        self.backend = r.get("backend", "llama_cpp")
        self.model_path = r.get("model_path") or r.get("model_name") or ""
        self.model_name = r.get("model_name") or r.get("model_path") or "local-model"
        self.api_base = r.get("api_base", "http://127.0.0.1:11434")
        self.max_tokens = int(r.get("max_output_tokens", 1200))
        self.temperature = float(r.get("temperature", 0.0))
        self.available = False
        self.availability_reason = None
        self._model = None
        if not self.enabled:
            self.availability_reason = "disabled"
            return
        if self.backend == "llama_cpp":
            if not self.model_path or not Path(self.model_path).is_file():
                self.availability_reason = f"local_model_missing:{self.model_path}"
                return
            try:
                import llama_cpp  # noqa: F401
                self.available = True
            except Exception as exc:
                self.availability_reason = f"llama_cpp_unavailable:{type(exc).__name__}"
        elif self.backend in ("ollama", "openai_compatible_local"):
            if not is_local_url(self.api_base):
                self.availability_reason = f"non_local_api_base_rejected:{self.api_base}"
                return
            self.available = True
        else:
            self.availability_reason = f"unknown_local_llm_backend:{self.backend}"

    def _generate(self, prompt: str) -> str:
        if self.backend == "llama_cpp":
            if self._model is None:
                from llama_cpp import Llama
                r = self.cfg.get("reasoning", {}).get("local_llm", {})
                self._model = Llama(model_path=self.model_path,
                                    n_ctx=int(r.get("n_ctx", 4096)),
                                    n_gpu_layers=int(r.get("n_gpu_layers", 0)),
                                    verbose=False)
            out = self._model.create_completion(prompt, max_tokens=self.max_tokens,
                                                temperature=self.temperature)
            return out["choices"][0]["text"]
        if self.backend == "ollama":
            url = self.api_base.rstrip("/") + "/api/generate"
            body = {"model": self.model_name, "prompt": prompt, "stream": False,
                    "format": "json", "options": {"temperature": self.temperature}}
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8")).get("response", "")
        url = self.api_base.rstrip("/") + "/v1/chat/completions"
        body = {"model": self.model_name,
                "messages": [{"role": "system", "content": LOCAL_OUTPUT_INSTRUCTIONS},
                             {"role": "user", "content": prompt}],
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def reason(self, payload: ReasonerInput) -> ReasonerOutput:
        if not self.available:
            raise RuntimeError(f"local LLM unavailable: {self.availability_reason}")
        payload.validate()
        prompt = LOCAL_OUTPUT_INSTRUCTIONS + "\n输入事件与证据：\n" + json.dumps(
            input_to_json(payload), ensure_ascii=False, indent=1)
        try:
            text = self._generate(prompt)
        finally:
            # Never keep large local models resident between events/stages (8GB VRAM constraint).
            if getattr(self, "_model", None) is not None:
                try:
                    self._model.close()
                except Exception:
                    pass
                self._model = None
        return parse_local_output(text, payload, self.name, ReviewStatus.LOCAL_LLM_REVIEWED)
