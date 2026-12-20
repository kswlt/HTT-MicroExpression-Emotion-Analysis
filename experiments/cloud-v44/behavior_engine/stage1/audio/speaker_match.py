"""Optional offline speaker diarization adapter (pyannote local model only); never guesses identity."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


class SpeakerAssigner:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.available = False
        self.reason = None
        a = cfg.get("audio", {})
        if not a.get("speaker_diarization", True):
            self.reason = "disabled"
            return
        if importlib.util.find_spec("pyannote") is None:
            self.reason = "pyannote_not_installed"
            return
        model_path = a.get("diarization_model_path")
        if not model_path or not Path(model_path).exists():
            self.reason = "local_diarization_model_path_not_configured"
            return
        self.model_path = str(model_path)
        self.available = True

    def diarize(self, media_path: str) -> dict[str, Any]:
        """Return diarization segments; person-level mapping stays unknown unless verified."""
        if not self.available:
            return {"available": False, "reason": self.reason, "segments": [],
                    "person_speech_assignments": "unknown"}
        try:
            from pyannote.audio import Pipeline
            pipeline = Pipeline.from_pretrained(self.model_path)
            if pipeline is None:
                return {"available": False, "reason": "pipeline_load_returned_none", "segments": [],
                        "person_speech_assignments": "unknown"}
            ann = pipeline(media_path)
            segments = []
            for turn, _, speaker in ann.itertracks(yield_label=True):
                segments.append({"start_sec": round(float(turn.start), 4),
                                 "end_sec": round(float(turn.end), 4), "speaker": str(speaker)})
            return {"available": True, "backend": "pyannote", "segments": segments,
                    "person_speech_assignments": "unknown_no_verified_face_voice_mapping"}
        except Exception as exc:
            return {"available": False, "reason": f"pyannote_error:{type(exc).__name__}:{exc}",
                    "segments": [], "person_speech_assignments": "unknown"}
