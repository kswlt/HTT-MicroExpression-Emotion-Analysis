"""Conservative person-level active-speaker heuristic using lip/mouth motion + global speech mask.

Only assigns a person-level speech mask when sufficient temporal correlation exists;
otherwise outputs unknown (None). This is an observable proxy, not speaker identification.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class ActiveSpeakerMatcher:
    def __init__(self, cfg: dict[str, Any]):
        a = cfg.get("audio", {}).get("active_speaker", {})
        self.enabled = bool(a.get("enabled", True))
        self.min_corr = float(a.get("min_corr", 0.25))
        self.min_frames = int(a.get("min_frames", 15))
        self.min_speech_frames = int(a.get("min_speech_frames", 5))
        self.min_margin = float(a.get("multi_person_min_margin", 0.12))

    @staticmethod
    def _mouth_open(row: dict[str, Any]) -> float | None:
        for key in ("raw_bs_jawOpen", "raw_bs_mouthClose", "raw_bs_mouthFunnel"):
            v = row.get(key)
            if v is not None:
                try:
                    f = float(v)
                    if np.isfinite(f):
                        return f
                except (TypeError, ValueError):
                    pass
        return None

    def assign(self, rows: list[dict[str, Any]], speech_mask: np.ndarray | None,
               fps: float) -> dict[str, Any]:
        result: dict[str, Any] = {
            "method": "lip_audio_correlation_heuristic",
            "status": "unknown",
            "reason": None,
            "assignments": {},
            "confidence": {},
            "per_person": {},
        }
        if not self.enabled:
            result["reason"] = "disabled"
            return result
        if speech_mask is None:
            result["reason"] = "no_global_speech_mask"
            return result
        if not rows:
            result["reason"] = "no_rows"
            return result
        mask = np.asarray(speech_mask, dtype=bool)
        by_person: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_person.setdefault(str(r.get("person_id", "unknown")), []).append(r)
        candidates: list[tuple[str, float, int]] = []
        per_person: dict[str, Any] = {}
        for pid, pr in sorted(by_person.items()):
            if pid == "unknown":
                continue
            pr = sorted(pr, key=lambda r: int(r.get("frame_index", 0)))
            frames, mouth, speech = [], [], []
            for r in pr:
                fi = int(r.get("frame_index", 0))
                if fi < 0 or fi >= len(mask):
                    continue
                mo = self._mouth_open(r)
                if mo is None:
                    continue
                frames.append(fi)
                mouth.append(mo)
                speech.append(1.0 if mask[fi] else 0.0)
            info = {"n": len(frames), "speech_frames": int(sum(speech)),
                    "corr": None, "status": "unknown"}
            if (len(frames) < self.min_frames or sum(speech) < self.min_speech_frames
                    or sum(speech) > len(frames) - self.min_speech_frames):
                info["reason"] = "insufficient_speech_contrast"
                per_person[pid] = info
                continue
            m = np.asarray(mouth, dtype=float)
            s = np.asarray(speech, dtype=float)
            if float(m.std()) < 1e-6 or float(s.std()) < 1e-6:
                info["reason"] = "constant_signal"
                per_person[pid] = info
                continue
            corr = float(np.corrcoef(m, s)[0, 1])
            if not np.isfinite(corr):
                info["reason"] = "nan_corr"
                per_person[pid] = info
                continue
            info["corr"] = round(corr, 4)
            if corr >= self.min_corr:
                info["status"] = "candidate"
                candidates.append((pid, corr, len(frames)))
            else:
                info["reason"] = f"corr_below_threshold:{corr:.3f}"
            per_person[pid] = info
        result["per_person"] = per_person
        if not candidates:
            result["reason"] = "no_person_above_correlation_threshold"
            return result
        candidates.sort(key=lambda x: -x[1])
        best_pid, best_corr, _ = candidates[0]
        if len(candidates) > 1 and (best_corr - candidates[1][1]) < self.min_margin:
            result["reason"] = "ambiguous_multi_person_margin"
            return result
        # Assign only the best-correlated visible person; other visible persons remain unknown.
        assignment = [None] * len(mask)
        for fi in range(len(mask)):
            assignment[fi] = bool(mask[fi])
        result["assignments"][best_pid] = assignment
        result["confidence"][best_pid] = round(best_corr, 4)
        per_person[best_pid]["status"] = "assigned"
        for pid, info in per_person.items():
            if pid != best_pid and info.get("status") == "candidate":
                info["status"] = "unknown_other_person"
                info["reason"] = "lower_corr_than_selected_person"
        result["status"] = "assigned"
        result["selected_person_id"] = best_pid
        result["reason"] = "lip_motion_correlates_with_global_speech_activity"
        return result
