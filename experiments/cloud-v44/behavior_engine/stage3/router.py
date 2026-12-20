"""ModelRouter: route by verifiable quality/coverage/consistency/conflicts, never self-confidence."""
from __future__ import annotations

from typing import Any

from ..core.schemas import EventStatus, ReasonerInput, ReasonerOutput


class ModelRouter:
    def __init__(self, cfg: dict[str, Any], local_llm: Any = None, local_vlm: Any = None):
        self.cfg = cfg
        r = cfg.get("reasoning", {})
        self.rules_enabled = bool(r.get("rules_enabled", True))
        self.local_llm = local_llm
        self.local_vlm = local_vlm
        self.codex_enabled = bool(r.get("codex_review_enabled", True))
        self.review = cfg.get("review", {})
        rc = r.get("router", {})
        self.quality_uncertain = float(rc.get("quality_uncertain_threshold", 0.45))
        self.quality_low = float(rc.get("quality_low_threshold", 0.25))

    def decide(self, payload: ReasonerInput, rule_output: ReasonerOutput) -> dict[str, Any]:
        a = rule_output.assessments[0] if rule_output.assessments else None
        status = a.status if a else EventStatus.UNCERTAIN.value
        eq = rule_output.evidence_quality
        score = eq.score if eq.score is not None else 0.0
        warnings = set(eq.warnings or [])
        conflicts = bool(rule_output.counter_evidence)
        modalities = sorted({e.modality for e in payload.atomic_events})
        non_global_mods = {m for m in modalities if m not in ("audio", "speech", "dialogue")}
        has_images = any(r.kind == "image" for r in payload.evidence_pack.l0_micro)
        has_dialogue = any(e.modality == "dialogue" for e in payload.atomic_events) or bool(
            payload.context_bundle and payload.context_bundle.dialogue_windows)
        reasons: list[str] = []

        if not self.rules_enabled:
            reasons.append("rules_disabled")
        if status in (EventStatus.ARTIFACT.value, EventStatus.REJECTED.value):
            reasons.append(f"rule_status={status}")
            return {"route": "rule", "reasons": reasons}
        if score < self.quality_low:
            reasons.append(f"evidence_quality_low={score:.3f}")
            if self.codex_enabled and self.review.get("export_conflicts", True):
                return {"route": "codex", "reasons": reasons + ["low_quality_requires_review"]}
            return {"route": "rule", "reasons": reasons}
        # Simple sufficient events stay with rules.
        if status == EventStatus.PROBABLE.value and not conflicts and len(non_global_mods) >= 2 and score >= self.quality_uncertain:
            reasons.append("sufficient_cross_modal_evidence_rule_only")
            return {"route": "rule", "reasons": reasons}
        needs_visual = status in (EventStatus.UNCERTAIN.value,) and has_images and conflicts
        needs_context = has_dialogue or (status == EventStatus.UNCERTAIN.value and not conflicts)
        # Conflicting / complex cross-modal events -> Codex review queue if enabled.
        severe_conflict = conflicts and (len(non_global_mods) >= 2 or score < self.quality_uncertain or
                                         "cross_shot_cluster" in warnings or "low_quality" in warnings)
        if severe_conflict and self.codex_enabled and self.review.get("export_conflicts", True):
            reasons.append("evidence_conflict_or_complex_requires_codex")
            return {"route": "codex", "reasons": reasons}
        if self.local_vlm is not None and getattr(self.local_vlm, "available", False) and needs_visual:
            reasons.append("visual_uncertainty_local_vlm")
            return {"route": "local_vlm", "reasons": reasons}
        if self.local_llm is not None and getattr(self.local_llm, "available", False) and needs_context:
            reasons.append("context_explanation_local_llm")
            return {"route": "local_llm", "reasons": reasons}
        if status == EventStatus.UNCERTAIN.value and self.codex_enabled and self.review.get("export_uncertain", True):
            reasons.append("uncertain_candidate_export_codex")
            return {"route": "codex", "reasons": reasons}
        if score < self.quality_uncertain and self.codex_enabled and self.review.get("export_conflicts", True):
            reasons.append(f"quality_below_uncertain_threshold={score:.3f}")
            return {"route": "codex", "reasons": reasons}
        reasons.append("default_rule_route")
        return {"route": "rule", "reasons": reasons}
