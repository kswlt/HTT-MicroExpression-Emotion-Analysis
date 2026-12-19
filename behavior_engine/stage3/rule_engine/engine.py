"""Level 0 default rule engine: quality/artifact/interference/consistency/baseline/time rules."""
from __future__ import annotations

from typing import Any

from ...core.interfaces.reasoner import Reasoner
from ...core.schemas import (Assessment, CounterEvidence, EdgeRelation, EventStatus, EvidenceQuality,
                             Observation, ReasonerInput, ReasonerOutput, ReviewStatus)

_LOWER_FACE_TYPES = {"face_smile", "face_press", "face_jaw", "face_frown", "face_stretch"}
_EXPECTED_MODALITIES = ["face_motion", "optical_flow", "head_motion", "body_pose", "gesture",
                        "audio", "speech", "dialogue"]


class RuleEngineReasoner(Reasoner):
    name = "rule_engine.v1"
    level = "rule"

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        r = cfg.get("reasoning", {}).get("rules", {})
        self.quality_min = float(r.get("quality_min", 0.25))
        self.min_baseline_reliability = float(r.get("min_baseline_reliability", 0.25))

    def reason(self, payload: ReasonerInput) -> ReasonerOutput:
        payload.validate()
        cluster = payload.cluster
        events = payload.atomic_events
        pack = payload.evidence_pack
        graph = payload.temporal_graph
        context = payload.context_bundle
        data_version = payload.data_version or {}
        evidence_ids = [r.ref_id for r in pack.all_refs()]

        observations: list[Observation] = []
        counter: list[CounterEvidence] = []
        warnings: list[str] = []
        support_modalities: set[str] = set()
        conflicts: list[str] = []
        artifact_reasons: list[str] = []

        for ev in events:
            f = ev.features or {}
            ts = [t for t in (ev.onset_sec, ev.apex_sec, ev.offset_sec) if t is not None]
            obs_text = [f"{ev.person_id} {ev.modality}/{ev.event_type}",
                        f"onset={ev.onset_sec:.3f}s"]
            if ev.apex_sec is not None:
                obs_text.append(f"apex={ev.apex_sec:.3f}s")
            if ev.offset_sec is not None:
                obs_text.append(f"offset={ev.offset_sec:.3f}s")
            if f.get("delta_peak_abs") is not None:
                obs_text.append(f"delta_peak_abs={f.get('delta_peak_abs')}")
            if f.get("velocity_peak_abs") is not None:
                obs_text.append(f"velocity_peak_abs={f.get('velocity_peak_abs')}")
            if f.get("duration_ms") is not None:
                obs_text.append(f"duration_ms={f.get('duration_ms')}")
            obs_text.append(f"complete_shape={ev.complete_shape}")
            observations.append(Observation(
                text="; ".join(obs_text), evidence_refs=evidence_ids[:3], timestamps_sec=ts,
                metadata={"kind": "observed_feature", "atomic_event_id": ev.event_id,
                          "modality": ev.modality, "event_type": ev.event_type}))

        # Quality gate.
        low_quality = []
        for ev in events:
            if ev.quality_score is not None and ev.quality_score < self.quality_min:
                low_quality.append(ev.event_id)
            if (ev.features or {}).get("quality_low"):
                low_quality.append(ev.event_id)
        if low_quality:
            counter.append(CounterEvidence(
                description=f"low observation quality for events: {sorted(set(low_quality))}",
                evidence_refs=evidence_ids[:2], alternative_explanation="tracking/blur/profile artifact",
                metadata={"rule": "quality_gate"}))
            warnings.append("low_quality")
            artifact_reasons.append("low_quality")

        # Tracking / occlusion truncation.
        truncated = [e.event_id for e in events if e.truncated_by_occlusion]
        if truncated:
            counter.append(CounterEvidence(
                description=f"truncated/occluded event boundaries: {truncated}",
                evidence_refs=evidence_ids[:2],
                alternative_explanation="occlusion or shot boundary may explain incomplete shape",
                metadata={"rule": "truncation_check"}))
            warnings.append("truncated_by_occlusion")

        # Cut artifact: multi-shot cluster.
        if len(set(e.shot_id for e in events)) > 1:
            counter.append(CounterEvidence(
                description=f"cluster spans multiple shots: {cluster.shot_ids}",
                evidence_refs=evidence_ids[:2],
                alternative_explanation="shot cut / editing artifact; compare per-shot boundaries",
                metadata={"rule": "cut_artifact_check"}))
            warnings.append("cross_shot_cluster")
            conflicts.append("cross_shot")

        # Head motion interference.
        head_events = [e for e in events if e.modality == "head_motion"]
        face_flow_events = [e for e in events if e.modality in ("face_motion", "optical_flow")]
        if head_events and face_flow_events:
            counter.append(CounterEvidence(
                description="head motion co-occurs with facial/flow motion; rigid head movement may explain the local change",
                evidence_refs=evidence_ids[:3],
                alternative_explanation="head turn/tilt interference rather than local facial action",
                metadata={"rule": "head_motion_interference"}))
            warnings.append("head_motion_interference")
            conflicts.append("head_interference")

        # Speech movement interference.
        speech_events = [e for e in events if e.modality in ("speech", "audio", "dialogue")]
        for ev in events:
            if ev.event_type in _LOWER_FACE_TYPES and ev.speaking_during_event:
                counter.append(CounterEvidence(
                    description=f"{ev.event_type} occurs during speech; lower-face movement may be articulation",
                    evidence_refs=evidence_ids[:2],
                    alternative_explanation="speaking mouth movement / articulation",
                    metadata={"rule": "speech_interference", "event_id": ev.event_id}))
                warnings.append("speech_mouth_interference")
                conflicts.append("speech_interference")

        # Blink distinction.
        for ev in events:
            if ev.event_type == "face_blink":
                observations.append(Observation(
                    text=f"{ev.person_id} eye blink candidate during [{ev.onset_sec:.3f},{ev.offset_sec if ev.offset_sec is not None else ev.onset_sec:.3f}]s; ordinary blink is a common alternative",
                    evidence_refs=evidence_ids[:2],
                    timestamps_sec=[ev.onset_sec], metadata={"kind": "rule_note", "rule": "blink_check"}))

        # Multi-channel consistency.
        for e in events:
            if e.person_id not in ("unknown", "interaction"):
                support_modalities.add(e.modality)
        non_global = {m for m in support_modalities if m not in ("audio", "speech", "dialogue")}
        cross_modal_support = len(non_global) >= 2
        if cross_modal_support:
            observations.append(Observation(
                text=f"multi-channel consistency: {sorted(non_global)} co-occur for cluster {cluster.cluster_id}",
                evidence_refs=evidence_ids[:3], timestamps_sec=[cluster.time_range.start_sec],
                metadata={"kind": "consistency", "rule": "multi_channel_consistency"}))
        else:
            warnings.append("single_channel_only")

        # Baseline reliability and deviation.
        for ev in events:
            f = ev.features or {}
            rel = f.get("baseline_reliability")
            if rel is not None and float(rel) < self.min_baseline_reliability:
                counter.append(CounterEvidence(
                    description=f"baseline reliability low ({rel}) for {ev.event_id}",
                    evidence_refs=evidence_ids[:2],
                    alternative_explanation="insufficient personal baseline samples; absolute response may be unreliable",
                    metadata={"rule": "baseline_reliability"}))
                warnings.append("low_baseline_reliability")
            if f.get("baseline_median") is not None and f.get("delta_peak_abs") is not None:
                observations.append(Observation(
                    text=(f"{ev.event_id} deviation from baseline: delta_peak_abs={f.get('delta_peak_abs')}, "
                          f"baseline median={f.get('baseline_median')}, n={f.get('baseline_n')}, "
                          f"reliability={f.get('baseline_reliability')}"),
                    evidence_refs=evidence_ids[:2], timestamps_sec=[ev.onset_sec],
                    metadata={"kind": "baseline_comparison", "rule": "baseline_comparison"}))

        # Temporal graph relations (descriptive, never causal).
        relation_notes = []
        if graph is not None:
            cluster_node = f"cl:{cluster.cluster_id}"
            event_nodes = {f"ev:{e.event_id}" for e in events}
            for edge in graph.edges:
                if edge.source_node_id in event_nodes and edge.target_node_id in event_nodes:
                    relation_notes.append(f"{edge.source_node_id} {edge.relation} {edge.target_node_id}")
                elif edge.source_node_id in event_nodes and edge.relation == EdgeRelation.RESPONSE_CANDIDATE.value:
                    relation_notes.append(f"{edge.source_node_id} RESPONSE_CANDIDATE {edge.target_node_id} (candidate only)")
            if relation_notes:
                observations.append(Observation(
                    text="temporal graph relations: " + "; ".join(sorted(set(relation_notes))[:8]),
                    evidence_refs=evidence_ids[:2], timestamps_sec=[cluster.time_range.start_sec],
                    metadata={"kind": "temporal_relation", "no_causal_claims": True}))

        # Macro/micro mismatch assessment.
        macro_ctx = cluster.metadata.get("macro_context_hsemotion") or {}
        if cluster.mismatch_flag and macro_ctx:
            observations.append(Observation(
                text=(f"HSEmotion window context {macro_ctx.get('top1')} ({macro_ctx.get('top1_prob')}) "
                      f"shows contrast with local motion events"),
                evidence_refs=evidence_ids[:2], timestamps_sec=[cluster.time_range.start_sec],
                metadata={"kind": "macro_context", "role": "macro_context_only",
                          "note": "contrast is auxiliary, not a micro-expression label"}))

        # Evidence coverage.
        coverage = {
            "l0_micro": 1.0 if pack.l0_micro else 0.0,
            "l1_behavior": 1.0 if pack.l1_behavior else 0.0,
            "l2_context": 1.0 if pack.l2_context else 0.0,
            "l3_global": 1.0 if pack.l3_global else 0.0,
        }
        available_mods = set(data_version.get("available_modalities") or _EXPECTED_MODALITIES)
        missing_mods = sorted((available_mods & set(_EXPECTED_MODALITIES)) - support_modalities)
        qs = [e.quality_score for e in events if e.quality_score is not None]
        ev_quality_score = (sum(qs) / len(qs)) if qs else 0.5
        # Combined quality reflects observation quality and evidence coverage; not model confidence.
        combined = 0.55 * ev_quality_score + 0.45 * (sum(coverage.values()) / len(coverage))
        evidence_quality = EvidenceQuality(
            score=round(float(combined), 4), coverage=coverage,
            missing_modalities=missing_mods, warnings=sorted(set(warnings)),
            metadata={"quality_formula": "0.55*mean_event_quality + 0.45*evidence_level_coverage",
                      "model_self_confidence_not_used": True}).validate()

        detector_consistency = ("multi_channel_consistent" if cross_modal_support
                                else ("single_channel" if non_global else "global_only"))
        evidence_quality.metadata["detector_consistency"] = detector_consistency
        # Primary assessment decision.
        severe_artifact = ("low_quality" in artifact_reasons and not cross_modal_support)
        if severe_artifact:
            status = EventStatus.ARTIFACT.value
            label = "likely_artifact_low_quality"
            explanation = "Low observation quality without cross-modal support; treat as artifact candidate."
        elif "head_interference" in conflicts and len(non_global) <= 1:
            status = EventStatus.UNCERTAIN.value
            label = "head_motion_interference"
            explanation = "Head motion may account for the local change; cross-modal local face evidence is insufficient."
        elif "speech_interference" in conflicts and len(non_global) <= 1:
            status = EventStatus.UNCERTAIN.value
            label = "speech_mouth_interference"
            explanation = "Lower-face motion during speech may be articulation; not confirmed as a separate facial action."
        elif cross_modal_support and not conflicts:
            status = EventStatus.PROBABLE.value
            label = "probable_multi_channel_event"
            explanation = "Multiple independent channels show temporally aligned deviations with acceptable quality."
        elif cross_modal_support and conflicts:
            status = EventStatus.UNCERTAIN.value
            label = "uncertain_multi_channel_conflict"
            explanation = "Multiple channels deviate, but interference/conflict rules prevent a confident classification."
        else:
            status = EventStatus.UNCERTAIN.value
            label = "single_channel_candidate"
            explanation = "Single-channel candidate event; requires context or external review before confirmation."
        alternatives = [c.alternative_explanation for c in counter if c.alternative_explanation]
        if not alternatives:
            alternatives = ["natural movement / baseline variation"]
        assessment = Assessment(
            label=label, explanation=explanation, status=status,
            evidence_refs=evidence_ids[:4], alternative_explanations=sorted(set(alternatives)),
            confidence=None,
            metadata={"rule_engine": self.name, "cluster_id": cluster.cluster_id,
                      "macro_micro_mismatch": bool(cluster.mismatch_flag),
                      "modalities": sorted(support_modalities),
                      "detector_consistency": detector_consistency,
                      "no_psychological_inference": True}).validate()
        review_status = ReviewStatus.RULE_REVIEWED.value
        return ReasonerOutput(
            cluster_id=cluster.cluster_id, reasoner_id=self.name,
            observations=observations, assessments=[assessment], counter_evidence=counter,
            evidence_quality=evidence_quality, review_status=review_status,
            metadata={"rules_version": "2.0", "deterministic": True,
                      "context_available": context is not None,
                      "no_causal_claims": True}).validate()
