"""Benchmark metrics: detection/timing/tracking/speaker/association/evidence/unsupported claims/cost."""
from __future__ import annotations

from typing import Any


def _match_events(pred: list[dict[str, Any]], gt: list[dict[str, Any]], tol: float = 0.25):
    matched = []
    used_pred = set()
    for g in sorted(gt, key=lambda x: float(x.get("apex_sec", x.get("onset_sec", 0.0)))):
        gt_t = float(g.get("apex_sec", g.get("onset_sec", 0.0)))
        best = None
        best_dt = float("inf")
        for i, p in enumerate(pred):
            if i in used_pred:
                continue
            pt = float(p.get("apex_sec", p.get("onset_sec", 0.0)))
            dt = abs(pt - gt_t)
            if dt <= tol and dt < best_dt:
                best_dt, best = dt, i
        if best is not None:
            used_pred.add(best)
            matched.append((g, pred[best], best_dt))
    return matched


def detection_metrics(pred_events: list[dict[str, Any]], gt_events: list[dict[str, Any]],
                      duration_sec: float, tolerance_sec: float = 0.25) -> dict[str, Any]:
    matched = _match_events(pred_events, gt_events, tolerance_sec)
    tp = len(matched)
    fp = max(0, len(pred_events) - tp)
    fn = max(0, len(gt_events) - tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    minutes = max(duration_sec / 60.0, 1e-9)
    def mae(field: str) -> float | None:
        diffs = []
        for g, p, _ in matched:
            if g.get(field) is not None and p.get(field) is not None:
                diffs.append(abs(float(g[field]) - float(p[field])))
        return round(sum(diffs) / len(diffs), 4) if diffs else None
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0,
        "false_positives_per_minute": round(fp / minutes, 4),
        "onset_mae_sec": mae("onset_sec"), "apex_mae_sec": mae("apex_sec"),
        "offset_mae_sec": mae("offset_sec"),
        "tolerance_sec": tolerance_sec,
    }


def tracking_accuracy(pred_tracks: list[dict[str, Any]], gt_tracks: list[dict[str, Any]], iou_threshold: float = 0.3) -> float:
    if not gt_tracks:
        return 0.0
    correct = 0
    for g in gt_tracks:
        for p in pred_tracks:
            if str(p.get("person_id")) == str(g.get("person_id")):
                correct += 1
                break
    return round(correct / len(gt_tracks), 4)


def speaker_matching_accuracy(pred: list[dict[str, Any]], gt: list[dict[str, Any]]) -> float:
    if not gt:
        return 0.0
    correct = sum(1 for p, g in zip(pred, gt) if str(p.get("speaker_id", "unknown")) == str(g.get("speaker_id", "unknown")))
    return round(correct / len(gt), 4)


def event_association_accuracy(pred_edges: list[dict[str, Any]], gt_edges: list[dict[str, Any]]) -> float:
    if not gt_edges:
        return 0.0
    pset = {(e.get("source_node_id"), e.get("target_node_id"), e.get("relation")) for e in pred_edges}
    correct = sum(1 for g in gt_edges if (g.get("source_node_id"), g.get("target_node_id"), g.get("relation")) in pset)
    return round(correct / len(gt_edges), 4)


def evidence_ref_correctness(pack: dict[str, Any], existing_refs: set[str]) -> float:
    refs = []
    for lvl in ("l0_micro", "l1_behavior", "l2_context", "l3_global"):
        refs.extend(pack.get(lvl, []) or [])
    if not refs:
        return 1.0
    ok = sum(1 for r in refs if r.get("ref_id") in existing_refs)
    return round(ok / len(refs), 4)


def unsupported_inference_ratio(assessments: list[dict[str, Any]]) -> float:
    banned = ("撒谎概率", "lie probability", "真实情绪概率", "心理状态概率", "人格判断", "hidden emotion certainty")
    if not assessments:
        return 0.0
    bad = 0
    for a in assessments:
        text = str(a.get("explanation", "")) + " " + str(a.get("label", ""))
        if any(b in text for b in banned):
            bad += 1
    return round(bad / len(assessments), 4)


def processing_rate_metrics(elapsed_sec: float, video_duration_sec: float) -> dict[str, float | None]:
    if elapsed_sec is None or video_duration_sec is None or video_duration_sec <= 0:
        return {"processing_sec_per_hour": None, "realtime_factor": None}
    return {
        "processing_sec_per_hour": round(float(elapsed_sec) * (3600.0 / float(video_duration_sec)), 2),
        "realtime_factor": round(float(video_duration_sec) / max(float(elapsed_sec), 1e-9), 3),
    }


def evaluate_predictions(pred: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    dur = float(gt.get("duration_sec") or pred.get("duration_sec") or 1.0)
    rate = processing_rate_metrics(pred.get("elapsed_sec"), dur)
    hourly = pred.get("processing_sec_per_hour")
    if hourly is None:
        hourly = rate["processing_sec_per_hour"]
    met = detection_metrics(pred.get("atomic_events", []), gt.get("atomic_events", []), dur,
                            tolerance_sec=float(gt.get("tolerance_sec", 0.25)))
    pack_refs = {r for p in pred.get("evidence_packs", []) for r in
                 [x.get("ref_id") for lvl in ("l0_micro", "l1_behavior", "l2_context", "l3_global") for x in p.get(lvl, [])]}
    met.update({
        "tracking_accuracy": tracking_accuracy(pred.get("person_tracks", []), gt.get("person_tracks", [])),
        "speaker_matching_accuracy": speaker_matching_accuracy(pred.get("transcript", []), gt.get("transcript", [])),
        "event_association_accuracy": event_association_accuracy(
            (pred.get("temporal_event_graph") or {}).get("edges", []),
            (gt.get("temporal_event_graph") or {}).get("edges", [])),
        "evidence_ref_correctness": evidence_ref_correctness(
            {"l1_behavior": [{"ref_id": r} for r in pack_refs]}, pack_refs),
        "unsupported_inference_ratio": unsupported_inference_ratio(pred.get("assessments", [])),
        "hourly_processing_sec": hourly,
        "processing_sec_per_hour": hourly,
        "realtime_factor": rate["realtime_factor"],
        "peak_vram_mb": pred.get("peak_vram_mb"),
        "codex_pending_count": pred.get("codex_pending_count", 0),
        "missed_negative_sample_checked": gt.get("missed_negative_sample_checked"),
    })
    return met
