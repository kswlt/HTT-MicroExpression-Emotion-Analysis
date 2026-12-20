"""Evidence-aware clustering: preserve every AtomicEvent boundary, no fixed-3s-only merge."""
from __future__ import annotations

from typing import Any

import numpy as np

from ...core.schemas import AtomicEvent, EventCluster, TimeRange

_DEFAULT_GAP_SEC = 1.2
_DIALOGUE_GAP_SEC = 3.0
_MAX_CLUSTER_SPAN_SEC = 8.0


def _end(ev: AtomicEvent) -> float:
    if ev.offset_sec is not None:
        return ev.offset_sec
    if ev.apex_sec is not None:
        return ev.apex_sec
    return ev.onset_sec


def _build_macro_index(rows: list[dict[str, Any]]) -> tuple[list[str], list[tuple[float, str, int, list[float]]]]:
    keys = sorted({str(k) for r in rows for k in r.keys()
                   if str(k).startswith("raw_macro_") and str(k).endswith("_prob")})
    if not keys:
        return [], []
    index = []
    for r in rows:
        vals = []
        any_val = False
        for k in keys:
            v = r.get(k)
            if v is None:
                vals.append(float("nan"))
                continue
            try:
                f = float(v)
                if np.isfinite(f):
                    any_val = True
                vals.append(f)
            except (TypeError, ValueError):
                vals.append(float("nan"))
        if not any_val:
            continue
        fv = r.get("raw_face_valid")
        fv_i = 1 if fv is not None and bool(fv) else 0
        index.append((float(r.get("pts_sec", 0.0)), str(r.get("person_id", "unknown")), fv_i, vals))
    index.sort(key=lambda x: x[0])
    return keys, index


def _median_filtered(vals: list[float]) -> float:
    return float(np.median(np.asarray(vals, dtype=float)))


def _macro_probs_for_cluster(rows: list[dict[str, Any]], start: float, end: float,
                             person_ids: set[str],
                             macro_index: tuple[list[str], list[tuple[float, str, int, list[float]]]] | None = None) -> dict[str, Any]:
    if macro_index is None:
        macro_index = _build_macro_index(rows)
    keys, index = macro_index
    if not keys or not index:
        return {}
    # Binary search on sorted PTS index.
    import bisect
    times = [x[0] for x in index]
    lo = bisect.bisect_left(times, start)
    hi = bisect.bisect_right(times, end)
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for t, pid, fv_i, row_vals in index[lo:hi]:
        if person_ids and pid not in person_ids and pid != "unknown":
            continue
        if fv_i == 0:
            continue
        for k, v in zip(keys, row_vals):
            if np.isfinite(v):
                vals[k].append(v)
    dist = {}
    for k, v in vals.items():
        if v:
            cls = k[len("raw_macro_"):-len("_prob")]
            dist[cls] = _median_filtered(v)
    if not dist:
        return {}
    total = sum(dist.values())
    if total > 0:
        dist = {k: v / total for k, v in dist.items()}
    top = max(dist, key=dist.get)
    return {"top1": top, "top1_prob": round(dist[top], 4),
            "distribution": {k: round(v, 4) for k, v in dist.items()},
            "method": "window_median_face_valid"}


def compute_mismatch(rows: list[dict[str, Any]], cluster_events: list[AtomicEvent],
                     macro_ctx: dict[str, Any] | None = None,
                     macro_index: tuple[list[str], list[tuple[float, str, int, list[float]]]] | None = None) -> bool:
    if not macro_ctx:
        start = min(e.onset_sec for e in cluster_events)
        end = max(_end(e) for e in cluster_events)
        pids = {e.person_id for e in cluster_events if e.person_id not in ("unknown", "interaction")}
        macro_ctx = _macro_probs_for_cluster(rows, start, end, pids, macro_index=macro_index)
    if not macro_ctx:
        return False
    top = macro_ctx.get("top1")
    prob = macro_ctx.get("top1_prob") or 0.0
    if top not in ("neutral", "happiness") or prob < 0.40:
        return False
    micro_types = {"face_browDown", "face_press", "face_frown", "face_stretch", "face_squint"}
    return any(e.event_type in micro_types for e in cluster_events)


def build_event_clusters(atomic_events: list[AtomicEvent], rows: list[dict[str, Any]],
                         cfg: dict[str, Any]) -> tuple[list[EventCluster], dict[str, str]]:
    if not atomic_events:
        return [], {}
    ccfg = cfg.get("stage2", {}).get("clusters", {})
    gap_sec = float(ccfg.get("max_gap_sec", _DEFAULT_GAP_SEC))
    dialogue_gap = float(ccfg.get("dialogue_gap_sec", _DIALOGUE_GAP_SEC))
    max_span = float(ccfg.get("max_span_sec", _MAX_CLUSTER_SPAN_SEC))
    ordered = sorted(atomic_events, key=lambda e: (e.onset_sec, _end(e), e.event_id))
    macro_index = _build_macro_index(rows)
    groups: list[list[AtomicEvent]] = []

    def can_join(grp: list[AtomicEvent], ev: AtomicEvent) -> bool:
        g_start = min(x.onset_sec for x in grp)
        g_end = max(_end(x) for x in grp)
        new_start = min(g_start, ev.onset_sec)
        new_end = max(g_end, _end(ev))
        if new_end - new_start > max_span:
            return False
        # Explicit interaction links may always join if referenced.
        linked = set()
        for x in grp:
            linked.update(x.features.get("event_ids", []) or [])
            if x.features.get("question_event_id"):
                linked.add(x.features["question_event_id"])
            if x.features.get("response_event_id"):
                linked.add(x.features["response_event_id"])
        if ev.event_id in linked:
            return True
        gap = max(0.0, max(ev.onset_sec, g_start) - min(_end(ev), g_end))
        overlap = max(0.0, min(_end(ev), g_end) - max(ev.onset_sec, g_start))
        if overlap > 0:
            # Merge overlapping events on same person, or cross-modal on any person.
            if any(x.person_id == ev.person_id for x in grp):
                return True
            return any(x.modality != ev.modality for x in grp)
        # Non-overlapping: require proximity AND (same person OR cross-modal evidence link).
        cutoff = dialogue_gap if ("dialogue" in (ev.modality, *(x.modality for x in grp))) else gap_sec
        if gap <= cutoff:
            same_person = any(x.person_id == ev.person_id and x.person_id not in ("unknown", "interaction") for x in grp)
            cross_modal = any(x.modality != ev.modality for x in grp)
            # Avoid merging unrelated global audio events into every person cluster purely by time.
            if ev.modality in ("audio", "speech") and ev.person_id == "unknown":
                return any(x.modality in ("audio", "speech", "dialogue") for x in grp)
            if ev.modality == "dialogue":
                return same_person or cross_modal
            if same_person:
                return True
            if cross_modal and ev.modality not in ("audio", "speech"):
                # Cross-modal same-shot proximity is a candidate only if within short gap.
                return gap <= min(gap_sec, 1.0)
        return False

    for ev in ordered:
        placed = False
        # Prefer most recent compatible group.
        for grp in reversed(groups):
            if can_join(grp, ev):
                grp.append(ev)
                placed = True
                break
        if not placed:
            groups.append([ev])

    clusters: list[EventCluster] = []
    event_to_cluster: dict[str, str] = {}
    for idx, grp in enumerate(groups, 1):
        grp.sort(key=lambda e: (e.onset_sec, e.event_id))
        start = min(e.onset_sec for e in grp)
        end = max(_end(e) for e in grp)
        person_ids = sorted({e.person_id for e in grp if e.person_id not in ("unknown", "interaction")})
        macro_ctx = _macro_probs_for_cluster(rows, start, end, set(person_ids), macro_index=macro_index)
        mismatch = compute_mismatch(rows, grp, macro_ctx, macro_index=macro_index)
        modalities = sorted({e.modality for e in grp})
        qs = [e.quality_score for e in grp if e.quality_score is not None]
        cand_scores = [float((e.features or {}).get("candidate_score", 0.0) or 0.0) for e in grp]
        score = ((sum(qs) / len(qs) if qs else 0.5) + 0.08 * len(modalities)
                 + (0.25 if mismatch else 0.0) + 0.10 * max(cand_scores or [0.0]))
        cid = f"cluster_{idx:04d}"
        summary = "; ".join(f"{e.person_id}:{e.event_type}" for e in grp[:6])
        if len(grp) > 6:
            summary += f" +{len(grp) - 6} more"
        cluster = EventCluster(
            cluster_id=cid,
            atomic_event_ids=[e.event_id for e in grp],
            time_range=TimeRange(round(start, 6), round(end, 6)).validate(),
            person_ids=person_ids,
            shot_ids=sorted({e.shot_id for e in grp}),
            summary=summary,
            score=round(float(score), 4),
            mismatch_flag=bool(mismatch),
            evidence_pack_id=f"pack_{idx:04d}",
            metadata={
                "clustering_policy": "proximity_plus_evidence_graph_not_fixed_3s_only",
                "max_gap_sec": gap_sec,
                "dialogue_gap_sec": dialogue_gap,
                "max_span_sec": max_span,
                "modalities": modalities,
                "macro_context_hsemotion": macro_ctx,
                "atomic_boundaries_preserved": True,
                "no_causal_claims": True,
            },
        ).validate()
        clusters.append(cluster)
        for e in grp:
            event_to_cluster[e.event_id] = cid
    return clusters, event_to_cluster
