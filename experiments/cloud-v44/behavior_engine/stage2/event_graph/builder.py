"""Temporal event graph builder. Every edge carries time justification; no causal claims."""
from __future__ import annotations

from typing import Any

from ...core.schemas import (AtomicEvent, EdgeRelation, EventCluster, GraphEdge, GraphNode,
                             TemporalEventGraph)


def _end(e: AtomicEvent) -> float:
    return e.offset_sec if e.offset_sec is not None else (e.apex_sec if e.apex_sec is not None else e.onset_sec)


def build_event_graph(atomic_events: list[AtomicEvent], clusters: list[EventCluster],
                      graph_id: str = "temporal_event_graph") -> TemporalEventGraph:
    g = TemporalEventGraph(graph_id=graph_id, metadata={"no_causal_claims": True, "schema": "2.0"})
    ev_by_id = {e.event_id: e for e in atomic_events}
    cluster_by_event: dict[str, str] = {}
    for c in clusters:
        for aid in c.atomic_event_ids:
            cluster_by_event[aid] = c.cluster_id

    for e in atomic_events:
        g.add_node(GraphNode(
            node_id=f"ev:{e.event_id}", node_type="atomic_event", ref_id=e.event_id,
            start_sec=e.onset_sec, end_sec=_end(e),
            label=f"{e.person_id} · {e.modality} · {e.event_type}",
            metadata={"shot_id": e.shot_id, "complete_shape": e.complete_shape,
                      "truncated_by_occlusion": e.truncated_by_occlusion,
                      "quality_score": e.quality_score},
        ))
    for c in clusters:
        g.add_node(GraphNode(
            node_id=f"cl:{c.cluster_id}", node_type="event_cluster", ref_id=c.cluster_id,
            start_sec=c.time_range.start_sec, end_sec=c.time_range.end_sec,
            label=c.summary or c.cluster_id,
            metadata={"mismatch_flag": c.mismatch_flag, "person_ids": c.person_ids},
        ))
        for aid in c.atomic_event_ids:
            ev = ev_by_id.get(aid)
            if ev is None:
                continue
            g.add_edge(GraphEdge(
                edge_id=f"edge:{c.cluster_id}:{aid}:co",
                source_node_id=f"cl:{c.cluster_id}", target_node_id=f"ev:{aid}",
                relation=EdgeRelation.CO_OCCUR.value,
                evidence_refs=[r.ref_id for r in ev.evidence_refs],
                time_justification=(f"atomic {aid} [{ev.onset_sec:.3f},{_end(ev):.3f}]s "
                                    f"inside cluster [{c.time_range.start_sec:.3f},{c.time_range.end_sec:.3f}]s"),
            ))
            # Deviation-from-baseline edge only if trigger recorded valid baseline evidence.
            f = ev.features or {}
            if f.get("baseline_median") is not None and f.get("delta_peak_abs") is not None:
                g.add_edge(GraphEdge(
                    edge_id=f"edge:{c.cluster_id}:{aid}:deviation",
                    source_node_id=f"ev:{aid}", target_node_id=f"cl:{c.cluster_id}",
                    relation=EdgeRelation.DEVIATION_FROM_BASELINE.value,
                    time_justification=(f"apex {ev.apex_sec if ev.apex_sec is not None else ev.onset_sec:.3f}s "
                                        f"delta={f.get('delta_peak_abs')} vs baseline median={f.get('baseline_median')} "
                                        f"n={f.get('baseline_n')} reliability={f.get('baseline_reliability')}"),
                ))

    # Atomic pairwise temporal/same-person edges within clusters.
    for c in clusters:
        evs = [ev_by_id[i] for i in c.atomic_event_ids if i in ev_by_id]
        for i in range(len(evs)):
            for j in range(i + 1, len(evs)):
                a, b = evs[i], evs[j]
                a_end, b_end = _end(a), _end(b)
                overlap = max(0.0, min(a_end, b_end) - max(a.onset_sec, b.onset_sec))
                if overlap > 0:
                    rel = EdgeRelation.OVERLAP.value
                    just = f"overlap={overlap:.3f}s between {a.event_id} and {b.event_id}"
                elif a_end <= b.onset_sec:
                    rel = EdgeRelation.BEFORE.value
                    just = f"{a.event_id} ends {a_end:.3f}s <= {b.event_id} onset {b.onset_sec:.3f}s"
                else:
                    rel = EdgeRelation.AFTER.value
                    just = f"{a.event_id} starts {a.onset_sec:.3f}s >= {b.event_id} end {b_end:.3f}s"
                g.add_edge(GraphEdge(
                    edge_id=f"edge:{a.event_id}:{b.event_id}:{rel}", source_node_id=f"ev:{a.event_id}",
                    target_node_id=f"ev:{b.event_id}", relation=rel,
                    time_justification=just))
                if a.person_id == b.person_id and a.person_id not in ("unknown", "interaction"):
                    g.add_edge(GraphEdge(
                        edge_id=f"edge:{a.event_id}:{b.event_id}:same_person",
                        source_node_id=f"ev:{a.event_id}", target_node_id=f"ev:{b.event_id}",
                        relation=EdgeRelation.SAME_PERSON.value,
                        time_justification=f"same person_id={a.person_id}",
                    ))

    # Explicit interaction response candidate edges (still temporal candidates only).
    for e in atomic_events:
        f = e.features or {}
        if f.get("question_event_id") and f.get("response_event_id"):
            q = ev_by_id.get(f["question_event_id"])
            r = ev_by_id.get(f["response_event_id"])
            if q and r:
                g.add_edge(GraphEdge(
                    edge_id=f"edge:response:{q.event_id}:{r.event_id}",
                    source_node_id=f"ev:{q.event_id}", target_node_id=f"ev:{r.event_id}",
                    relation=EdgeRelation.RESPONSE_CANDIDATE.value,
                    evidence_refs=[e.event_id],
                    time_justification=(f"{r.event_id} onset {r.onset_sec:.3f}s follows "
                                        f"{q.event_id} end {_end(q):.3f}s by delay={f.get('delay_sec')}s; candidate only"),
                ))

    # Cluster-level chronological chain (BEFORE/AFTER) without claiming causation.
    clusters_sorted = sorted(clusters, key=lambda c: (c.time_range.start_sec, c.time_range.end_sec))
    for a, b in zip(clusters_sorted, clusters_sorted[1:]):
        if a.time_range.end_sec <= b.time_range.start_sec:
            g.add_edge(GraphEdge(
                edge_id=f"edge:{a.cluster_id}:{b.cluster_id}:before",
                source_node_id=f"cl:{a.cluster_id}", target_node_id=f"cl:{b.cluster_id}",
                relation=EdgeRelation.BEFORE.value,
                time_justification=f"cluster {a.cluster_id} ends {a.time_range.end_sec:.3f}s <= {b.cluster_id} start {b.time_range.start_sec:.3f}s",
            ))
        elif max(a.time_range.start_sec, b.time_range.start_sec) < min(a.time_range.end_sec, b.time_range.end_sec):
            g.add_edge(GraphEdge(
                edge_id=f"edge:{a.cluster_id}:{b.cluster_id}:overlap",
                source_node_id=f"cl:{a.cluster_id}", target_node_id=f"cl:{b.cluster_id}",
                relation=EdgeRelation.OVERLAP.value,
                time_justification="cluster time ranges overlap",
            ))
    return g.validate()
