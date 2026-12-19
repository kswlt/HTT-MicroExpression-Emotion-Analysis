"""Bridge existing four-stage outputs (outputs/<video>/{stage1,events,astra_results})
into V2 AtomicEvent / EventCluster / EvidencePack / TemporalEventGraph protocol.

The legacy pipeline is not modified; V2 persists protocol artifacts under
outputs/<video>/v2/protocol/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..core.io import read_json, write_json, write_jsonl
from ..core.schemas import (AtomicEvent, ContextBundle, DataVersion, EdgeRelation, EventCluster,
                            EvidencePack, EvidenceRef, GraphEdge, GraphNode, TemporalEventGraph,
                            TimeRange, utc_now)

_SPIKE_MODALITY = {"upper": "face_motion", "lower": "face_motion"}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ref(ref_id: str, kind: str, path: Path, base: Path, time_range: TimeRange | None = None) -> EvidenceRef:
    try:
        uri = path.resolve().relative_to(base.resolve()).as_posix()
    except Exception:
        uri = str(path.resolve())
    return EvidenceRef(ref_id=ref_id, kind=kind, uri=uri, time_range=time_range,
                       checksum=_sha256(path)).validate()


def _peak_to_atomic(event: dict[str, Any], peak: dict[str, Any], idx: int,
                    k: int, base: Path, clip_tr: TimeRange) -> AtomicEvent:
    ev_idx = int(event.get("index", idx))
    event_id = f"at_{ev_idx:03d}_{k:02d}"
    files = event.get("files") or {}
    metric = str(peak.get("metric", "unknown"))
    region = str(peak.get("region", "face_motion"))
    onset = float(peak.get("onset_time_sec", event.get("apex_time_sec", 0.0)))
    apex = float(peak.get("apex_time_sec", onset))
    offset = float(peak.get("offset_time_sec", apex))
    if offset < onset:
        offset = onset
    if apex < onset:
        apex = onset
    if apex > offset:
        offset = apex
    ev_refs = []
    if files.get("oao_strip"):
        p = base / files["oao_strip"]
        if p.is_file():
            ev_refs.append(_ref(f"{event_id}_oao", "image", p, base, TimeRange(onset, offset)))
    if files.get("clip"):
        p = base / files["clip"]
        if p.is_file():
            ev_refs.append(_ref(f"{event_id}_clip", "video", p, base, clip_tr))
    return AtomicEvent(
        event_id=event_id,
        person_id="unknown",
        shot_id=int(event.get("shot_id", 0)),
        modality=_SPIKE_MODALITY.get(region, "face_motion"),
        event_type=metric,
        onset_sec=onset,
        apex_sec=apex,
        offset_sec=offset,
        onset_frame=None,
        detector_id="legacy_v6.delta_vel_oao.v1",
        complete_shape=True,  # legacy v6 trigger required complete OAO spikes
        multi_peak=False,
        truncated_by_occlusion=False,
        speaking_during_event=peak.get("is_speaking_at_apex"),
        feature_refs=["stage1/frame_metrics.csv"],
        quality_score=event.get("face_quality_score"),
        evidence_refs=ev_refs,
        features={
            "region": region,
            "direction": peak.get("direction"),
            "duration_ms": peak.get("duration_ms"),
            "delta_peak": peak.get("delta_peak"),
            "velocity_peak": peak.get("velocity_peak"),
            "is_after_speech_pause": peak.get("is_after_speech_pause"),
            "speech_weight": peak.get("speech_weight"),
            "base_score": peak.get("base_score"),
        },
        metadata={"importer": "legacy_v6", "legacy_event_id": event.get("event_id")},
    ).validate()


def import_v6_outputs(legacy_dir: str | Path, dest_dir: str | Path | None = None) -> dict[str, Any]:
    base = Path(legacy_dir).resolve()
    if not (base / "stage1").is_dir() or not (base / "events").is_dir():
        raise FileNotFoundError(f"legacy v6 outputs missing under {base}")
    dest = Path(dest_dir).resolve() if dest_dir else (base / "v2" / "protocol")
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = base / "stage1" / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    source_path = manifest.get("source_path")
    source_sha = manifest.get("source_sha256") or (
        _sha256(Path(source_path)) if source_path and Path(source_path).is_file() else None
    )
    data_version = DataVersion(
        source_sha256=source_sha,
        config_sha256=manifest.get("config_sha256"),
        metadata={"source": "legacy_v6", "legacy_dir": str(base),
                  "legacy_fps": manifest.get("fps"), "legacy_n_frames": manifest.get("n_frames")},
    ).validate()

    atomic_events: list[AtomicEvent] = []
    clusters: list[EventCluster] = []
    evidence_packs: list[EvidencePack] = []
    context_bundles: list[ContextBundle] = []
    graph = TemporalEventGraph(graph_id=f"graph_{base.name}",
                               metadata={"source": "legacy_v6", "causal_claims": False})

    event_files = sorted((base / "events").glob("event_*.json"))
    for idx, ep in enumerate(event_files, 1):
        event = read_json(ep)
        files = event.get("files") or {}
        clip_tr = TimeRange(*map(float, event.get("time_range_sec", [0.0, 0.0]))).validate()
        spike_tr = TimeRange(*map(float, event.get("spike_time_range_sec", event.get("time_range_sec", [0.0, 0.0])))).validate()
        peaks = event.get("triggered_peaks") or []
        ev_atomics: list[AtomicEvent] = []
        if peaks:
            for k, peak in enumerate(peaks, 1):
                ae = _peak_to_atomic(event, peak, idx, k, base, clip_tr)
                atomic_events.append(ae)
                ev_atomics.append(ae)
        else:
            # Keep a fallback atomic candidate for legacy events without peaks.
            fallback_peak = {
                "metric": "legacy_event", "region": "face_motion",
                "onset_time_sec": event.get("apex_time_sec", spike_tr.start_sec),
                "apex_time_sec": event.get("apex_time_sec", spike_tr.start_sec),
                "offset_time_sec": event.get("apex_time_sec", spike_tr.end_sec),
                "duration_ms": event.get("duration_ms"),
                "is_speaking_at_apex": event.get("is_speaking_at_apex"),
            }
            ae = _peak_to_atomic(event, fallback_peak, idx, 1, base, clip_tr)
            atomic_events.append(ae)
            ev_atomics.append(ae)

        cluster_id = f"cluster_{int(event.get('index', idx)):03d}"
        pack_id = f"pack_{int(event.get('index', idx)):03d}"
        bundle_id = f"ctx_{int(event.get('index', idx)):03d}"
        cluster = EventCluster(
            cluster_id=cluster_id,
            atomic_event_ids=[a.event_id for a in ev_atomics],
            time_range=spike_tr,
            person_ids=sorted({a.person_id for a in ev_atomics}),
            shot_ids=sorted({int(x) for x in (event.get("shots_in_window") or [event.get("shot_id", 0)])}),
            summary=f"legacy v6 event {event.get('event_id')} mismatch={event.get('mismatch_flag')}",
            score=event.get("event_score"),
            mismatch_flag=bool(event.get("mismatch_flag", False)),
            evidence_pack_id=pack_id,
            metadata={
                "importer": "legacy_v6",
                "legacy_event_id": event.get("event_id"),
                "macro_context_hsemotion": event.get("macro_context_hsemotion"),
                "triggered_peaks": peaks,
                "legacy_cluster_policy": "gap_merge_3s",
            },
        ).validate()
        clusters.append(cluster)

        l0: list[EvidenceRef] = []
        l1: list[EvidenceRef] = []
        l2: list[EvidenceRef] = []
        l3: list[EvidenceRef] = []
        if files.get("oao_strip"):
            p = base / files["oao_strip"]
            if p.is_file():
                l0.append(_ref(f"{pack_id}_oao_strip", "image", p, base, spike_tr))
        if ep.is_file():
            l0.append(_ref(f"{pack_id}_event_json", "json", ep, base, spike_tr))
        metrics_p = base / "stage1" / "frame_metrics.csv"
        if metrics_p.is_file():
            l0.append(_ref(f"{pack_id}_frame_metrics", "feature_table", metrics_p, base, clip_tr))
        if files.get("clip"):
            p = base / files["clip"]
            if p.is_file():
                l1.append(_ref(f"{pack_id}_clip", "video", p, base, clip_tr))
        event_index = base / "events" / "events_index.json"
        if event_index.is_file():
            l2.append(_ref(f"{pack_id}_events_index", "json", event_index, base, None))
        if manifest_path.is_file():
            l3.append(_ref(f"{pack_id}_stage1_manifest", "json", manifest_path, base, None))
        pack = EvidencePack(
            pack_id=pack_id, cluster_id=cluster_id,
            l0_micro=l0, l1_behavior=l1, l2_context=l2, l3_global=l3,
            context_bundle_id=bundle_id, shared_refs_only=True,
            metadata={"importer": "legacy_v6", "legacy_levels":
                      "L0=event+OAO+features, L1=clip, L2=event_index, L3=manifest"},
        ).validate()
        evidence_packs.append(pack)
        ctx = ContextBundle(
            bundle_id=bundle_id,
            time_range=clip_tr,
            related_event_ids=[cluster_id],
            metadata={"legacy_context_available": False,
                      "note": "V6 does not yet include ASR/diarization context; L2 dialogue will be populated in V2 Stage1 audio."},
        ).validate()
        context_bundles.append(ctx)

        # Graph nodes: cluster + its atomic events (boundaries preserved).
        cluster_node = f"node_{cluster_id}"
        graph.add_node(GraphNode(node_id=cluster_node, node_type="event_cluster",
                                 ref_id=cluster_id, start_sec=spike_tr.start_sec,
                                 end_sec=spike_tr.end_sec, label=cluster.summary))
        for ae in ev_atomics:
            nid = f"node_{ae.event_id}"
            graph.add_node(GraphNode(node_id=nid, node_type="atomic_event", ref_id=ae.event_id,
                                     start_sec=ae.onset_sec,
                                     end_sec=ae.offset_sec if ae.offset_sec is not None else ae.onset_sec,
                                     label=f"{ae.modality}:{ae.event_type}"))
            graph.add_edge(GraphEdge(
                edge_id=f"edge_{cluster_node}_{nid}",
                source_node_id=cluster_node, target_node_id=nid,
                relation=EdgeRelation.CO_OCCUR.value,
                evidence_refs=[r.ref_id for r in ae.evidence_refs],
                time_justification=f"cluster {spike_tr.start_sec:.3f}-{spike_tr.end_sec:.3f}s contains atomic {ae.onset_sec:.3f}-{ae.offset_sec:.3f}s",
            ))
        for a_i in range(len(ev_atomics)):
            for b_i in range(a_i + 1, len(ev_atomics)):
                a, b = ev_atomics[a_i], ev_atomics[b_i]
                a_end = a.offset_sec if a.offset_sec is not None else a.onset_sec
                b_end = b.offset_sec if b.offset_sec is not None else b.onset_sec
                overlap = max(0.0, min(a_end, b_end) - max(a.onset_sec, b.onset_sec))
                if overlap > 0 or abs(a.onset_sec - b.onset_sec) <= 1e-6:
                    rel = EdgeRelation.OVERLAP.value
                    just = f"overlap {overlap:.3f}s"
                elif a_end <= b.onset_sec:
                    rel = EdgeRelation.BEFORE.value
                    just = f"atomic {a.event_id} ends {a_end:.3f}s <= {b.event_id} onset {b.onset_sec:.3f}s"
                else:
                    rel = EdgeRelation.AFTER.value
                    just = f"atomic {a.event_id} starts {a.onset_sec:.3f}s >= {b.event_id} end {b_end:.3f}s"
                graph.add_edge(GraphEdge(
                    edge_id=f"edge_{a.event_id}_{b.event_id}",
                    source_node_id=f"node_{a.event_id}", target_node_id=f"node_{b.event_id}",
                    relation=rel, evidence_refs=[],
                    time_justification=just,
                ))
                if a.person_id == b.person_id and a.person_id != "unknown":
                    graph.add_edge(GraphEdge(
                        edge_id=f"edge_same_person_{a.event_id}_{b.event_id}",
                        source_node_id=f"node_{a.event_id}", target_node_id=f"node_{b.event_id}",
                        relation=EdgeRelation.SAME_PERSON.value,
                        time_justification=f"same person_id={a.person_id}",
                    ))

    graph.validate()
    write_jsonl(dest / "atomic_events.jsonl", atomic_events)
    write_jsonl(dest / "event_clusters.jsonl", clusters)
    write_jsonl(dest / "evidence_packs.jsonl", evidence_packs)
    write_jsonl(dest / "context_bundles.jsonl", context_bundles)
    write_json(dest / "temporal_event_graph.json", graph.to_dict())
    summary = {
        "schema_version": "2.0",
        "created_at": utc_now(),
        "legacy_dir": str(base),
        "dest_dir": str(dest),
        "data_version": data_version.to_dict(),
        "counts": {
            "atomic_events": len(atomic_events),
            "event_clusters": len(clusters),
            "evidence_packs": len(evidence_packs),
            "context_bundles": len(context_bundles),
            "graph_nodes": len(graph.nodes),
            "graph_edges": len(graph.edges),
        },
        "notes": [
            "Legacy v6 single-subject events map person_id to 'unknown' until V2 tracking is enabled.",
            "Legacy v6 Astra results are cloud-optional and are not required by V2 core.",
            "Temporal graph edges encode time/co-occurrence only; no causal claims are made.",
        ],
        "outputs": {
            "atomic_events": "atomic_events.jsonl",
            "event_clusters": "event_clusters.jsonl",
            "evidence_packs": "evidence_packs.jsonl",
            "context_bundles": "context_bundles.jsonl",
            "temporal_event_graph": "temporal_event_graph.json",
        },
    }
    write_json(dest / "schema_manifest.json", summary)
    return summary
