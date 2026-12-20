import json
import tempfile
import unittest
from pathlib import Path

from behavior_engine.adapters.legacy_v6 import import_v6_outputs
from behavior_engine.core.cache_manager import CacheManager, compute_fingerprint
from behavior_engine.core.config import config_sha256, ensure_cloud_disabled, load_config
from behavior_engine.core.io import read_jsonl, write_json, write_jsonl
from behavior_engine.core.schemas import (Assessment, AtomicEvent, ContextBundle, CounterEvidence,
                                          DataVersion, EdgeRelation, EventCluster, EventStatus,
                                          EvidencePack, EvidenceQuality, EvidenceRef, FaceObservation,
                                          GraphEdge, GraphNode, MacroExpression, Observation,
                                          ReasonerInput, ReasonerOutput, ReviewStatus, SchemaError,
                                          TemporalEventGraph, TimeRange)
from behavior_engine.core.interfaces import Reasoner, Trigger, TriggerContext


class SchemaTests(unittest.TestCase):
    def test_time_range_and_evidence_roundtrip(self):
        tr = TimeRange(1.0, 2.5).validate()
        self.assertAlmostEqual(tr.duration_sec, 1.5)
        self.assertEqual(TimeRange.from_dict(tr.to_dict()).to_dict(), tr.to_dict())
        ref = EvidenceRef("r1", "image", "events/oao.jpg", tr, "abc").validate()
        self.assertEqual(EvidenceRef.from_dict(ref.to_dict()).to_dict(), ref.to_dict())
        with self.assertRaises(SchemaError):
            TimeRange(3.0, 2.0).validate()
        with self.assertRaises(SchemaError):
            EvidenceRef("", "image", "x").validate()

    def test_face_blendshape_is_not_facs(self):
        f = FaceObservation(frame_index=0, pts_sec=0.0, person_id="unknown", shot_id=0, valid=True)
        f.to_dict()
        with self.assertRaises(SchemaError):
            FaceObservation(frame_index=0, pts_sec=0.0, person_id="unknown", shot_id=0,
                            valid=True, blendshapes_are_facs=True).validate()

    def test_macro_expression_role_and_sum(self):
        m = MacroExpression(pts_sec=1.0, person_id="p1",
                            probabilities={"neutral": 0.7, "happiness": 0.3},
                            top1="neutral", top1_prob=0.7).validate()
        m.to_dict()
        with self.assertRaises(SchemaError):
            MacroExpression(pts_sec=1.0, person_id="p1",
                            probabilities={"neutral": 0.5, "happiness": 0.1}).validate()
        with self.assertRaises(SchemaError):
            MacroExpression(pts_sec=1.0, person_id="p1",
                            probabilities={"neutral": 1.0}, role="micro_label").validate()

    def test_atomic_event_allows_incomplete_and_truncated(self):
        ev = AtomicEvent(
            event_id="at_1", person_id="unknown", shot_id=0, modality="face_motion",
            event_type="browDown", onset_sec=1.0, apex_sec=None, offset_sec=None,
            complete_shape=False, truncated_by_occlusion=True, detector_id="face_trigger.v1",
            feature_refs=["stage1/frame_metrics.csv"], quality_score=0.8,
        ).validate()
        self.assertEqual(ev.time_range.end_sec, 1.0)
        d = ev.to_dict()
        self.assertTrue(d["truncated_by_occlusion"])
        self.assertEqual(AtomicEvent.from_dict(d).to_dict(), d)
        with self.assertRaises(SchemaError):
            AtomicEvent(event_id="at_2", person_id="p", shot_id=0, modality="face_motion",
                        event_type="x", onset_sec=2.0, offset_sec=1.0,
                        detector_id="d").validate()

    def test_cluster_preserves_atomic_ids(self):
        c = EventCluster("cluster_1", ["at_1", "at_2"], TimeRange(0.0, 4.0),
                         person_ids=["unknown"], shot_ids=[0], mismatch_flag=True).validate()
        d = c.to_dict()
        self.assertEqual(EventCluster.from_dict(d).to_dict(), d)
        with self.assertRaises(SchemaError):
            EventCluster("cluster_2", [], TimeRange(0.0, 1.0)).validate()
        with self.assertRaises(SchemaError):
            EventCluster("cluster_3", ["a", "a"], TimeRange(0.0, 1.0)).validate()

    def test_evidence_pack_requires_shared_refs_and_unique_ids(self):
        ref = EvidenceRef("r1", "video", "events/clip.mp4")
        pack = EvidencePack("pack_1", "cluster_1", l1_behavior=[ref]).validate()
        d = pack.to_dict()
        self.assertEqual(EvidencePack.from_dict(d).to_dict(), d)
        with self.assertRaises(SchemaError):
            EvidencePack("pack_2", "cluster_1", l1_behavior=[ref, ref]).validate()
        with self.assertRaises(SchemaError):
            EvidencePack("pack_3", "cluster_1", l1_behavior=[ref], shared_refs_only=False).validate()

    def test_graph_requires_time_or_evidence_justification(self):
        g = TemporalEventGraph("g")
        g.add_node(GraphNode("n1", "atomic_event", "a1", 0.0, 1.0))
        g.add_node(GraphNode("n2", "atomic_event", "a2", 1.0, 2.0))
        g.add_edge(GraphEdge("e1", "n1", "n2", EdgeRelation.BEFORE.value,
                             time_justification="a1 ends 1.0 <= a2 onset 1.0"))
        g.validate()
        with self.assertRaises(SchemaError):
            g.add_edge(GraphEdge("e2", "n1", "n2", EdgeRelation.CO_OCCUR.value))
        with self.assertRaises(SchemaError):
            g.add_edge(GraphEdge("e3", "n1", "missing", EdgeRelation.BEFORE.value,
                                 time_justification="x"))

    def test_reasoner_output_status_and_schema(self):
        out = ReasonerOutput(
            cluster_id="cluster_1", reasoner_id="rule.v1",
            observations=[Observation("visible brow movement", ["r1"], [1.0])],
            assessments=[Assessment("candidate", "short brow motion", EventStatus.UNCERTAIN.value, ["r1"])],
            counter_evidence=[CounterEvidence("head motion", ["r2"], "head turn")],
            evidence_quality=EvidenceQuality(score=0.7, missing_modalities=["pose"]),
            review_status=ReviewStatus.RULE_REVIEWED.value,
        ).validate()
        d = out.to_dict()
        self.assertEqual(ReasonerOutput.from_dict(d).to_dict(), d)
        with self.assertRaises(SchemaError):
            ReasonerOutput(cluster_id="c", reasoner_id="r", review_status="unknown").validate()

    def test_interfaces_are_pluggable(self):
        class DummyTrigger(Trigger):
            name = "dummy"
            def detect(self, context):
                return []
        class DummyReasoner(Reasoner):
            def reason(self, payload):
                return ReasonerOutput(cluster_id=payload.cluster.cluster_id, reasoner_id="dummy")
        self.assertEqual(DummyTrigger().detect(TriggerContext("v", 30.0)), [])
        cluster = EventCluster("c", ["a"], TimeRange(0.0, 1.0))
        ev = AtomicEvent("a", "unknown", 0, "face_motion", "x", 0.0, detector_id="d")
        pack = EvidencePack("p", "c")
        out = DummyReasoner().reason(ReasonerInput(cluster, [ev], pack))
        self.assertEqual(out.cluster_id, "c")


class ConfigCacheTests(unittest.TestCase):
    def test_default_config_and_cloud_guard(self):
        cfg = load_config()
        ensure_cloud_disabled(cfg)
        self.assertTrue(cfg["reasoning"]["rules_enabled"])
        self.assertFalse(cfg["reasoning"]["cloud_api_enabled"])
        self.assertEqual(cfg["media"]["timebase"], "pts")
        self.assertIn("dis", cfg["optical_flow"]["primary"])
        self.assertEqual(len(config_sha256(cfg)), 64)
        bad = json.loads(json.dumps(cfg))
        bad["reasoning"]["cloud_api_enabled"] = True
        with self.assertRaises(ValueError):
            ensure_cloud_disabled(bad)

    def test_cache_manager_resume_and_atomic_io(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "source.bin"
            src.write_bytes(b"abc")
            fp = compute_fingerprint([src], {"x": 1})
            cm = CacheManager(root / "out")
            self.assertFalse(cm.is_fresh("stage1", fp))
            m = cm.begin("stage1", "2.0", fp, DataVersion())
            cm.complete(m, {"features": "stage1/frame_metrics.parquet"})
            self.assertTrue(cm.is_fresh("stage1", fp))
            self.assertFalse(cm.is_fresh("stage1", "other"))
            self.assertEqual(cm.load_manifest("stage1").status, "completed")
            p = write_json(root / "a.json", {"x": float("nan")})
            self.assertIn("null", p.read_text(encoding="utf-8"))
            write_jsonl(root / "a.jsonl", [{"a": 1}, {"b": 2}])
            self.assertEqual(len(read_jsonl(root / "a.jsonl")), 2)


class LegacyAdapterTests(unittest.TestCase):
    def test_import_v6_outputs_into_protocol(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "demo"
            (base / "stage1").mkdir(parents=True)
            (base / "events").mkdir()
            (base / "stage1" / "frame_metrics.csv").write_text("frame,time_sec\n0,0\n", encoding="utf-8")
            write_json(base / "stage1" / "manifest.json", {
                "source_path": str(base / "video.mp4"), "source_sha256": "abc",
                "config_sha256": "cfg", "fps": 30, "n_frames": 100,
            })
            write_json(base / "events" / "event_001.json", {
                "index": 1, "event_id": "evt_001", "shot_id": 0, "shots_in_window": [0],
                "time_range_sec": [0.0, 5.0], "spike_time_range_sec": [1.0, 1.2],
                "apex_time_sec": 1.1, "duration_ms": 200.0, "is_speaking_at_apex": False,
                "macro_context_hsemotion": {"top1": "neutral", "top1_prob": 0.7},
                "triggered_peaks": [
                    {"metric": "browDown", "region": "upper", "direction": "increase",
                     "onset_time_sec": 1.0, "apex_time_sec": 1.1, "offset_time_sec": 1.2,
                     "duration_ms": 200.0, "delta_peak": 0.12, "velocity_peak": 2.0,
                     "is_speaking_at_apex": False, "is_after_speech_pause": True,
                     "speech_weight": 1.3, "base_score": 4.0},
                ],
                "mismatch_flag": True, "face_quality_score": 0.9, "event_score": 6.4,
                "files": {"clip": "events/clip_001.mp4", "oao_strip": "events/oao_strip_001.jpg",
                          "event": "events/event_001.json"},
            })
            (base / "events" / "clip_001.mp4").write_bytes(b"fake")
            (base / "events" / "oao_strip_001.jpg").write_bytes(b"fake")
            summary = import_v6_outputs(base)
            self.assertEqual(summary["counts"]["atomic_events"], 1)
            self.assertEqual(summary["counts"]["event_clusters"], 1)
            self.assertGreaterEqual(summary["counts"]["graph_edges"], 1)
            dest = base / "v2" / "protocol"
            self.assertTrue((dest / "atomic_events.jsonl").is_file())
            atoms = read_jsonl(dest / "atomic_events.jsonl")
            self.assertEqual(atoms[0]["event_type"], "browDown")
            self.assertEqual(atoms[0]["modality"], "face_motion")
            self.assertFalse(atoms[0]["complete_shape"] is False)
            self.assertEqual(atoms[0]["person_id"], "unknown")
            graph = json.loads((dest / "temporal_event_graph.json").read_text(encoding="utf-8"))
            self.assertTrue(all(e["time_justification"] for e in graph["edges"]))


if __name__ == "__main__":
    unittest.main()
