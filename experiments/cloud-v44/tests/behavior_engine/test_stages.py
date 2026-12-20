import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from behavior_engine.benchmarks import (ablation_configs, evaluate_predictions,
                                        processing_rate_metrics, sample_negative_windows,
                                        summarize_negative_sampling)
from behavior_engine.core.config import load_config
from behavior_engine.core.io import read_json, read_jsonl, write_json, write_jsonl
from behavior_engine.core.interfaces.trigger import TriggerContext
from behavior_engine.core.model_manager import ModelManager
from behavior_engine.core.schemas import (AtomicEvent, ContextBundle, DataVersion, EventCluster,
                                          EvidencePack, EvidenceRef, TimeRange)
from behavior_engine.stage1.audio import AudioPerceiver
from behavior_engine.stage1.optical_flow import FLOW_REGIONS, LocalOpticalFlow
from behavior_engine.stage1.pose.pose_backend import compute_pose_features
from behavior_engine.stage1.tracking import Detection, SimpleIouTracker, aggregate_tracks
from behavior_engine.stage1.video.probe import probe_video
from behavior_engine.stage1.video.shots import build_shots
from behavior_engine.stage2.baseline import build_multilevel_baselines
from behavior_engine.stage2.clustering import build_event_clusters
from behavior_engine.stage2.event_graph import build_event_graph
from behavior_engine.stage2.triggers import (DialogueTrigger, FaceMotionTrigger, InteractionTrigger,
                                             OpticalFlowTrigger, SpeechPauseTrigger)
from behavior_engine.stage3.codex_bridge import CodexBridge
from behavior_engine.stage3.reasoners import LocalLLMReasoner
from behavior_engine.stage3.router import ModelRouter
from behavior_engine.stage3.rule_engine import RuleEngineReasoner


def _make_video(path: Path, seconds: float = 2.0, audio: bool = True):
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=30"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000"]
    cmd += ["-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)


def _rows_with_spikes(n=90, fps=30.0):
    rows = []
    for i in range(n):
        p = "p_s000_f001"
        r = {"frame_index": i, "pts_sec": i / fps, "person_id": p, "track_id": -1, "shot_id": 0,
             "face_valid": 1, "face_quality_score": 0.9, "face_reasons": "ok", "face_backend": "synthetic",
             "raw_face_valid": 1, "raw_face_quality_score": 0.9, "raw_face_yaw": 0.0,
             "raw_face_pitch": 0.0, "raw_face_roll": 0.0,
             "raw_speech_mask_global": 0, "raw_person_speech_mask": None,
             "raw_rms_db": -30.0, "raw_f0_hz": None, "raw_speech_prob": 0.0,
             "bbox_x0": 80.0, "bbox_y0": 40.0, "bbox_x1": 240.0, "bbox_y1": 200.0}
        for name in ("browDownLeft", "browDownRight", "mouthPressLeft", "mouthPressRight",
                     "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight"):
            r["raw_bs_" + name] = 0.05
        if 30 <= i <= 35:
            v = 0.05 + [0.0, 0.03, 0.09, 0.14, 0.12, 0.04][i - 30]
            r["raw_bs_browDownLeft"] = r["raw_bs_browDownRight"] = v
        r["raw_flow_motion_mean"] = 0.02
        r["raw_flow_motion_max"] = 0.04
        r["raw_flow_symmetry_abs"] = 0.9
        if 31 <= i <= 35:
            r["raw_flow_motion_mean"] = 0.02 + [0.02, 0.06, 0.10, 0.08, 0.03][i - 31]
            r["raw_flow_motion_max"] = 0.04 + [0.02, 0.10, 0.18, 0.12, 0.04][i - 31]
        for reg in FLOW_REGIONS:
            r[f"raw_flow_{reg}_magnitude"] = 0.02
        r["raw_macro_neutral_prob"] = 0.7
        r["raw_macro_happiness_prob"] = 0.1
        r["macro_top1"] = "neutral"
        if 60 <= i <= 69:
            r["raw_speech_mask_global"] = 1
        elif 70 <= i <= 79:
            r["raw_speech_mask_global"] = 0
        rows.append(r)
    return rows


class Stage1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.video = cls.dir / "demo.mp4"
        _make_video(cls.video, 2.0, audio=True)
        cls.cfg = load_config()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_probe_real_pts(self):
        meta = probe_video(self.video)
        self.assertEqual(meta.frame_count, len(meta.frames))
        self.assertGreater(len(meta.frames), 50)
        self.assertEqual(meta.metadata["time_source"], "ffprobe_pts")
        pts = [f.pts_sec for f in meta.frames]
        self.assertEqual(pts, sorted(pts))
        self.assertTrue(meta.has_audio)

    def test_shots_on_pts(self):
        shots = build_shots([0, 0, 0, 1, 1, 1], [0.0, 0.033, 0.066, 0.1, 0.133, 0.166], {3: 0.5})
        self.assertEqual([s.shot_id for s in shots], [0, 1])
        self.assertAlmostEqual(shots[0].time_range.end_sec, 0.1)
        self.assertEqual(shots[1].start_frame, 3)

    def test_tracker_and_aggregate(self):
        tr = SimpleIouTracker(iou_threshold=0.3, max_missed=2)
        tr.reset_for_shot(0)
        out = tr.update([Detection((10, 10, 50, 80), 0.9)], 0)
        self.assertEqual(len(out), 1)
        tid = out[0]["track_id"]
        out2 = tr.update([Detection((12, 12, 52, 82), 0.8)], 1)
        self.assertEqual(out2[0]["track_id"], tid)
        tr.reset_for_shot(1)
        out3 = tr.update([Detection((12, 12, 52, 82), 0.8)], 2)
        self.assertEqual(len(out3), 1)
        # Per-shot track IDs reset; person_id embeds shot_id so cross-shot identities stay separate.
        self.assertEqual(out3[0]["track_id"], 1)
        recs = [{"person_id": "p1", "track_id": 1, "shot_id": 0, "frame_index": 0, "pts_sec": 0.0,
                 "bbox": (1, 2, 10, 20), "tracking_confidence": 0.9, "source": "test"},
                {"person_id": "p1", "track_id": 1, "shot_id": 0, "frame_index": 1, "pts_sec": 0.1,
                 "bbox": (1, 2, 10, 20), "tracking_confidence": 0.9, "source": "test"}]
        tracks = aggregate_tracks(recs)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].metadata["frames_count"], 2)
        self.assertFalse(tracks[0].cross_shot_linked)

    def test_local_optical_flow_regions(self):
        flow = LocalOpticalFlow(self.cfg, fps=30.0)
        self.assertTrue(flow.available)
        frames = []
        for i in range(4):
            im = np.zeros((240, 320, 3), np.uint8)
            cv.rectangle(im, (90 + i * 2, 60), (230, 200), (180, 180, 180), -1)
            cv.circle(im, (160 + i * 2, 110), 14, (255, 255, 255), -1)
            frames.append(im)
        from behavior_engine.core.schemas import FaceObservation
        obs = [FaceObservation(frame_index=i, pts_sec=i / 30.0, person_id="p1", shot_id=0,
                               valid=True, quality_score=0.9,
                               metadata={"bbox": [90.0, 60.0, 230.0, 200.0]}) for i in range(4)]
        outs = []
        for i in range(4):
            outs.extend(flow.process(frames[i], i, i / 30.0, [obs[i]], 0))
        self.assertGreaterEqual(len(outs), 2)
        self.assertEqual(set(outs[-1].regions.keys()), set(FLOW_REGIONS))
        self.assertTrue(outs[-1].rigid_compensated)

    def test_audio_vad(self):
        meta = probe_video(self.video)
        pts = [f.pts_sec for f in meta.frames]
        audio = AudioPerceiver(self.cfg)
        res = audio.process(str(self.video), pts, meta.fps_nominal or 30.0, [0] * len(pts), meta.has_audio)
        self.assertTrue(res.metadata["available"])
        self.assertEqual(len(res.features), len(pts))
        self.assertIn("raw_voice", json.dumps({}) + "raw_voice")  # no-op sanity
        self.assertIn("vad_backend_used", res.metadata)
        self.assertIn("opensmile", res.metadata)
        self.assertIn("speaker_diarization", res.metadata)
        self.assertEqual(res.metadata["speaker_diarization"]["person_speech_assignments"], "unknown")
        # person-level speech assignment must stay explicitly unknown
        self.assertEqual(res.metadata["person_speech_assignment"], "unknown_unless_reliable_speaker_match")

    def test_active_speaker_heuristic_assignment_and_unknown(self):
        from behavior_engine.stage1.audio.active_speaker import ActiveSpeakerMatcher
        rows = []
        for i in range(40):
            rows.append({"frame_index": i, "pts_sec": i / 30.0, "person_id": "p1",
                         "raw_bs_jawOpen": 0.6 if (i % 10 < 5) else 0.05})
        mask = np.array([(i % 10 < 5) for i in range(40)], dtype=bool)
        matcher = ActiveSpeakerMatcher(self.cfg)
        res = matcher.assign(rows, mask, 30.0)
        self.assertEqual(res["status"], "assigned")
        self.assertEqual(res["selected_person_id"], "p1")
        self.assertEqual(len(res["assignments"]["p1"]), 40)
        self.assertTrue(res["assignments"]["p1"][0])
        # Uncorrelated mouth motion -> unknown.
        rows2 = [{"frame_index": i, "pts_sec": i / 30.0, "person_id": "p1",
                  "raw_bs_jawOpen": float((i * 7) % 10) / 10.0} for i in range(40)]
        res2 = matcher.assign(rows2, mask, 30.0)
        self.assertEqual(res2["status"], "unknown")

    def test_pose_observable_features(self):
        kps = {
            "nose": [160.0, 80.0, 0.0, 0.9], "left_ear": [120.0, 80.0, 0.0, 0.9],
            "right_ear": [200.0, 80.0, 0.0, 0.9],
            "left_shoulder": [100.0, 130.0, 0.0, 0.9], "right_shoulder": [220.0, 130.0, 0.0, 0.9],
            "left_elbow": [80.0, 180.0, 0.0, 0.9], "right_elbow": [240.0, 180.0, 0.0, 0.9],
            "left_wrist": [130.0, 160.0, 0.0, 0.9], "right_wrist": [190.0, 160.0, 0.0, 0.9],
            "left_hip": [120.0, 230.0, 0.0, 0.9], "right_hip": [200.0, 230.0, 0.0, 0.9],
        }
        f = compute_pose_features(kps)
        self.assertIsNotNone(f["torso_lean_deg"])
        self.assertIsNotNone(f["shoulder_raise"])
        self.assertIsNotNone(f["head_turn_deg"])
        self.assertIsNotNone(f["arm_span_ratio"])
        self.assertIsNotNone(f["hands_to_torso_ratio"])
        self.assertIsNotNone(f["arms_folded_hint"])
        f2 = LocalOpticalFlow(self.cfg).info()
        self.assertEqual(f2["method"], "dis")
        self.assertIn("raft_available", f2)
        self.assertIn("raft_reason", f2)


class Stage2Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.rows = _rows_with_spikes()

    def test_baselines_reliability(self):
        b = build_multilevel_baselines(self.rows, self.cfg)
        self.assertIn("person_baseline", b)
        self.assertIn("raw_bs_browDownLeft", b["person_baseline"]["p_s000_f001"])
        st = b["person_baseline"]["p_s000_f001"]["raw_bs_browDownLeft"]
        self.assertEqual(st["n"], 90)
        self.assertTrue(st["sufficient"])
        self.assertGreater(st["reliability"], 0)
        self.assertIn("speech_baseline", b)
        self.assertIn("rolling_baseline", b)
        rb = b["rolling_baseline"]["p_s000_f001"]
        self.assertIn("raw_bs_browDownLeft", rb)
        self.assertIn("median", rb["raw_bs_browDownLeft"])
        self.assertGreater(rb["raw_bs_browDownLeft"]["n_defined_bins"], 0)

    def test_baseline_family_quality_filter(self):
        rows = []
        for i in range(10):
            rows.append({"pts_sec": i / 30.0, "person_id": "p1", "shot_id": 0,
                         "raw_face_valid": 0, "raw_face_quality_score": 0.0,
                         "raw_bs_browDownLeft": 0.1, "raw_flow_validity": 0.0,
                         "raw_flow_motion_mean": 0.2, "raw_rms_db": -25.0 + i * 0.1})
        b = build_multilevel_baselines(rows, self.cfg)
        pb = b["person_baseline"]["p1"]
        self.assertEqual(pb["raw_bs_browDownLeft"]["n"], 0)
        self.assertEqual(pb["raw_flow_motion_mean"]["n"], 0)
        self.assertEqual(pb["raw_rms_db"]["n"], 10)

    def test_triggers_emit_independent_atomic_events(self):
        b = build_multilevel_baselines(self.rows, self.cfg)
        ctx = TriggerContext("demo", 30.0, {"rows": self.rows}, b, self.cfg)
        face = FaceMotionTrigger(self.cfg).detect(ctx)
        flow = OpticalFlowTrigger(self.cfg).detect(ctx)
        self.assertTrue(any(e.event_type == "face_browDown" for e in face))
        self.assertTrue(any(e.event_type.startswith("flow_") for e in flow))
        sp = SpeechPauseTrigger(self.cfg).detect(ctx)
        self.assertTrue(any(e.event_type == "speech_pause" for e in sp))
        transcript = [{"segment_id": "s1", "start_sec": 1.0, "end_sec": 1.6, "text": "你谈过恋爱吗？",
                       "speaker_id": "unknown"}]
        ctx2 = TriggerContext("demo", 30.0, {"rows": self.rows, "transcript": transcript}, b, self.cfg)
        dia = DialogueTrigger(self.cfg).detect(ctx2)
        self.assertTrue(any(e.event_type == "dialogue_question" for e in dia))
        # Interaction co-occurrence across different persons.
        other_rows = []
        for r in self.rows:
            nr = dict(r)
            nr["person_id"] = "p_s000_f002"
            other_rows.append(nr)
        face_other = FaceMotionTrigger(self.cfg).detect(
            TriggerContext("demo", 30.0, {"rows": other_rows}, b, self.cfg))
        self.assertTrue(face_other)
        ctx3 = TriggerContext("demo", 30.0, {"rows": self.rows + other_rows,
                                             "prior_events": face + face_other + dia}, b, self.cfg)
        inter = InteractionTrigger(self.cfg).detect(ctx3)
        self.assertTrue(any(e.event_type == "interaction_co_occurrence" for e in inter))

    def test_clusters_preserve_boundaries_and_graph(self):
        b = build_multilevel_baselines(self.rows, self.cfg)
        ctx = TriggerContext("demo", 30.0, {"rows": self.rows}, b, self.cfg)
        events = FaceMotionTrigger(self.cfg).detect(ctx) + OpticalFlowTrigger(self.cfg).detect(ctx)
        self.assertGreaterEqual(len(events), 2)
        clusters, mapping = build_event_clusters(events, self.rows, self.cfg)
        self.assertTrue(clusters)
        all_ids = [i for c in clusters for i in c.atomic_event_ids]
        self.assertEqual(sorted(all_ids), sorted(e.event_id for e in events))
        self.assertTrue(clusters[0].metadata["atomic_boundaries_preserved"])
        self.assertTrue(clusters[0].mismatch_flag)
        g = build_event_graph(events, clusters, "g")
        self.assertTrue(g.nodes and g.edges)
        self.assertTrue(all(e.time_justification or e.evidence_refs for e in g.edges))
        self.assertTrue(g.metadata["no_causal_claims"])


class OpenFaceAndBatchTests(unittest.TestCase):
    def test_openface_adapter_csv_and_schema_separation(self):
        from behavior_engine.stage1.face.openface_adapter import OpenFaceAdapter
        from behavior_engine.core.schemas import FaceObservation
        from behavior_engine.core.schemas import SchemaError
        with tempfile.TemporaryDirectory() as td:
            csvp = Path(td) / "aus.csv"
            csvp.write_text("frame,face_id,timestamp,confidence,success,AU01_r,AU12_r\n1,0,0.0,0.9,1,0.4,0.2\n2,0,0.033,0.9,1,0.5,0.3\n",
                            encoding="utf-8")
            cfg = load_config()
            cfg["face"]["openface_enabled"] = True
            cfg["face"]["openface_csv"] = str(csvp)
            ad = OpenFaceAdapter(cfg)
            info = ad.prepare("dummy.mp4", td)
            self.assertTrue(info["available"])
            self.assertEqual(info["frames_with_au"], 2)
            self.assertEqual(ad.for_frame(1)["AU01_r"], 0.4)
            obs = FaceObservation(frame_index=1, pts_sec=0.033, person_id="p1", shot_id=0,
                                  valid=True, quality_score=0.9, facs_au=ad.for_frame(1),
                                  facs_au_backend="openface")
            self.assertEqual(obs.validate().facs_au["AU12_r"], 0.2)
            obs.blendshapes_are_facs = True
            with self.assertRaises(SchemaError):
                obs.validate()
            bad = FaceObservation(frame_index=1, pts_sec=0.033, person_id="p1", shot_id=0,
                                  valid=True, facs_au={"AU01_r": 0.4}, facs_au_backend="mediapipe")
            with self.assertRaises(SchemaError):
                bad.validate()

    def test_model_manager_adaptive_batch_and_cpu_fallback(self):
        from behavior_engine.core.model_manager import ModelManager
        cfg = load_config()
        cfg["model_manager"]["initial_batch_size"] = 8
        mm = ModelManager(cfg)
        live = {"n": 0, "max": 0}
        class Fake:
            def __init__(self, device="cpu"):
                self.device = device
                live["n"] += 1
                live["max"] = max(live["max"], live["n"])
            def close(self):
                live["n"] -= 1
        def loader(device="cpu", dtype="fp16"):
            return Fake(device)
        def fn(backend, batch):
            # Simulate GPU OOM for batch sizes > 2; triggers adaptive batch reduction.
            if backend.device != "cpu" and len(batch) > 2:
                raise RuntimeError("CUDA out of memory")
            return [f"ok:{x}" for x in batch]
        out = mm.run_batched("batch_model", loader, fn, list(range(10)), requires_gpu=True)
        self.assertEqual(out, [f"ok:{i}" for i in range(10)])
        self.assertTrue(any(r["event"] == "batch_reduced" for r in mm.audit))
        self.assertEqual(live["n"], 0)
        self.assertEqual(live["max"], 1)

    def test_model_manager_dtype_fallback_on_gpu_oom(self):
        from behavior_engine.core.model_manager import ModelManager
        cfg = load_config()
        cfg["model_manager"]["allow_cpu_fallback"] = False
        mm = ModelManager(cfg)
        seen = []
        class Fake:
            def __init__(self, device, dtype):
                self.device, self.dtype = device, dtype
                seen.append(dtype)
            def close(self):
                pass
        def loader(device="cpu", dtype="fp16"):
            if device != "cpu" and dtype == "fp16":
                raise RuntimeError("CUDA out of memory")
            return Fake(device, dtype)
        out = mm.run("m_dtype", loader, lambda b: f"{b.device}:{b.dtype}", requires_gpu=True, dtype="fp16")
        self.assertEqual(out, "cuda:int8")
        self.assertIn("gpu_load_dtype_failed", [r["event"] for r in mm.audit])
        self.assertTrue(processing_rate_metrics(10.0, 60.0)["processing_sec_per_hour"] == 600.0)
        self.assertIsNone(processing_rate_metrics(10.0, 0.0)["processing_sec_per_hour"])


class LocalAdapterTests(unittest.TestCase):
    def _server(self, handler_cls):
        import threading
        from http.server import HTTPServer
        srv = HTTPServer(("127.0.0.1", 0), handler_cls)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, srv.server_address[1]

    def test_local_llm_ollama_adapter_and_nonlocal_reject(self):
        import json as _json
        from http.server import BaseHTTPRequestHandler
        from behavior_engine.core.schemas import (AtomicEvent, ContextBundle, EventCluster,
                                                  EvidencePack, ReasonerInput)
        from behavior_engine.stage3.reasoners import LocalLLMReasoner
        result_json = _json.dumps({
            "observations": [{"text": "visible brow movement", "evidence_refs": [], "timestamps_sec": [1.0]}],
            "assessments": [{"label": "candidate", "explanation": "short brow action",
                             "status": "uncertain", "evidence_refs": [],
                             "alternative_explanations": ["lighting"]}],
            "counter_evidence": [], "evidence_limitations": ["single channel"]})
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                _ = self.rfile.read(n)
                body = _json.dumps({"response": result_json}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        srv, port = self._server(Handler)
        try:
            cfg = load_config()
            cfg["reasoning"]["local_llm_enabled"] = True
            cfg["reasoning"]["local_llm"].update({"backend": "ollama", "model_name": "local-test",
                                                  "api_base": f"http://127.0.0.1:{port}"})
            llm = LocalLLMReasoner(cfg)
            self.assertTrue(llm.available)
            ev = AtomicEvent("at_1", "p1", 0, "face_motion", "face_browDown", 1.0,
                             apex_sec=1.1, offset_sec=1.2, detector_id="test")
            cluster = EventCluster("cluster_1", ["at_1"], TimeRange(1.0, 1.2))
            pack = EvidencePack("pack_1", "cluster_1")
            payload = ReasonerInput(cluster, [ev], pack, ContextBundle("ctx", TimeRange(0.0, 10.0)))
            out = llm.reason(payload)
            self.assertEqual(out.review_status, "local_llm_reviewed")
            self.assertEqual(out.assessments[0].status, "uncertain")
            cfg["reasoning"]["local_llm"]["api_base"] = "https://api.example.com"
            bad = LocalLLMReasoner(cfg)
            self.assertFalse(bad.available)
            self.assertIn("non_local_api_base_rejected", bad.availability_reason)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_local_vlm_localhost_adapter(self):
        import base64
        import json as _json
        from http.server import BaseHTTPRequestHandler
        from behavior_engine.core.schemas import (AtomicEvent, EventCluster, EvidencePack,
                                                  EvidenceRef, ReasonerInput)
        from behavior_engine.stage3.reasoners import LocalVLMReasoner
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "key.jpg"
            img.write_bytes(b"fakejpeg")
            result_json = _json.dumps({
                "observations": [{"text": "image shows closed lips", "evidence_refs": ["r1"], "timestamps_sec": [1.1]}],
                "assessments": [{"label": "uncertain_visual", "explanation": "static image cannot confirm motion",
                                 "status": "uncertain", "evidence_refs": ["r1"],
                                 "alternative_explanations": ["single frame"]}],
                "counter_evidence": [], "evidence_limitations": ["keyframe only"]})
            class Handler(BaseHTTPRequestHandler):
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", 0))
                    req = _json.loads(self.rfile.read(n).decode("utf-8"))
                    self.server.last_req = req
                    body = _json.dumps({"choices": [{"message": {"content": result_json}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def log_message(self, *args):
                    pass
            srv, port = self._server(Handler)
            try:
                cfg = load_config()
                cfg["reasoning"]["local_vlm_enabled"] = True
                cfg["reasoning"]["local_vlm"].update({"backend": "openai_compatible_local",
                                                      "model_name": "local-vlm-test",
                                                      "api_base": f"http://127.0.0.1:{port}"})
                vlm = LocalVLMReasoner(cfg, v2_root=td)
                self.assertTrue(vlm.available)
                ev = AtomicEvent("at_1", "p1", 0, "face_motion", "face_press", 1.0, apex_sec=1.1,
                                 offset_sec=1.2, detector_id="test")
                cluster = EventCluster("cluster_1", ["at_1"], TimeRange(1.0, 1.2))
                pack = EvidencePack("pack_1", "cluster_1",
                                    l0_micro=[EvidenceRef("r1", "image", "key.jpg", TimeRange(1.0, 1.2))])
                payload = ReasonerInput(cluster, [ev], pack)
                out = vlm.reason(payload)
                self.assertEqual(out.review_status, "local_vlm_reviewed")
                self.assertEqual(out.observations[0].evidence_refs, ["r1"])
                content = srv.last_req["messages"][0]["content"]
                self.assertTrue(any(part.get("type") == "image_url" for part in content))
            finally:
                srv.shutdown()
                srv.server_close()


class Stage3Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.rows = _rows_with_spikes()
        self.event = AtomicEvent(
            "at_1", "p1", 0, "face_motion", "face_browDown",
            onset_sec=1.0, apex_sec=1.1, offset_sec=1.2, detector_id="test.v1",
            complete_shape=False, truncated_by_occlusion=True, quality_score=0.2,
            features={"quality_low": True, "baseline_median": 0.05, "delta_peak_abs": 0.1,
                      "baseline_reliability": 0.1, "baseline_n": 2, "duration_ms": 200})
        self.cluster = EventCluster("cluster_1", ["at_1"], TimeRange(1.0, 1.2),
                                    person_ids=["p1"], shot_ids=[0], mismatch_flag=True,
                                    evidence_pack_id="pack_1")
        self.pack = EvidencePack("pack_1", "cluster_1",
                                 l0_micro=[EvidenceRef("r1", "image", "stage2/evidence/a.jpg")],
                                 l1_behavior=[EvidenceRef("r2", "video", "stage2/evidence/a.mp4")],
                                 l2_context=[EvidenceRef("r3", "json", "stage2/evidence/c.json")],
                                 l3_global=[EvidenceRef("r4", "json", "stage1/manifest.json")],
                                 context_bundle_id="ctx_1")
        self.ctx = ContextBundle("ctx_1", TimeRange(0.0, 40.0), metadata={"transcript_available": True})

    def test_rule_engine_and_router(self):
        from behavior_engine.core.schemas import ReasonerInput
        from behavior_engine.stage3.reasoners import LocalVLMReasoner
        payload = ReasonerInput(self.cluster, [self.event], self.pack, self.ctx, None,
                                {"schema_version": "2.0", "available_modalities": ["face_motion", "optical_flow"]})
        rule = RuleEngineReasoner(self.cfg)
        out = rule.reason(payload)
        self.assertEqual(out.assessments[0].status, "artifact")
        self.assertTrue(out.counter_evidence)
        self.assertEqual(out.assessments[0].confidence, None)
        self.assertTrue(out.evidence_quality.warnings)
        llm = LocalLLMReasoner(self.cfg)
        self.assertFalse(llm.available)
        router = ModelRouter(self.cfg, local_llm=llm)
        decision = router.decide(payload, out)
        self.assertEqual(decision["route"], "rule")

        # Uncertain single-channel event should route to Codex when enabled.
        uncertain = AtomicEvent("at_2", "p1", 0, "face_motion", "face_smile",
                                onset_sec=1.0, apex_sec=1.1, offset_sec=1.2, detector_id="test.v1",
                                complete_shape=True, quality_score=0.9,
                                features={"baseline_median": 0.05, "delta_peak_abs": 0.2,
                                          "baseline_reliability": 0.9, "baseline_n": 30})
        payload2 = ReasonerInput(self.cluster, [uncertain], self.pack, self.ctx, None,
                                 {"schema_version": "2.0", "available_modalities": ["face_motion"]})
        out2 = rule.reason(payload2)
        self.assertEqual(out2.assessments[0].status, "uncertain")
        dec2 = ModelRouter(self.cfg).decide(payload2, out2)
        self.assertEqual(dec2["route"], "codex")

    def test_codex_bridge_export_validate_import(self):
        with tempfile.TemporaryDirectory() as td:
            v2 = Path(td) / "v2"
            q = v2 / "review_queue"
            bridge = CodexBridge(q, v2, self.cfg)
            self.assertTrue((q / "REVIEW_GUIDE.md").is_file())
            self.assertTrue((q / "AGENTS.md").is_file())
            from behavior_engine.core.schemas import ReasonerInput, ReasonerOutput, Assessment, Observation
            rule_out = ReasonerOutput(
                cluster_id="cluster_1", reasoner_id="rule_engine.v1",
                observations=[Observation("brow movement", ["r1"], [1.1])],
                assessments=[Assessment("candidate", "uncertain", "uncertain", ["r1"])],
                counter_evidence=[],
                review_status="rule_reviewed")
            task = bridge.export_task(self.cluster, [self.event], self.pack, self.ctx, rule_out,
                                      {"schema_version": "2.0"}, ["uncertain_candidate_export_codex"])
            self.assertTrue((q / "pending" / "review_cluster_1.json").is_file())
            self.assertIn("r1", task["allowed_evidence_refs"])
            # invalid result -> rejected
            write_json(q / "completed" / "review_cluster_1.json", {"task_id": "review_cluster_1",
                                                                   "event_id": "cluster_1", "summary": "x"})
            rejected = bridge.import_completed()
            self.assertEqual(rejected, [])
            self.assertTrue(list((q / "rejected").glob("*.errors.json")))
            # valid result -> imported
            # re-export overwrites pending task if needed
            task = bridge.export_task(self.cluster, [self.event], self.pack, self.ctx, rule_out,
                                      {"schema_version": "2.0"}, ["uncertain_candidate_export_codex"])
            valid = {
                "task_id": "review_cluster_1", "event_id": "cluster_1",
                "summary": "visible brow motion; context insufficient",
                "observations": [{"text": "brow lower in keyframe", "evidence_refs": ["r1"], "timestamps_sec": [1.1]}],
                "assessments": [{"label": "candidate_brow_action", "explanation": "visible short brow motion",
                                 "status": "probable", "evidence_refs": ["r1"], "alternative_explanations": ["lighting"]}],
                "counter_evidence": [{"description": "single frame crop", "evidence_refs": ["r1"],
                                      "alternative_explanation": "compression artifact"}],
                "evidence_limitations": ["no raw video direct read"],
                "data_version": {"schema_version": "2.0"},
            }
            write_json(q / "completed" / "review_cluster_1.json", valid)
            imp = bridge.import_completed()
            self.assertEqual(len(imp), 1)
            self.assertEqual(imp[0]["output"].review_status, "codex_reviewed")
            self.assertEqual(imp[0]["output"].assessments[0].status, "probable")
            self.assertTrue((v2 / "stage3" / "codex_imported" / "review_cluster_1.validated.json").is_file())


class ModelManagerAndBenchmarkTests(unittest.TestCase):
    def test_model_manager_serial_and_fallback(self):
        cfg = load_config()
        mm = ModelManager(cfg)
        live = {"count": 0, "max": 0, "closed": 0}
        class Fake:
            def __init__(self, device, oom=False, fail=False):
                self.device, self.oom, self.fail = device, oom, fail
                live["count"] += 1
                live["max"] = max(live["max"], live["count"])
            def __call__(self):
                if self.fail:
                    raise RuntimeError("CUDA out of memory")
                return f"ok:{self.device}"
            def close(self):
                live["closed"] += 1
                live["count"] -= 1
        def loader(device="cpu", dtype="fp16"):
            return Fake(device, fail=(device != "cpu"))
        out = mm.run("m1", loader, lambda b: b(), requires_gpu=True)
        self.assertEqual(out, "ok:cpu")  # GPU OOM -> CPU fallback
        self.assertTrue(any(r["event"] == "run_failed_fallback_cpu" for r in mm.audit))
        self.assertEqual(live["max"], 1)
        self.assertEqual(live["count"], 0)

    def test_benchmark_and_ablation(self):
        cfg = load_config()
        levels = ablation_configs(cfg)
        self.assertEqual(len(levels), 7)
        self.assertTrue(levels[0][1]["triggers"]["face"]["enabled"])
        self.assertFalse(levels[0][1]["triggers"]["optical_flow"]["enabled"])
        self.assertTrue(levels[-1][1]["reasoning"]["codex_review_enabled"])
        pred = {"duration_sec": 60.0, "atomic_events": [
            {"event_id": "p1", "onset_sec": 9.9, "apex_sec": 10.05, "offset_sec": 10.2},
            {"event_id": "p2", "onset_sec": 20.0, "apex_sec": 20.1, "offset_sec": 20.2}],
            "assessments": [{"label": "x", "explanation": "visible motion"}]}
        gt = {"duration_sec": 60.0, "atomic_events": [
            {"event_id": "g1", "onset_sec": 10.0, "apex_sec": 10.1, "offset_sec": 10.3}],
            "assessments": [{"label": "x", "explanation": "visible motion"}]}
        m = evaluate_predictions(pred, gt)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["recall"], 1.0)
        self.assertLess(m["precision"], 1.0)
        self.assertEqual(m["unsupported_inference_ratio"], 0.0)
        wins = sample_negative_windows([(10.0, 11.0)], 60.0, window_sec=5.0, n=4, seed=1)
        self.assertTrue(wins)
        for w in wins:
            self.assertTrue(w["end_sec"] + 1.0 <= 10.0 or w["start_sec"] - 1.0 >= 11.0)
        summary = summarize_negative_sampling({"video_meta": {"duration_sec": 60.0},
                                               "event_clusters": [{"time_range": {"start_sec": 10.0, "end_sec": 11.0}}]})
        self.assertGreaterEqual(summary["n_negative_windows"], 1)


class EndToEndTests(unittest.TestCase):
    def test_stage1_to_stage4_smoke(self):
        from behavior_engine.pipeline_runner import run_pipeline
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "clip.mp4"
            _make_video(video, 1.0, audio=True)
            cfg = load_config()
            cfg["tracking"]["enabled"] = False
            cfg["macro_expression"]["enabled"] = False
            cfg["pose"]["enabled"] = False
            cfg["hands"]["enabled"] = False
            res = run_pipeline(video, cfg, output_root=root / "outputs", force=True)
            self.assertTrue(res["ok"], res.get("error"))
            v2 = Path(res["v2_root"])
            for rel in ["stage1/frame_features.jsonl", "stage1/video_meta.json", "stage1/baseline.json" if False else "stage2/baseline.json",
                        "stage2/atomic_events.jsonl", "stage2/event_clusters.jsonl",
                        "stage2/evidence_packs.jsonl", "stage2/temporal_event_graph.json",
                        "stage3/reasoner_outputs.jsonl", "stage3/assessments.jsonl",
                        "stage4/timeline.json", "stage4/report.md", "stage4/report.html",
                        "stage4/observations.json", "stage4/assessments.json", "stage4/rejected_events.json"]:
                self.assertTrue((v2 / rel).is_file(), rel)
            self.assertIn("时间戳索引", (v2 / "stage4" / "report.md").read_text(encoding="utf-8"))
            self.assertIn("<!doctype html>", (v2 / "stage4" / "report.html").read_text(encoding="utf-8").lower())
            # stage1 cache reuse on rerun
            res2 = run_pipeline(video, cfg, output_root=root / "outputs", stages=[1], force=False)
            self.assertTrue(res2["stages"]["stage1"]["cached"])

    def test_stage2_to_stage4_codex_roundtrip(self):
        from behavior_engine.stage2.runner import run_stage2
        from behavior_engine.stage3.runner import run_stage3
        from behavior_engine.stage4.runner import run_stage4
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "demo.mp4"
            _make_video(video, 2.0, audio=True)
            v2 = root / "outputs" / "demo" / "v2"
            s1 = v2 / "stage1"
            s1.mkdir(parents=True)
            rows = _rows_with_spikes()
            # Single-channel face-only event: remove flow spikes so router sends uncertain event to Codex.
            for r in rows:
                for k in list(r.keys()):
                    if k.startswith("raw_flow_") and "brow_left" not in k:
                        r[k] = None
                r["raw_flow_motion_mean"] = None
                r["raw_flow_motion_max"] = None
                r["raw_flow_symmetry_abs"] = None
                r["raw_speech_mask_global"] = 0
            write_jsonl(s1 / "frame_features.jsonl", rows)
            (s1 / "transcript.jsonl").write_text("", encoding="utf-8")
            (s1 / "person_tracks.jsonl").write_text("", encoding="utf-8")
            (s1 / "pose_observations.jsonl").write_text("", encoding="utf-8")
            (s1 / "hand_observations.jsonl").write_text("", encoding="utf-8")
            (s1 / "audio_features.jsonl").write_text("", encoding="utf-8")
            write_json(s1 / "video_meta.json", {"source_path": str(video), "duration_sec": 2.0,
                                                "width": 320, "height": 240, "fps_nominal": 30.0,
                                                "is_vfr": False})
            write_json(s1 / "shots.json", [{"shot_id": 0, "time_range": {"start_sec": 0.0, "end_sec": 2.0},
                                            "start_frame": 0, "end_frame": 60, "cut_score": None, "source": "auto"}])
            write_json(s1 / "manifest.json", {
                "stage": "stage1", "run_id": "2.0", "status": "completed", "fingerprint": "x",
                "data_version": {"schema_version": "2.0", "pipeline_version": "2.0.0.dev0",
                                 "created_at": "2026-01-01T00:00:00+00:00", "source_sha256": "synthetic"},
                "inputs": {"source_path": str(video)},
                "outputs": {"frame_features": "stage1/frame_features.jsonl", "video_meta": "stage1/video_meta.json"},
                "metadata": {"fps_nominal": 30.0, "backend": {
                    "face": {"backend": "synthetic"}, "optical_flow": {"available": True},
                    "pose": {"backend": "unavailable"}, "hands": {"backend": "unavailable"},
                    "audio": {"available": True, "transcript": {"available": False}}}},
                "errors": [], "started_at": None, "finished_at": None, "metadata_extra": {}})
            cfg = load_config()
            cfg["stage2"]["baseline_min_samples"] = 4
            r2 = run_stage2("demo", cfg, output_root=root / "outputs", force=True)
            self.assertGreater(r2["manifest"]["metadata"]["atomic_events"], 0)
            r3 = run_stage3("demo", cfg, output_root=root / "outputs", force=True)
            self.assertGreater(r3["manifest"]["metadata"]["clusters_reviewed"], 0)
            self.assertIn("codex", r3["manifest"]["metadata"]["routes"])
            q = v2 / "review_queue"
            pending = sorted((q / "pending").glob("*.json"))
            self.assertTrue(pending)
            task = read_json(pending[0])
            valid = {
                "task_id": task["task_id"], "event_id": task["event_id"],
                "summary": "single channel brow candidate; limited evidence",
                "observations": [{"text": "local brow deviation", "evidence_refs": [], "timestamps_sec": [1.1]}],
                "assessments": [{"label": "uncertain_face_candidate", "explanation": "single channel candidate",
                                 "status": "uncertain", "evidence_refs": [], "alternative_explanations": ["artifact"]}],
                "counter_evidence": [], "evidence_limitations": ["single channel"],
                "data_version": {"schema_version": "2.0"},
            }
            # Ensure evidence refs validation can be exercised if present.
            write_json(q / "completed" / f"{task['task_id']}.json", valid)
            r3b = run_stage3("demo", cfg, output_root=root / "outputs", force=False)
            self.assertFalse(r3b["cached"])  # completed file changes fingerprint
            outputs = read_jsonl(v2 / "stage3" / "reasoner_outputs.jsonl")
            self.assertTrue(any(o["review_status"] == "codex_reviewed" for o in outputs))
            r4 = run_stage4("demo", cfg, output_root=root / "outputs", force=True)
            self.assertTrue((v2 / "stage4" / "report.md").is_file())
            self.assertTrue((v2 / "stage4" / "report.html").is_file())


if __name__ == "__main__":
    unittest.main()
