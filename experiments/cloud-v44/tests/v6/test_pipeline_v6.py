import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.v6.astra import RESPONSE_SCHEMA, estimate_input_tokens, validate_astra_result
from scripts.v6.config import load_yaml, stable_json_sha, write_json
from scripts.v6.events import compute_after_speech_mask, detect_spikes, group_events, macro_context_for_range
from scripts.v6.features import compute_baselines, compute_dual_track, quality_gate, read_frame_metrics_csv
from scripts.v6.report import build_report


class PipelineV6Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_yaml("configs/pipeline.yaml")

    def test_config_defaults(self):
        self.assertEqual(self.cfg["astra"]["model"], "gpt-6.3-astra")
        self.assertTrue(self.cfg["astra"]["use_batch_api"])
        self.assertEqual(self.cfg["triggers"]["pad_before_sec"], 2.5)
        self.assertEqual(self.cfg["triggers"]["pad_after_sec"], 2.5)
        self.assertIn("browDown", self.cfg["triggers"]["delta_thresholds"])

    def test_quality_gate_invalid_reasons(self):
        yaw = np.array([0.0, 50.0, 0.0, 0.0])
        px = np.array([100.0, 100.0, 30.0, 100.0])
        blur = np.array([100.0, 100.0, 100.0, 2.0])
        det = np.array([True, True, True, True])
        valid, score, reasons = quality_gate(yaw, px, blur, det, self.cfg)
        self.assertEqual(valid.tolist(), [True, False, False, False])
        self.assertEqual(reasons, ["ok", "large_profile", "small_face", "blur"])
        self.assertEqual(score[1:].tolist(), [0.0, 0.0, 0.0])

    def test_dual_track_per_shot_baseline_and_velocity(self):
        n = 12
        raw = {"smile": np.full(n, 0.1), "yaw": np.zeros(n)}
        raw["smile"][0:6] = np.array([0.1, 0.1, 0.1, 0.2, 0.3, 0.1])
        raw["smile"][6:12] = np.array([0.2, 0.2, 0.2, 0.3, 0.4, 0.2])
        shot = np.array([0] * 6 + [1] * 6)
        valid = np.ones(n, dtype=bool)
        speech = np.zeros(n, dtype=bool)
        base = compute_baselines(raw, shot, valid, speech, ["smile", "yaw"], self.cfg)
        dual = compute_dual_track(raw, shot, valid, base, ["smile", "yaw"], self.cfg, 30.0)
        # Different per-shot baseline medians: shot0 calm median 0.1; shot1 valid fallback median 0.2.
        self.assertAlmostEqual(base["shots"]["0"]["baseline"]["smile"], 0.1)
        self.assertAlmostEqual(base["shots"]["1"]["baseline"]["smile"], 0.2)
        self.assertAlmostEqual(dual["delta"]["smile"][3], 0.1)
        self.assertAlmostEqual(dual["vel"]["smile"][3], 3.0)
        # Velocity never crosses shot boundary.
        self.assertTrue(np.isnan(dual["vel"]["smile"][6]))
        self.assertFalse(np.isnan(dual["delta"]["smile"][6]))

    def test_spike_on_add_oao_and_filters(self):
        fps = 30.0
        n = 240
        data = {k: np.zeros(n) for k in [
            "time_sec", "shot_id", "valid", "quality_score", "speech_mask",
            "delta_browDown", "vel_browDown", "macro_neutral_prob", "macro_happiness_prob"]}
        data["time_sec"] = np.arange(n) / fps
        data["valid"] = np.ones(n, dtype=bool)
        data["quality_score"] = np.full(n, 0.9)
        # Complete spike at frames 30-34 for browDown.
        data["delta_browDown"][29:36] = [0.0, 0.03, 0.09, 0.12, 0.11, 0.04, 0.0]
        # Compute velocity across the full frame array.
        data["vel_browDown"] = np.zeros(n)
        data["vel_browDown"][1:] = np.diff(data["delta_browDown"]) * fps
        # Single-frame noise spike at 60 for press: filtered by shape/peak frames.
        data["delta_press"] = np.zeros(n)
        data["delta_press"][60] = 0.5
        data["vel_press"] = np.zeros(n)
        data["vel_press"][1:] = np.diff(data["delta_press"]) * fps
        # Macro neutral 0.8 -> mismatch with browDown spike.
        data["macro_neutral_prob"] = np.full(n, 0.8)
        data["macro_happiness_prob"] = np.full(n, 0.1)
        data["shot_id"] = np.zeros(n, dtype=int)
        spikes = detect_spikes(data, self.cfg, fps)
        metrics = [s["metric"] for s in spikes]
        self.assertIn("browDown", metrics)
        self.assertNotIn("press", metrics)
        bd = next(s for s in spikes if s["metric"] == "browDown")
        self.assertLess(bd["onset"], bd["apex"])
        self.assertLess(bd["apex"], bd["offset"])
        events = group_events(spikes, data, self.cfg, fps)
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertTrue(ev["mismatch_flag"])
        self.assertEqual(ev["macro_context_hsemotion"]["top1"], "neutral")
        self.assertGreaterEqual(ev["time_range_sec"][1] - ev["time_range_sec"][0], 5.0 - 1e-6)
        self.assertLessEqual(ev["time_range_sec"][1] - ev["time_range_sec"][0], 10.0 + 1e-6)

    def test_speech_weight_reduces_lower_face(self):
        fps = 30.0
        n = 90
        data = {k: np.zeros(n) for k in ["time_sec", "shot_id", "valid", "quality_score", "speech_mask", "delta_smile", "vel_smile", "delta_browDown", "vel_browDown"]}
        data["time_sec"] = np.arange(n) / fps
        data["valid"] = np.ones(n, dtype=bool)
        data["quality_score"] = np.full(n, 0.9)
        data["speech_mask"] = np.ones(n, dtype=bool)
        for key in ("smile", "browDown"):
            data[f"delta_{key}"][20:27] = [0.0, 0.04, 0.12, 0.20, 0.18, 0.04, 0.0]
            data[f"vel_{key}"] = np.zeros(n)
            data[f"vel_{key}"][1:] = np.diff(data[f"delta_{key}"]) * fps
        spikes = detect_spikes(data, self.cfg, fps)
        smile = next(s for s in spikes if s["metric"] == "smile")
        brow = next(s for s in spikes if s["metric"] == "browDown")
        self.assertLess(smile["speech_weight"], 0.5)
        self.assertGreater(brow["speech_weight"], smile["speech_weight"])

    def test_after_speech_mask(self):
        mask = np.zeros(30, dtype=bool)
        mask[5:10] = True
        after = compute_after_speech_mask(mask, 30.0, 0.2)
        self.assertTrue(after[10:16].all())
        self.assertFalse(after[17:].any())

    def test_astra_schema_validation_and_dry_run(self):
        good = {
            "event_id": "evt_001", "is_false_positive": False, "confidence": 0.5,
            "trigger_interpretation": "x", "macro_micro_consistency": "uncertain",
            "mismatch_assessment": "x", "alternative_explanations": [],
            "conclusion": "x", "evidence_limitations": [], "review_notes": "x",
        }
        self.assertEqual(validate_astra_result(good), [])
        bad = dict(good)
        bad["is_false_positive"] = "no"
        self.assertTrue(validate_astra_result(bad))
        self.assertEqual(RESPONSE_SCHEMA["additionalProperties"], False)

    def test_report_folds_false_positive(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "events").mkdir()
            (out / "astra_results").mkdir()
            for idx, apex, fp in ((1, 2.0, False), (2, 5.0, True)):
                ev = {
                    "index": idx, "event_id": f"evt_{idx:03d}", "shot_id": 0,
                    "time_range_sec": [0.0, 5.0], "spike_time_range_sec": [apex, apex + 0.1],
                    "apex_time_sec": apex, "duration_ms": 100.0, "clip_duration_ms": 5000.0,
                    "is_speaking_at_apex": False,
                    "macro_context_hsemotion": {"top1": "neutral", "top1_prob": 0.7, "distribution": {"neutral": 0.7}, "n_frames": 3},
                    "triggered_peaks": [], "mismatch_flag": True, "face_quality_score": 0.9, "event_score": 2.0,
                    "files": {"clip": f"events/clip_{idx:03d}.mp4", "oao_strip": f"events/oao_strip_{idx:03d}.jpg", "event": f"events/event_{idx:03d}.json"},
                }
                write_json(out / "events" / f"event_{idx:03d}.json", ev)
                res = {
                    "event_id": ev["event_id"], "status": "ok", "model": "gpt-6.3-astra",
                    "result": {
                        "event_id": ev["event_id"], "is_false_positive": fp, "confidence": 0.8,
                        "trigger_interpretation": "t", "macro_micro_consistency": "contrast",
                        "mismatch_assessment": "m", "alternative_explanations": ["a"],
                        "conclusion": "c", "evidence_limitations": ["l"], "review_notes": "n",
                    },
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cached_tokens": 50},
                    "video_read_call": {"count": 1, "type": "oao_strip_image"},
                    "audit": {"mode": "dry_run", "model": "gpt-6.3-astra"},
                }
                write_json(out / "astra_results" / f"result_{idx:03d}.json", res)
            p = build_report(out, "demo", self.cfg)
            text = p.read_text(encoding="utf-8")
            self.assertIn("时间戳索引", text)
            self.assertIn("00:02.00", text)
            self.assertIn("假阳性附录", text)
            self.assertIn("<details>", text)
            # False positive event is folded out of the main table index row count, still present in appendix.
            main_part = text.split("## 假阳性附录")[0]
            self.assertIn("evt_001", main_part)
            self.assertNotIn("evt_002", main_part)
            self.assertIn("evt_002", text.split("## 假阳性附录")[1])


if __name__ == "__main__":
    unittest.main()
