"""Fast invariants for the V5 test edit. Run after `python -m scripts.v5.pipeline analyze`."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v5.config import load_all  # noqa: E402
from scripts.v5.data import V5Data  # noqa: E402


class V5CoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.data = V5Data(cls.cfg)
        cls.out = ROOT / cls.cfg["analysis"]["output_dir"]
        cls.events = {e["event_id"]: e for e in json.loads((cls.out / "events.json").read_text(encoding="utf-8"))}
        cls.smiles = {s["event_id"]: s for s in json.loads((cls.out / "smile_events.json").read_text(encoding="utf-8"))}
        cls.timeline = json.loads((cls.out / "timeline.json").read_text(encoding="utf-8"))
        cls.ranking = json.loads((cls.out / "event_ranking.json").read_text(encoding="utf-8"))
        cls.consistency = json.loads((cls.out / "consistency_checks.json").read_text(encoding="utf-8"))

    def test_baseline_counts(self):
        b = json.loads((self.out / "baseline.json").read_text(encoding="utf-8"))
        for k in ["quiet_listen", "ordinary_answer", "stable_neutral", "big_laugh", "slight_smile", "head_down", "frontal", "profile"]:
            self.assertIn(k, b["states"])
            self.assertGreaterEqual(b["states"][k]["frames_n"], 20)
            self.assertFalse(b["states"][k]["fallback"])

    def test_core_timings(self):
        self.assertEqual(self.events["E02_long_close"]["measurements"]["pre_cut_frames"], 31)
        self.assertEqual(self.events["E01_short_close"]["measurements"]["close_frames"], 6)
        self.assertAlmostEqual(self.events["E03_complex_smile"]["measurements"]["eye_to_smile_lag"], 0.70, places=2)
        self.assertEqual(self.events["E03_complex_smile"]["measurements"]["cheek_available"], False)

    def test_fer_is_not_primary(self):
        self.assertTrue(self.events["E03_complex_smile"]["fer_conflict"])
        self.assertNotEqual(self.events["E03_complex_smile"]["candidate_label"], "明显笑意")
        self.assertGreater(self.events["E03_complex_smile"]["measurements"]["fer_happy_peak_pct"], 95)
        self.assertLess(self.events["E03_complex_smile"]["measurements"]["smile_peak"], 0.60)
        # Explicit smoking gun: raw FER at 43.633 vs MediaPipe smile.
        self.assertGreater(self.data.fer_display[1309, 3], 0.98)
        self.assertLess(self.data.a["smile"][1309], 0.25)

    def test_complex_vs_obvious_structure(self):
        c = self.events["E03_complex_smile"]["measurements"]
        o = self.events["E05_contrast_laugh"]["measurements"]
        self.assertLess(c["smile_peak"], o["smile_peak"])
        self.assertLess(c["jaw_at_apex"], o["jaw_at_apex"])
        self.assertGreater(c["press_peak"], o["press_at_apex"])
        self.assertTrue(c["eye_to_smile_lag"] > 0.15)
        self.assertLess(o["blink_at_apex"], 0.30)

    def test_split_values_are_real(self):
        m = self.events["E06_compare"]["measurements"]
        a = self.data.a
        self.assertAlmostEqual(m["left_1309"]["smile"], float(a["smile"][1309]), places=4)
        self.assertAlmostEqual(m["right_2368"]["smile"], float(a["smile"][2368]), places=4)
        self.assertNotEqual(round(m["left_1309"]["press"], 2), round(m["right_2368"]["press"], 2))

    def test_timeline_and_audio_length(self):
        self.assertTrue(20 <= self.timeline["duration_s"] <= 40)
        self.assertEqual(self.timeline["total_frames"], 619)
        blocks = self.timeline["blocks"]
        self.assertEqual(blocks[0]["out_start"], 0)
        self.assertEqual(blocks[-1]["out_end"], self.timeline["total_frames"])
        for a, b in zip(blocks, blocks[1:]):
            self.assertEqual(a["out_end"], b["out_start"])
        self.assertEqual(blocks[3]["kind"], "slow")
        self.assertEqual(blocks[3]["repeat"], 2)
        self.assertEqual(self.timeline["blocks"][-2]["kind"], "compare")

    def test_no_blocking_consistency_failures(self):
        self.assertEqual(self.consistency["failed"], 0)
        self.assertGreaterEqual(self.consistency["passed"], 25)
        self.assertEqual(self.ranking[0]["event_id"], "E05_contrast_laugh")
        for x in self.ranking:
            self.assertNotIn("probability", x["note"])

    def test_copy_uses_measured_values(self):
        txt = " ".join(b["copy"].get("l1", "") + b["copy"].get("l2", "") for b in self.timeline["blocks"])
        for needle in ["0.70", "0.57", "0.45", "0.22", "0.83", "0.36"]:
            self.assertIn(needle, txt)
        self.assertNotIn("99.1%", txt)
        self.assertNotIn("喜悦", txt)
        self.assertTrue(any("谈没谈过" in b["copy"].get("l2", "") for b in self.timeline["blocks"]))

    def test_action_bars_do_not_overlap_labels(self):
        # Regression for a real layout bug: bars started at x=160 while 4-char labels at 29px ran to ~172.
        from PIL import ImageFont
        labels = ["嘴角上提", "眼周收紧", "双唇压紧", "闭眼", "下颌张开", "眉间收缩", "左右差异"]
        f = ImageFont.truetype(self.cfg["typography"]["sans"], self.cfg["typography"]["sizes"]["action_label"])
        f.set_variation_by_axes([580])
        label_end = 55 + max(f.getlength(x) for x in labels)
        bar_start = self.cfg["layout"]["bar_x"][0]
        self.assertGreaterEqual(bar_start - label_end, 8.0)
        self.assertGreaterEqual(self.cfg["layout"]["bar_x"][1] - bar_start, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
