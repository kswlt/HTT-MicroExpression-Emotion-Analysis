"""Invariants for the Huang V5 95.57 s rework. Run after `python -m scripts.v5_huang.pipeline analyze`."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v5_huang.config import load_all  # noqa: E402
from scripts.v5_huang.data import HuangData  # noqa: E402


class HuangV5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all(); cls.data = HuangData(cls.cfg)
        cls.out = ROOT / cls.cfg["analysis"]["output_dir"]
        cls.timeline = json.loads((cls.out / "timeline.json").read_text(encoding="utf-8"))
        cls.events = {e["event_id"]: e for e in json.loads((cls.out / "events.json").read_text(encoding="utf-8"))}
        cls.smiles = json.loads((cls.out / "smile_events.json").read_text(encoding="utf-8"))
        cls.cons = json.loads((cls.out / "consistency_checks.json").read_text(encoding="utf-8"))

    def test_same_cut_and_duration(self):
        self.assertEqual(self.timeline["total_frames"], 2867)
        self.assertAlmostEqual(self.timeline["duration_s"], 95.566667, places=5)
        self.assertEqual(len(self.timeline["cuts"]), 10)
        self.assertEqual(len([c for c in self.timeline["cuts"] if c[2] > 1]), 5)
        self.assertEqual(len(self.timeline["beats"]), 71)
        self.assertEqual(len(self.timeline["cards"]), 28)
        self.assertEqual(self.timeline["cards"][0]["n"], 0)

    def test_two_smiles_split(self):
        self.assertEqual(len(self.smiles), 2)
        A = self.data.a
        self.assertAlmostEqual(float(A["smile"][923]), 0.9559, places=3)
        self.assertAlmostEqual(float(A["smile"][940]), 0.290, places=2)
        self.assertAlmostEqual(float(A["smile"][946]), 0.915, places=2)
        self.assertEqual(self.events["H03_two_smiles"]["measurements"]["gap_frames"], 23)
        self.assertEqual(self.smiles[0]["trough_frame"], 940)
        self.assertEqual(self.events["H03_two_smiles"]["derived_from"], ["H01_dui_smile", "H02_yeshi_smile"])

    def test_long_close_raw(self):
        A = self.data.a
        close = list(range(1204, 1213))
        self.assertTrue(all(A["blink"][f] >= 0.69 for f in close))
        self.assertLess(A["blink"][1213], 0.50)
        self.assertTrue(all(A["smile"][f] < 0.001 for f in close))
        self.assertEqual(self.events["H04_long_close"]["measurements"]["close_frames"], 9)
        self.assertTrue(self.events["H04_long_close"]["fer_conflict"])

    def test_fer_disgust_outlier_flagged(self):
        e = self.events["H09_fer_disgust"]
        m = e["measurements"]
        self.assertGreater(m["frame_1158"]["fer_disgust_pct"], 60)
        self.assertGreater(m["frame_1454"]["fer_disgust_pct"], 60)
        self.assertTrue(self.data.qok[1158] and self.data.qok[1454])
        self.assertTrue(e["fer_conflict"])
        self.assertIn("不一致", e["candidate_label"])

    def test_lowq_not_primary(self):
        self.assertFalse(bool(self.data.qok[697]))
        self.assertEqual(self.events["H10_paper_smile_lowq"]["evidence_quality"], "低（门控）")
        self.assertNotIn(697, [s["apex"] for s in self.smiles])
        self.assertTrue(all(s["start"] > 697 for s in self.smiles))

    def test_copy_corrections(self):
        cards = {(c["kind"], c["src"]): c for c in self.timeline["cards"]}
        c923 = cards[(5, 923)]
        self.assertIn("FER 参考", c923["headline"])
        self.assertIn("0.956", c923["l1"]); self.assertIn("0.290", c923["l1"]); self.assertIn("0.915", c923["l1"])
        self.assertIn("23 帧", c923["l2"])
        self.assertIn("FER 参考", cards[(3, 1211)]["headline"])
        self.assertIn("1.2 dB", cards[(0, 1491)]["l1"])
        self.assertNotIn("2 分贝", cards[(0, 1491)]["l1"])
        self.assertNotIn("喜悦分没动", c923["headline"])

    def test_consistency_and_validation(self):
        self.assertEqual(self.cons["failed"], 0)
        self.assertGreaterEqual(self.cons["passed"], 21)
        v = self.out / "validation_report.json"
        if v.exists():
            rep = json.loads(v.read_text(encoding="utf-8"))
            self.assertEqual(rep["summary"]["fail"], 0)
            self.assertGreaterEqual(rep["summary"]["pass"], 30)

    def test_baseline_states(self):
        b = json.loads((self.out / "baseline.json").read_text(encoding="utf-8"))
        for k in ["quiet_listen", "ordinary_answer", "stable_neutral", "big_laugh", "head_down", "frontal", "profile"]:
            self.assertGreaterEqual(b["states"][k]["frames_n"], 20)
            self.assertFalse(b["states"][k]["fallback"])
        self.assertNotIn("slight_smile", b["states"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

