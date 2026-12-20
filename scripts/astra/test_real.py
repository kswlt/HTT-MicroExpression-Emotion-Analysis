"""Integrity and observed regression guards, not a labeled benchmark."""
import json
import unittest
import sys
from pathlib import Path
from tracks import read,sha
from temporal import check

OUT=Path(sys.argv.pop(1)) if __name__=="__main__" and len(sys.argv)>1 else Path("outputs/astra")

def data(name):
    return json.loads((OUT/(name+".json")).read_text())

class Evidence(unittest.TestCase):
    def test_au(self):
        a=read(OUT/"ls5.jsonl")
        self.assertEqual(len(a),2717)
        for r in a:
            self.assertEqual(r["frame"],round(25*r["pts"]))
            if r["gate"]!="eligible":
                self.assertIsNone(r["ls5"])
            elif r["ls5"]:
                self.assertEqual(len(r["ls5"]["raw"]),12)
                self.assertNotIn("AU45",r["ls5"]["intensity"])
        q=data("paired")
        self.assertGreaterEqual(q["ls5"]["valid"],q["legacy"]["valid"])
        p=q["legacy+ls5"]
        self.assertLess(p["ls5"]["bridge_px_p50_p95_p99"][1],p["legacy"]["bridge_px_p50_p95_p99"][1])

    def test_mismatch(self):
        r=read(OUT/"ls5.jsonl")[0]
        for k in ("frame","pts","person_id"):
            with self.assertRaises(ValueError):
                check(r,dict(r,**{k:None}))

    def test_ablation(self):
        rows=read(OUT/"dynamic.jsonl")
        self.assertEqual(len(rows),23)
        self.assertEqual(sum(bool(x["missing"]) for x in rows),3)
        for x in rows:
            if x["missing"]:
                self.assertNotIn("live",x)
                continue
            for k in ("live","reverse","frozen","mouth_fixed"):
                self.assertAlmostEqual(sum(x[k]["scores"].values()),1,places=5)

    def test_lifts(self):
        events=data("temporal")
        self.assertEqual(events["track"],sha(OUT/"ls5.jsonl"))
        self.assertEqual([x["side"] for x in events["lifts"]],["left","left"])
        for x,t in zip(events["lifts"],[805.4,808.8]):
            self.assertLessEqual(abs(x["apex"]-t),.21)
            self.assertGreater(len(x["hand_support"]),1)
            self.assertTrue(x["complete"])
        for s in events["spots"]:
            if s["convergent"]:
                self.assertFalse(s["confounds"])
                self.assertGreater(s["independent_delta"],0)
                self.assertGreater(s["contrast"],0)

    def test_no_face_filling(self):
        peers=read(OUT/"peers.jsonl")
        self.assertEqual(len(peers),2717)
        self.assertTrue(all(not r["pair"] for r in peers if 809.08<=r["pts"]<=811.72))
        self.assertEqual(data("texture")["peers"],sha(OUT/"peers.jsonl"))

    def test_review_only(self):
        answers=read(OUT/"fusion.jsonl")
        self.assertEqual(len(answers),7)
        self.assertTrue(all(r["review"]=="unverified" and r["finish"]=="stop" for r in answers))

if __name__=="__main__":
    unittest.main()
