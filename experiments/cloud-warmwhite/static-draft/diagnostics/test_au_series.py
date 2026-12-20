import itertools
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

from au_series import from_bundle, make_series

BUNDLE = Path(__file__).resolve().parents[2] / "V4.4-单片验证报告与证据.zip"
ACTOR = "scoped_p_s002_mp001"


class Contract(unittest.TestCase):
    def test_actual_huang_retains_all_peaks_leaves_yaw_holes(self):
        series=from_bundle(BUNDLE,ACTOR,2)
        with ZipFile(BUNDLE) as z:
            real=[r for ln in z.read("aus/face_au.jsonl").splitlines()
                  if (r:=json.loads(ln))["actor_id"]==ACTOR]
        measured=[r for r in series if r["intensity_0_to_5"] is not None]
        self.assertEqual(len(series),189)
        self.assertEqual(len(measured),106)
        self.assertEqual({r["source_frame"]:r["intensity_0_to_5"] for r in measured},
                         {r["source_frame"]:r["intensity_0_to_5"] for r in real})
        blank=[r for r in series if r["intensity_0_to_5"] is None]
        self.assertEqual(len(blank),83)
        self.assertEqual({r["status"] for r in blank},{"face_yaw_outside_gate"})
        runs=[list(chunk) for missing,chunk in itertools.groupby(
            series,key=lambda row:row["intensity_0_to_5"] is None) if missing]
        bounded=[run for run in runs if run[0] is not series[0] and run[-1] is not series[-1]]
        largest=max(bounded,key=len)
        self.assertEqual([r["source_frame"] for r in largest],list(range(1777,1798)))
        series_by_frame={r["source_frame"]:r for r in series}
        self.assertFalse(series_by_frame[1798]["join_previous"])
        self.assertTrue(series_by_frame[1799]["join_previous"])

    def test_eye_catching_synthetic_spike_not_averaged_or_carried(self):
        expected=[dict(shot_id=0,source_frame=i,pts_sec=i/30,faces=0 if i==2 else 1)
                  for i in range(5)]
        base=[dict(r,actor_id="A") for r in expected]
        audit=[dict(base[0],status="measured"),dict(base[1],status="measured"),
               dict(base[3],status="face_yaw_outside_gate"),dict(base[4],status="measured")]
        vals=[dict(base[i],intensity_0_to_5={"AU25":v}) for i,v in ((0,.13),(1,4.9876),(4,.4))]
        output=make_series(expected,audit,vals,"A",0)
        self.assertEqual([r["intensity_0_to_5"] for r in output],
                         [{"AU25":.13},{"AU25":4.9876},None,None,{"AU25":.4}])
        self.assertEqual([r["join_previous"] for r in output],[False,True,False,False,False])
        self.assertEqual(output[2]["status"],"no_face_detected")
        self.assertEqual(output[3]["status"],"face_yaw_outside_gate")
        with self.assertRaisesRegex(ValueError,"measured rows disagree"):
            make_series(expected,audit,vals+[dict(base[3],intensity_0_to_5={"AU25":0})],"A",0)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            make_series(expected,audit,vals+[vals[0]],"A",0)
        with self.assertRaisesRegex(ValueError,"PTS mismatch"):
            make_series(expected,audit,[dict(vals[0],pts_sec=.001)]+vals[1:],"A",0)


if __name__=="__main__":
    unittest.main()
