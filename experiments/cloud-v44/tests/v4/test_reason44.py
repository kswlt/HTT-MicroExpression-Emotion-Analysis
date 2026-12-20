import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

from behavior_engine.v4.reason44 import summarize, acoustic_summary, audio_prosody, main
from behavior_engine.v4.local_reason44 import select


class EvidenceReasonTest(unittest.TestCase):
    def test_only_matching_actor_and_shot_plus_temporal_reference(self):
        motion = [{"actor_id": "a", "shot_id": 2, "kind": "head_turn_return_candidate",
                   "start_s": 1., "end_s": 1.8, "source_frames": [30,54], "event_id":"e1"}]
        au = [{"actor_id": "b", "shot_id": 2, "pts_sec": t, "source_frame": int(t*30),
               "intensity_0_to_5": {"AU12": 2, "invalid": 5}} for t in (1.2,1.5)]
        vad = [{"start_sec": .6, "end_sec": 2.}]
        asr = [{"start_sec": 1., "end_sec": 1.8, "text":"转录", "speaker_id":"untrusted"}]
        rows = summarize(motion,au,vad,asr,[],1.,2.)
        self.assertEqual([r["actor_id"] for r in rows], [None,"a","b"])
        g,a,b=rows
        self.assertEqual(g["model_observations"][1]["speaker_id"],None)
        self.assertEqual(a["related_evidence"][0]["relation"],"time_overlap_only")
        self.assertEqual(a["direct_observations"][0]["observation_id"],"e1")
        self.assertFalse(a["model_observations"])
        self.assertEqual(b["model_observations"][0]["label"],"AU12")
        self.assertFalse(b["direct_observations"])

    def test_bilateral_takes_precedence_only_on_same_track(self):
        a={"actor_id":"a","shot_id":0,"start_s":1., "end_s":1.8}
        events=[dict(a,kind="lateral_wrist_sweep_projection"),
                dict(a,kind="bilateral_wrist_opening_projection"),
                dict(a,actor_id="b",kind="lateral_wrist_sweep_projection")]
        rows=summarize(events,[],[],[],[],1,2)
        self.assertEqual([x["direct_observations"][0]["label"] for x in rows],
                         ["bilateral_wrist_opening_projection","lateral_wrist_sweep_projection"])
        self.assertEqual(len(rows[0]["direct_observations"]),1)

    def test_acoustic_measures_are_mixed_and_not_identity(self):
        blocks=[{"start_s":i*.1,"end_s":(i+1)*.1,"rms_dbfs":-30+i,"clip_fraction":0} for i in range(10)]
        summary=acoustic_summary(blocks,0,1)
        self.assertEqual(summary["rms_median_dbfs"], -25.5)
        self.assertEqual(summary["rms_p90_minus_p10_db"], 7.2)
        self.assertEqual(summary["scope"],"global_mixed_audio")
        self.assertIsNone(acoustic_summary(blocks,.0,.3))

    def test_trimmed_pcm_offset_and_amplitude(self):
        from array import array
        ffprobe=json.dumps({"streams":[{"codec_type":"video","start_time":"0.2"},
                                         {"codec_type":"audio","start_time":"0.3"}]}).encode()
        with patch("subprocess.check_output",side_effect=[ffprobe,array("h",[3276,-3276]*1600).tobytes()]):
            blocks=audio_prosody(Path("unused"))
        self.assertAlmostEqual(blocks[0]["start_s"],.1)
        self.assertAlmostEqual(blocks[0]["rms_dbfs"],-20,places=2)

    def test_local_rank_rejects_invented_output(self):
        with patch("subprocess.run",return_value=SimpleNamespace(stdout="1 [end of text]\n", stderr="")):
            self.assertEqual(select(["证据一","证据二"], "localbin", "model")[0],1)
        with patch("subprocess.run",return_value=SimpleNamespace(stdout="1 额外假设", stderr="")):
            with self.assertRaises(ValueError):
                select(["证据一","证据二"], "localbin", "model")

    def test_closing_gap_or_mismatched_source_abstains(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            video=root/"video"
            video.write_bytes(b"one")
            (root/"manifest.json").write_text(json.dumps({"source_sha256":"wrong"}))
            with self.assertRaisesRegex(ValueError,"does not match"):
                main(["--video",str(video),"--artifact-dir",str(root),"--output",str(root/"out"),
                      "--start","0","--end","2"])
            self.assertFalse((root/"out").exists())
