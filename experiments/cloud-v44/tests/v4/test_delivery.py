import tempfile
import unittest
from pathlib import Path

from behavior_engine.v4 import delivery


class DeliveryTests(unittest.TestCase):
    def test_escapes_caption_tags_and_line_breaks(self):
        line = delivery._ass_line(0, 1, 10, 50, "{\\pos(1,1)}\nNext")
        self.assertEqual(line.count("\n"), 1)
        self.assertIn("｛＼pos(1,1)｝ Next", line)

    def test_precision_timestamps_carry_over(self):
        self.assertEqual(delivery._stamp(59.999), "0:01:00.00")

    def test_html_escapes_external_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            delivery._html(p,[],{},[{"start_sec":0,"text":"<script>BAD</script>"}], True, False, [])
            html = (p/"review.html").read_text()
            self.assertIn("&lt;script&gt;BAD",html)
            self.assertNotIn("<script>BAD",html)

    def test_au_only_supports_documented_intensity_subset(self):
        from behavior_engine.v4.au import AU_INTENSITY, REQUESTED
        self.assertEqual(len(AU_INTENSITY),12)
        self.assertEqual(set(REQUESTED)-set(AU_INTENSITY),{7,10,14,23,24,45})

    def test_audio_context_does_not_assign_speaker(self):
        from behavior_engine.v4.audio import contextualize
        e = {"start_s":2,"end_s":3,"person_speech_states":["unknown"]}
        contextualize([e],[{"start_sec":1,"end_sec":4}],[])
        self.assertTrue(e["global_speech_overlap"])
        self.assertEqual(e["person_speech_states"],["unknown"])
