import unittest
from behavior_engine.v4.fusion42 import evidence


def event(actor="left",shot=2,kind="brief_eye_closure"):
    return {"actor_id":actor,"shot_id":shot,"kind":kind,"start_s":1.5,"peak_s":1.6,"end_s":1.9}

def au(actor="left",shot=2,t=1.65,value=.2):
    return {"actor_id":actor,"shot_id":shot,"pts_sec":t,"source_frame":50,"intensity_0_to_5":{"AU12":value}}


class FusionTest(unittest.TestCase):
    def test_no_cross_person_or_time_imputation(self):
        row=evidence([event()],[au("other"),au(shot=3),au(t=2.0)],[],[])[0]
        self.assertEqual(row["au_support"]["status"],"not_observed")
        self.assertEqual(row["dynamic_expression"]["status"],"experimental_not_validated_for_display")

    def test_actual_intensity_preserved(self):
        row=evidence([event()],[au(value=.24)],[{"start_sec":1,"end_sec":2}],[])[0]
        self.assertEqual(row["au_support"]["peak_sample_intensity_0_to_5"]["AU12"],.24)
        self.assertTrue(row["global_speech_overlap"])
        self.assertTrue(row["review_conditions"])
        self.assertNotIn("speaker_id",row)

    def test_invalid_model_output_is_rejected(self):
        with self.assertRaises(ValueError):
            evidence([event()],[au(value=8)],[],[])


class StillnessTests(unittest.TestCase):
    def test_long_duplicate_run_and_resumption(self):
        from behavior_engine.v4.stillness import intervals
        s=[(0,None)]+[(i/10,.2) for i in range(1,11)]+[(1.1,4)]
        self.assertEqual(intervals(s),[{"start_s":0,"end_s":1.0,"kind":"near_static_picture"}])

    def test_short_pause_not_called_freeze(self):
        from behavior_engine.v4.stillness import intervals
        self.assertEqual(intervals([(0,None),(.1,0),(.2,0),(.3,5)]),[])
