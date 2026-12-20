import unittest

from behavior_engine.v4.temporal import analyze, temporal_links


def row(i, value=.05, *, person="left", shot=0, **kw):
    return dict({"frame_index": i, "pts_sec": i / 25, "person_id": person, "shot_id": shot,
                 "raw_face_valid": 1, "raw_face_quality_score": .9, "raw_face_yaw": 0,
                 "raw_bs_eyeBlinkLeft": value, "raw_bs_eyeBlinkRight": value}, **kw)


class TemporalTests(unittest.TestCase):
    def test_blink_uses_raw_observations_not_macro_scores(self):
        rows = [row(0), row(1, .6, raw_macro_disgust_prob=.99), row(2, .8), row(3)]
        events, _ = analyze(rows)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "brief_eye_closure")
        self.assertEqual(events[0]["source_frames"], [1, 2, 2])
        self.assertFalse(events[0]["right_censored"])

    def test_bad_row_not_bridged(self):
        for invalid in ({"raw_face_occluded": 1}, {"observation_status": "interpolated"},
                        {"raw_bs_eyeBlinkRight": None}, {"raw_face_quality_score": .2}):
            events, _ = analyze([row(0, .8), row(1, .8, **invalid), row(2, .8)])
            self.assertEqual(events, [])

    def test_does_not_join_people_or_shots(self):
        events, _ = analyze([row(0, .8), row(1, .8, person="middle"), row(1, .8, shot=1)])
        self.assertEqual(events, [])

    def test_head_motion_and_global_speech(self):
        events, diagnostics = analyze([row(0), row(1, .8, raw_face_yaw=9),
                                       row(2, .8), row(3)], max_head_deg_s=90)
        self.assertEqual(events, [])
        self.assertGreater(diagnostics["head_motion_filtered_signal_frames"], 0)
        speech = [row(i, .05, raw_speech_mask_global=1, raw_bs_mouthPressLeft=.8,
                      raw_bs_mouthPressRight=.8) for i in range(5)]
        events, _ = analyze(speech)
        self.assertEqual(events[0]["person_speech_states"], ["unknown"])
        self.assertTrue(events[0]["possible_speech_confound"])

    def test_long_closure_is_not_a_short_blink(self):
        events, _ = analyze([row(i, .8) for i in range(15)])
        self.assertEqual([e["kind"] for e in events], ["sustained_eye_closure"])

    def test_links_are_not_contact_or_causal(self):
        records, _ = analyze([row(0, .8), row(1, .8), row(1, .8, person="middle"),
                              row(2, .8, person="middle")])
        links, truncated = temporal_links(records)
        self.assertFalse(truncated)
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["status"], "temporal_association_only")
        self.assertNotIn("target_id", links[0])

class BenchmarkTests(unittest.TestCase):
    def test_one_reference_cannot_match_duplicate_predictions(self):
        from behavior_engine.v4.eval import score_events
        event = {"actor_id": "left", "shot_id": 0, "kind": "blink", "start_s": 1, "end_s": 1.1}
        result = score_events([event, event, dict(event, actor_id="middle")], [event])
        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 2)
        self.assertEqual(result["recall"], 1)

    def test_empty_truth_is_not_accuracy(self):
        from behavior_engine.v4.eval import score_events
        with self.assertRaises(ValueError):
            score_events([], [])


if __name__ == "__main__":
    unittest.main()
