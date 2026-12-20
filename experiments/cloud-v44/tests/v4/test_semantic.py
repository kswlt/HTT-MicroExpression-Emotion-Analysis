import unittest

from behavior_engine.v4.semantic import semantic_events


SHAPE = [0, 0, 0, 0, 5.5, 8, 12, 14, 9, 6, 2, 1, 0, 0]


def face(i, pitch, **kw):
    return {"person_id": "p", "shot_id": 0, "frame_index": i, "pts_sec": i*.05,
            "raw_face_pitch": pitch, "raw_face_yaw": 0, "raw_face_roll": 0,
            "raw_face_px": 95, "raw_face_quality_score": .9, "raw_face_valid": 1, **kw}


def arm(i, delta, *, q=.95):
    # Translate all landmarks simultaneously to check body-relative coordinates.
    off = i * 4
    return {"person_id": "p", "shot_id": 0, "frame_index": i, "pts_sec": i*.05,
            "keypoints": {"left_shoulder": [90+off, 50+off, 0, .95],
                          "right_shoulder": [40+off, 50+off, 0, .95],
                          "left_wrist": [95+off, 90+off-delta*2, 0, q],
                          "left_elbow": [107+off, 75+off-delta, 0, .95]}}


class TemporalSemanticTest(unittest.TestCase):
    def test_complete_pitch_and_arm_episode(self):
        results, checks = semantic_events(
            [face(i, p) for i, p in enumerate(SHAPE)],
            [arm(i, p) for i, p in enumerate(SHAPE)])
        by = {x["kind"]: x for x in results}
        self.assertEqual(list(sorted(by)),
                         ["head_pitch_return_candidate", "left_arm_raise_return_candidate"])
        for v in by.values():
            self.assertEqual(v["source_frames"][1], 7)
            self.assertFalse(v["right_censored"])
        self.assertEqual(checks["head_pitch_return_candidate_valid"], len(SHAPE))

    def test_discontinuity_and_low_visibility(self):
        rows = [face(i, p, raw_face_occluded=int(i == 7)) for i, p in enumerate(SHAPE)]
        poses = [arm(i, p, q=.3 if i == 7 else .95) for i, p in enumerate(SHAPE)]
        self.assertEqual(semantic_events(rows, poses)[0], [])
        rows = [dict(face(i, p), shot_id=int(i >= 8)) for i, p in enumerate(SHAPE)]
        self.assertEqual(semantic_events(rows, [arm(i,p) for i,p in enumerate(SHAPE) if i < 9])[0], [])
        self.assertEqual(semantic_events([face(i,p) for i,p in enumerate(SHAPE) if i not in (6,7,8)], [])[0], [])

    def test_isolated_spike_and_global_translation(self):
        rows = [face(i, 14. if i == 5 else 0.) for i in range(15)]
        self.assertEqual(semantic_events(rows, [arm(i,0.) for i in range(15)])[0], [])

    def test_rejected_imputed_face(self):
        rows = [face(i,p, observation_status="predicted" if 5 <= i <= 8 else "detected")
                for i,p in enumerate(SHAPE)]
        self.assertEqual(semantic_events(rows, [])[0], [])
