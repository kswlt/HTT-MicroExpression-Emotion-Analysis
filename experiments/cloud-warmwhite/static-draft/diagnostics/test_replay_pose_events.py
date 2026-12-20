import unittest
from replay_pose_events import replay

K="bilateral_wrist_opening_projection"


def entry(i,a,b):
    return dict(event_id=i,kind=K,actor_id="p",shot_id=1,start_s=a,end_s=b,
                identity_scope="pose",source_frames=[1,2,2],right_censored=True)


def summary(i,a,b,*events):
    return dict(row_id=i,actor_id="p",shot_id=1,start_s=a,end_s=b,identity_scope="pose",
        direct_observations=[dict(observation_id=e["event_id"],label=K,
         start_s=e["start_s"],end_s=e["end_s"]) for e in events])


class ReplayTest(unittest.TestCase):
    def test_boundary_clip_and_distinct_children(self):
        a,b=entry("a",.9,1.4),entry("b",1.4,1.8)
        out=replay([a,b],[summary("A",0,1,a),summary("B",1,2,a,b)],.95,1.7)
        self.assertEqual((out["reference_count"],out["unique_event_count"]),(3,2))
        e=out["events"][0]
        self.assertEqual(e["source_interval_s"],[.9,1.4])
        self.assertEqual([r["display_interval_s"] for r in e["children"]],[[.95,1],[1,1.4]])
        self.assertEqual(out["events"][1]["children"][0]["display_interval_s"],[1.4,1.7])
        self.assertTrue(e["right_censored"])

    def test_no_reference_at_exclusive_end(self):
        a=entry("a",1,2)
        self.assertEqual(replay([a],[summary("A",0,1,a)],0,1)["unique_event_count"],0)

    def test_canonical_collision_and_mismatch_fail_explicitly(self):
        a=entry("a",1,2)
        row=summary("r",1,2,a)
        for events,summaries in (([a,a],[row]),([a],[dict(row,actor_id="other")]),
                                 ([a],[summary("r",1,2,a,a)])):
            with self.assertRaises(ValueError):
                replay(events,summaries,1,2)

    def test_endpoint_partial_is_not_negative_motion(self):
        a=entry("a",1,2)
        a["evidence_geometry"]={key:dict(left_shoulder=[20,20],right_shoulder=[30,20],
              left_wrist=[18,35],right_wrist=[35,35]) for key in ("start","peak")}
        hand=lambda f,p:dict(frame_index=f,landmarks=[p])
        out=replay([a],[summary("r",1,2,a)],1,2,hands=[
            hand(1,[18,35,0]),hand(1,[35,35,0]),hand(2,[18,35,0])])
        self.assertEqual(out["unique_event_count"],1)
        self.assertEqual(out["events"][0]["independent_hand_corroboration"]["status"],"partial_endpoint_support")


if __name__=="__main__":
    unittest.main()
