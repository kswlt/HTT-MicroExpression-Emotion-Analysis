import unittest

from behavior_engine.v4.body import hand_tracks, approach_events


def pose(frame,pid="p",x=0):
    kp=lambda a,b: [a+x,b,0,.99]
    return {"person_id":pid,"shot_id":0,"frame_index":frame,"pts_sec":frame*.12,
            "keypoints":{"left_wrist":kp(40,140 if frame==0 else 64),
                         "left_elbow":kp(63,110),"left_ear":kp(43,62),
                         "left_shoulder":kp(40,100),"right_shoulder":kp(120,100)}}


def hand(frame,x=40):
    return {"person_id":"wrong_legacy_assignment","frame_index":frame,"pts_sec":frame*.12,"shot_id":0,
            "pts_sec":frame*.12,"quality_score":.9,"landmarks":[[x,140 if frame==0 else 64,0]]}


class BodyTests(unittest.TestCase):
    def test_pose_match_ignores_legacy_owner_and_measures_approach(self):
        tracks,unknown=hand_tracks([pose(0),pose(1)],[hand(0),hand(1)])
        self.assertEqual(unknown,0)
        ev=approach_events(tracks)
        self.assertEqual(len(ev),1)
        self.assertEqual(ev[0]["actor_id"],"p")
        self.assertEqual(ev[0]["kind"],"hand_approach_head_projection")

    def test_ambiguous_wrists_are_not_assigned(self):
        tracks,unknown=hand_tracks([pose(0),pose(0,"other",2)],[hand(0,41)])
        self.assertEqual(tracks,{})
        self.assertEqual(unknown,1)

    def test_duplicate_torso_projections_not_counted_as_people(self):
        from behavior_engine.v4.body import paired_projection
        self.assertEqual(paired_projection([pose(0),pose(0,"duplicate",3)]),[])
        options=paired_projection([pose(0),pose(0,"other",100)])
        self.assertEqual(len(options),1)
        self.assertEqual(options[0]["status"],"observed_screen_projection")
