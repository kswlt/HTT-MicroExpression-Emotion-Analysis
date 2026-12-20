import unittest
from behavior_engine.v4.pose_actions import pose_motion


def pose(i, wristx, wristy, *, pid="body_s001_001", camera_x=0, wrist_quality=.96):
    def k(x,y,q=.98):
        return (x+camera_x,y,0,q)
    return {"frame_index":3*i,"pts_sec":i/10,"person_id":pid,"shot_id":1,"keypoints":{
        "left_shoulder":k(200,100),"right_shoulder":k(300,100),
        "left_elbow":k(190,136,.45),"left_wrist":k(wristx,wristy,wrist_quality),
    }}


class PoseActions(unittest.TestCase):
    def test_visible_wrist_detected_when_elbow_occluded(self):
        rows=[pose(i,205+18*i,170) for i in range(7)]
        result=pose_motion(rows)
        self.assertEqual([v["kind"] for v in result],["lateral_wrist_sweep_projection"])
        self.assertIsNone(result[0]["evidence_geometry"]["peak"]["elbow"])
        self.assertEqual(result[0]["actor_id"], "body_s001_001")

    def test_camera_slide_does_not_look_like_wrist_motion(self):
        rows=[pose(i,211,170,camera_x=18*i) for i in range(7)]
        self.assertEqual(pose_motion(rows),[])

    def test_tracks_and_missing_observations_do_not_cross(self):
        rows=[pose(0,208,170),pose(1,220,170,wrist_quality=.1),
              pose(4,279,170,pid="new"),pose(5,293,170,pid="new")]
        self.assertEqual(pose_motion(rows),[])
