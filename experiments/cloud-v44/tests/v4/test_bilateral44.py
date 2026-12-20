from behavior_engine.v4.pose_actions import bilateral_opening


def pose(i, left, right, conf=1., shot=0, time=None):
    return {"frame_index":i*3,"pts_sec":i*.1 if time is None else time,
            "shot_id":shot,"person_id":"one",
            "keypoints":{"left_shoulder":[250,100,0,1.],"right_shoulder":[150,100,0,1.],
                         "left_wrist":[left,150,0,conf],"right_wrist":[right,150,0,1.]}}


def test_bilateral_divergence_requires_both_in_same_qualified_track():
    r=bilateral_opening([pose(0,215,185),pose(1,230,168),pose(2,252,145)])
    assert len(r)==1
    assert r[0]["source_frames"]==[0,6,6]
    assert r[0]["kind"]=="bilateral_wrist_opening_projection"
    assert not bilateral_opening([pose(0,215,185),pose(1,230,197),pose(2,252,210)])
    assert not bilateral_opening([pose(0,215,185),pose(1,230,168,.15),pose(2,252,145)])
    assert not bilateral_opening([pose(0,215,185),pose(1,230,168),pose(2,252,145,shot=1)])
    assert not bilateral_opening([pose(0,215,185),pose(1,230,168),pose(2,252,145,time=.4)])
