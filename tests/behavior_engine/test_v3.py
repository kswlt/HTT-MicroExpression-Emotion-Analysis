import pytest
from behavior_engine.v3.store import FeatureStore, PID, check_links, measured, dump


def test_only_verified_measurements():
    for state in ("predicted","interpolated","held","missing","invalid"):
        assert not measured(dict(state=state,quality_ok=True))
    assert measured(dict(state="redetected",quality_ok=True))
    assert not measured(dict(state="detected",quality_ok=False))


def test_reject_mixed_sources():
    row=dict(frame=2,pts=.08,person_id=PID,window=0,version="3")
    e=dict(onset=2,apex=2,offset=2,onset_sec=.08,apex_sec=.08,offset_sec=.08,
           person_id=PID,window=0,version="3",modality="face")
    check_links([row],[e])
    for bad in (dict(person_id="other"),dict(version="2"),dict(window=1),
                dict(apex_sec=.12),dict(person_id="global_audio")):
        with pytest.raises(ValueError):
            check_links([row],[{**e,**bad}])


def test_cache_lineage(tmp_path):
    store=FeatureStore.__new__(FeatureStore)
    store.root,store.source,store.ids=tmp_path,{"video":"x"},{"face":"v1"}
    def produce(d,v):
        dump(d/"data",[v])
    store.stage("events",["face"],{},[],produce)
    store.ids["face"]="v2"
    with pytest.raises(ValueError,match="upstream"):
        store.stage("events",["face"],{},[],produce)
    store.ids["face"]="v1"
    (tmp_path/"events/data").write_text("bad")
    with pytest.raises(ValueError,match="corrupt"):
        store.stage("events",["face"],{},[],produce)


def test_hand_association_and_speed():
    import numpy as np
    from behavior_engine.v3.body import associate
    def hand(x):
        return np.array([[x,10.]]*21)
    points={"left_wrist":[20.,10.]}
    box=[0,0,15,20]
    a=associate([hand(20),hand(110)],points,40,box,{},0,.21)
    assert list(a)==["left"] and a["left"]["speed"] is None
    b=associate([hand(12)],points,40,box,a,.2,.21)
    assert b["left"]["speed"]==1 and b["left"]["proximity"]=="overlap"
    assert associate([hand(12)],points,40,box,a,.5,.21)["left"]["speed"] is None
    assert not associate([hand(12)],{},40,box,a,.5,.21)


def test_implausible_2d_elbow_angle_is_unavailable_with_reason():
    from behavior_engine.v3.body import gate_pose_quality
    clean, flags=gate_pose_quality({"left_elbow":1.26,"right_elbow":42.0,"torso_lean_deg":3.0})
    assert clean=={"left_elbow":None,"right_elbow":42.0,"torso_lean_deg":3.0}
    assert flags==["left_elbow_implausible_2d_angle"]
    clean, flags=gate_pose_quality({"left_elbow":20.0})
    assert clean["left_elbow"]==20.0 and flags==[]


def test_rotation_compensation():
    import cv2 as cv
    import numpy as np
    from behavior_engine.v3.motion import registration
    a=np.random.default_rng(0).uniform(5,120,(478,2)).astype(np.float32)
    b=cv.transform(a[None],cv.getRotationMatrix2D((64,64),5,1.05))[0]
    m,n=registration(a,b)
    assert n>=15
    np.testing.assert_allclose(cv.transform(b[None],m)[0],a,atol=.001)


def test_speech_on_global_track_is_not_identity():
    from behavior_engine.v3.features import speaker_cues
    rows=[dict(window=0,valid=True,voice=True,actions={"jaw":(i%2)*.2},rms_db=-20,
               speaker="unknown",person_speech="unknown") for i in range(50)]
    speaker_cues(rows,25)
    assert all(r["person_speech"]=="unknown" for r in rows)
    for i,r in enumerate(rows):
        r["rms_db"]=-40+20*(i%2)
    speaker_cues(rows,25)
    assert rows[25]["person_speech"]=="possible_av_sync" and rows[25]["speaker"]=="unknown"


def test_audio_boundary_and_subtitle_timestamp(tmp_path):
    import wave
    from types import SimpleNamespace
    from behavior_engine.v3.audio import speech_frames,timestamp
    p=tmp_path/"test.wav"
    with wave.open(str(p),"wb") as w:
        w.setparams((1,2,16000,0,"NONE",""))
        w.writeframes(bytes(640*2*3))
    s=SimpleNamespace(fps=25,pts=[0,.04,.08],windows=[[0,3]])
    spans=[dict(start=.04,end=.08)]
    rows=list(speech_frames(s,p,spans,spans))
    assert [r["segment"] for r in rows]==[None,0,None]
    assert [r["global_voice"] for r in rows]==[False,True,False]
    assert timestamp(802.48)=="00:13:22,480"


def test_invalid_frames_break_runs():
    from behavior_engine.v3.events import runs
    import numpy as np
    assert list(runs(np.array([.1,.6,.9,.5,np.nan,.8,.1]),.7,.4))==[(1,3),(5,5)]


def test_cluster_cannot_mix_person_audio_or_windows():
    from behavior_engine.v3.events import cluster
    base=dict(window=1,person_id=PID,onset=2,onset_sec=.08,offset_sec=.2,version="v")
    items=[dict(base,id="a"),dict(base,id="b",person_id="global_audio"),dict(base,id="c",window=2)]
    assert len(cluster(items))==3


def test_occluded_aperture_not_faked_as_blink():
    from behavior_engine.v3.events import detect
    rows=[dict(frame=i,pts=i/25,window=0,person_id=PID,version="test",rotation=None,voice=True,
               person_speech="unknown",speaker="unknown",quality=.8,actions={"blink":v},
               pose={},peers=None,body_sample=False,eye_ratio=.22 if i==20 else .04)
          for i,v in enumerate([0]*20+[.8]+[0]*5+[.8]+[0]*10)]
    events,_=detect(rows,25)
    assert [e["apex"] for e in events]==[26]


def test_context_excludes_other_windows():
    from behavior_engine.v3.review import context
    e=dict(window=1,onset_sec=10,offset_sec=12)
    a=dict(window=1,start=9,end=10)
    assert context(e,[a,dict(a,window=2),dict(a,start=16,end=17)])==[a]


def test_no_positive_contact_from_projection():
    from behavior_engine.v3.review import reasons
    msg=reasons(dict(complete=True,role="candidate",modality="hand",metric="left_proximity",
                     interaction_cue=False),dict(voice=False),[])
    assert "不能证明" in msg[0]


def test_face_proximity_is_context_and_remains_visible_for_review():
    from behavior_engine.v3.events import event_role
    from behavior_engine.v3.render import choose,event_display
    assert event_role("left_proximity") == "context"
    assert event_role("right_proximity") == "context"
    e=dict(role="context",metric="left_proximity",person_id=PID,onset=10,offset=20,
           onset_sec=.4,offset_sec=.8)
    assert choose([e],15)==e
    assert event_display(e)==("动作观察","左手靠近本人脸部投影 · 二维不证明接触")


def test_ui_exact_clock_and_scope():
    from behavior_engine.v3.render import choose,clock
    assert clock(785)=="13:05.00"
    e=dict(role="candidate",metric="yaw",person_id=PID,onset=20,offset=30,onset_sec=.8,offset_sec=1.2)
    assert choose([e],30)==e and choose([e],31) is None
    assert choose([dict(e,person_id="peer"),dict(e,role="context")],25) is None


def test_transcript_flags_low_confidence():
    from behavior_engine.v3.render import caption
    assert caption({"text":"测试","words":[{"text":"测试","prob":.4}]},0)==("测试",True)


def test_hand_speed_uses_real_observation_interval_after_single_miss():
    import numpy as np
    from behavior_engine.v3.body import associate
    def hand(x): return np.array([[x,10.]]*21)
    points={"left_wrist":[20.,10.]}; box=[0,0,15,20]
    first=associate([hand(20)],points,40,box,{},0,.6)
    # One sampled frame is missing. The previous observed position remains
    # explicit, and velocity uses the real 0.4 s gap rather than a frame fill.
    again=associate([hand(12)],points,40,box,first,.4,.6)["left"]
    assert again["speed"]==.5
    assert again["speed_interval"]=={"start":0,"end":.4,"seconds":.4,"samples":2}
    assert again["pts"]==.4


def test_hand_projection_does_not_invalidate_face_observation():
    from behavior_engine.v3.features import face_quality_gate
    valid,reasons=face_quality_gate({"state":"detected","quality_ok":True,"reason":[]},True)
    assert valid
    assert reasons==["hand_face_2d_projection"]


def test_hand_projection_preserves_face_invalidity_reason():
    from behavior_engine.v3.features import face_quality_gate
    valid,reasons=face_quality_gate({"state":"detected","quality_ok":False,"reason":["blur"]},True)
    assert not valid
    assert reasons==["blur","hand_face_2d_projection"]


def test_face_events_are_confounded_during_hand_projection():
    from behavior_engine.v3.events import event_role
    assert event_role("browDown", [{"reasons":["hand_face_2d_projection"]}])=="confounded"
