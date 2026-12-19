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


def test_rotation_compensation():
    import cv2 as cv
    import numpy as np
    from behavior_engine.v3.motion import registration
    a=np.random.default_rng(0).uniform(5,120,(478,2)).astype(np.float32)
    b=cv.transform(a[None],cv.getRotationMatrix2D((64,64),5,1.05))[0]
    m,n=registration(a,b)
    assert n>=15
    np.testing.assert_allclose(cv.transform(b[None],m)[0],a,atol=.001)
