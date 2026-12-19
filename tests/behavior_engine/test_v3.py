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
