import numpy as np

from behavior_engine.v4.dynamic44_probe import indexes, match_observed, variants


def test_pts_sampling_only_uses_actual_unique_frames_allowing_short_reselect():
    clock=[n/30 for n in range(80)]
    pool=indexes(clock,0,1.04)
    observed=set(pool)-{2,18,22}
    chosen=match_observed(clock,pool,observed)
    assert len(chosen)==16
    assert all(n in observed for n in chosen)
    assert sorted(set(chosen))==chosen
    assert max(clock[b]-clock[a] for a,b in zip(chosen,chosen[1:]))<=.117


def test_pts_sampling_rejects_long_observation_gaps():
    clock=[n/30 for n in range(80)]
    pool=indexes(clock,0,1.04)
    observed=set(pool)-set(range(10,17))
    assert match_observed(clock,pool,observed)==[]


def test_variant_data_contains_only_same_window_rgb():
    live=np.arange(16*5*5*3,dtype=np.uint8).reshape(16,5,5,3)
    v=variants(live)
    assert np.array_equal(v["live"],live)
    assert np.array_equal(v["reverse"],live[::-1])
    assert np.array_equal(v["frozen_midpoint"],np.repeat(live[8:9],16,axis=0))
