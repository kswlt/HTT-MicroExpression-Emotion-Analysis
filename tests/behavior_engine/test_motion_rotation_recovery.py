from behavior_engine.v3.motion import ROTATION_RECOVERY_PAIRS, rotation_recovery


def test_fast_turn_rejects_two_following_registered_flow_pairs():
    fast = {"usable": False, "reason": "fast_rotation"}
    row, remaining = rotation_recovery(fast, 0)
    assert row["reason"] == "fast_rotation"
    assert remaining == ROTATION_RECOVERY_PAIRS == 2

    spike = {"usable": True, "reason": None, "normalized_per_sec": .7}
    row, remaining = rotation_recovery(spike, remaining)
    assert row["usable"] is False
    assert row["reason"] == "rotation_recovery"
    assert row["normalized_per_sec"] == .7
    assert remaining == 1

    row, remaining = rotation_recovery(spike, remaining)
    assert row["reason"] == "rotation_recovery"
    assert remaining == 0
    row, remaining = rotation_recovery(spike, remaining)
    assert row["usable"] is True and row["reason"] is None
    assert remaining == 0


def test_missing_pair_breaks_recovery_continuity():
    row, remaining = rotation_recovery({"usable": False, "reason": "fast_rotation"}, 0)
    row, remaining = rotation_recovery({"usable": False, "reason": "no_valid_pair"}, remaining)
    assert row["reason"] == "no_valid_pair"
    assert remaining == 0
