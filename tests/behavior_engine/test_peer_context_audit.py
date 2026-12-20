import json

from scripts.audit_huang_peer_context import audit


def test_audit_counts_per_frame_peer_coverage_without_identity_claims(tmp_path):
    src, dst = tmp_path / "peers.jsonl", tmp_path / "audit.json"
    rows = [
        {"pts": 1.0, "others": []},
        {"pts": 1.2, "others": [{"box": [10, 0, 30, 20], "lip_gap": .04}]},
        {"pts": 1.4, "others": [{"box": [10, 0, 30, 20]}, {"box": [40, 0, 60, 20]}]},
    ]
    src.write_text("".join(json.dumps(row) + "\n" for row in rows))

    result = audit(src, 1.0, 1.4, dst)

    assert result["sample_count"] == 3
    assert result["frames_with_at_least_one_peer"] == 2
    assert result["frames_with_two_or_more_peers"] == 1
    assert "no cross-frame identity" in result["scope"]
    assert json.loads(dst.read_text())["peer_count_histogram"] == {"0": 1, "1": 1, "2": 1}
