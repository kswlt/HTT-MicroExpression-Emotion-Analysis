import json

from scripts.compare_huang_runs import FILES, compare, normalize


def make_run(root, changed_event=False):
    for rel in FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"version": "run-hash", "person_id": "target_focus", "value": 1}
        if rel == "stage2/atomic_events.jsonl":
            row["onset"] = 5 if changed_event else 4
        path.write_text(json.dumps(row) + "\n")


def test_replay_comparison_ignores_run_version_hashes():
    assert normalize({"version": "a", "nested": [{"version": "b", "value": 1}]}) == {
        "nested": [{"value": 1}]
    }


def test_replay_comparison_detects_semantic_event_change(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    make_run(left)
    make_run(right, changed_event=True)

    result = compare(left, right)

    assert not result["all_equal_ignoring_version"]
    assert not result["files"]["stage2/atomic_events.jsonl"]["equal_ignoring_version"]
