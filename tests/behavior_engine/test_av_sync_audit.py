import json

import pytest

from scripts.audit_huang_av_sync import audit


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_audit_keeps_global_voice_separate_from_person_assignment(tmp_path):
    features, audio, output = tmp_path / "features.jsonl", tmp_path / "audio.jsonl", tmp_path / "audit.json"
    fs, au = [], []
    for i in range(100):
        x = (i % 20) / 20
        active = i < 90
        fs.append({"frame": i, "pts": i / 25, "valid": True, "person_speech": "possible_av_sync" if i == 50 else "unknown",
                   "actions": {"jaw": x}, "lip_energy_corr": .6 if i == 50 else None})
        au.append({"frame": i, "global_voice": active, "rms_db": -50 + 20 * x})
    dump_rows(features, fs)
    dump_rows(audio, au)

    result = audit(features, audio, output)

    assert result["global_vad_active_valid_frames"] == 90
    assert result["global_vad_inactive_valid_frames"] == 10
    assert result["existing_possible_av_sync_cues"] == 1
    assert "not speaker identification" in result["scope"]
    assert json.loads(output.read_text())["cues"][0]["zero_lag_spearman"] is not None


def test_audit_rejects_misaligned_inputs(tmp_path):
    f, a, out = tmp_path / "f.jsonl", tmp_path / "a.jsonl", tmp_path / "o.json"
    dump_rows(f, [{"frame": 0, "pts": 0, "valid": False, "person_speech": "unknown", "actions": {}}])
    dump_rows(a, [{"frame": 1, "global_voice": False, "rms_db": -60}])
    with pytest.raises(ValueError, match="do not align"):
        audit(f, a, out)
