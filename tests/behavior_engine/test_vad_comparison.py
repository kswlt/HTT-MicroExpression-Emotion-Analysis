from scripts.compare_vad_runs import compare


def test_v2_pause_overlapping_v3_voiced_words_is_reported_as_disagreement():
    v2_audio = [{"pts_sec": t, "speech_mask_global": False}
                for t in (1.0, 1.04, 1.08)]
    v2_events = [{"event_type": "speech_pause", "event_id": "pause",
                  "onset_sec": 1.0, "offset_sec": 1.08}]
    v3_audio = [{"pts": t, "global_voice": True, "speaker": "unknown"}
                for t in (1.0, 1.04, 1.08)]
    v3_events = []
    transcript = [{"words": [{"start": 1.02, "end": 1.06, "text": "测试", "prob": .9}]}]
    out = compare(v2_audio, v2_events, v3_audio, v3_events, transcript)
    assert out["agreement"]["v3_only_voice"] == 3
    assert out["v2_pause_audits"][0]["v3_voice_frames"] == 3
    assert out["v2_pause_audits"][0]["overlapping_asr_words"][0]["text"] == "测试"
    assert "no human" in out["interpretation"]
