#!/usr/bin/env python3
"""Compare global VAD tracks and audit speech-pause overlap without human labels."""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def compare(v2_audio, v2_events, v3_audio, v3_events, transcript):
    old = {round(r["pts_sec"], 6): bool(r["speech_mask_global"]) for r in v2_audio}
    new = {round(r["pts"], 6): bool(r["global_voice"]) for r in v3_audio}
    times = sorted(old.keys() & new.keys())
    matrix = {"both_voice": 0, "v2_only_voice": 0, "v3_only_voice": 0, "both_silence": 0}
    for t in times:
        a, b = old[t], new[t]
        matrix["both_voice" if a and b else "v2_only_voice" if a else
               "v3_only_voice" if b else "both_silence"] += 1

    pauses = [e for e in v2_events if e.get("event_type") == "speech_pause"]
    pauses += [e for e in v3_events if e.get("metric") == "speech_pause"]
    v2_pauses = [e for e in pauses if "event_type" in e]
    result = []
    for event in v2_pauses:
        start, end = float(event["onset_sec"]), float(event["offset_sec"])
        inside = [t for t in times if start <= t <= end]
        if not inside:
            continue
        words = []
        for segment in transcript:
            for word in segment.get("words", []):
                if word["start"] < end and word["end"] > start:
                    words.append({"start": word["start"], "end": word["end"],
                                  "text": word["text"], "prob": word.get("prob")})
        result.append({
            "v2_start_sec": start, "v2_end_sec": end,
            "v2_event_id": event.get("event_id"),
            "shared_frames": len(inside),
            "v2_voice_frames": sum(old[t] for t in inside),
            "v3_voice_frames": sum(new[t] for t in inside),
            "v3_speaker_values": sorted({r.get("speaker", "unknown") for r in v3_audio
                                         if round(r["pts"], 6) in inside}),
            "overlapping_asr_words": words,
        })
    return {
        "interpretation": "Model-output disagreement only; no human audio labels, precision, or recall inferred.",
        "common_frames": len(times),
        "v2_voice_frames": sum(old[t] for t in times),
        "v3_voice_frames": sum(new[t] for t in times),
        "agreement": matrix,
        "v2_pause_audits": result,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("v2_audio_features")
    p.add_argument("v2_events")
    p.add_argument("v3_audio_frames")
    p.add_argument("v3_events")
    p.add_argument("v3_transcript")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    data = compare(*(read_jsonl(x) for x in (a.v2_audio_features, a.v2_events,
                                               a.v3_audio_frames, a.v3_events,
                                               a.v3_transcript)))
    Path(a.output).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"common_frames": data["common_frames"],
                      "agreement": data["agreement"],
                      "pause_cases": len(data["v2_pause_audits"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
