#!/usr/bin/env python3
"""Audit target-face jaw/audio synchrony cues without assigning a speaker."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def load(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def corr(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 8 or np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
        return None
    return float(spearmanr(a[mask], b[mask]).statistic)


def audit(feature_path, audio_path, out_path):
    features, audio = load(feature_path), load(audio_path)
    if len(features) != len(audio) or any(a["frame"] != b["frame"] for a, b in zip(features, audio)):
        raise ValueError("feature/audio rows do not align by frame")
    pts = np.asarray([r["pts"] for r in features], dtype=float)
    jaw = np.asarray([
        r.get("actions", {}).get("jaw") if r.get("valid") else np.nan
        for r in features
    ], dtype=float)
    rms = np.asarray([r.get("rms_db") for r in audio], dtype=float)
    cues = [i for i, r in enumerate(features) if r.get("person_speech") == "possible_av_sync"]
    results = []
    for i in cues:
        center = pts[i]
        idx = np.flatnonzero((pts >= center - .8) & (pts <= center + .8))
        x = jaw[idx]
        base = corr(x, rms[idx])
        controls = {}
        for shift in (-1.0, -.5, .5, 1.0):
            shifted = np.interp(pts[idx] + shift, pts, rms, left=np.nan, right=np.nan)
            controls[f"{shift:+.1f}s"] = corr(x, shifted)
        control_values = [v for v in controls.values() if v is not None]
        results.append({
            "pts": round(float(center), 3),
            "existing_r": features[i].get("lip_energy_corr"),
            "zero_lag_spearman": None if base is None else round(base, 4),
            "time_shift_controls_spearman": {
                k: None if v is None else round(v, 4) for k, v in controls.items()
            },
            "zero_lag_exceeds_all_controls": bool(base is not None and control_values and base > max(control_values)),
        })
    valid = [i for i, r in enumerate(features) if r.get("valid") and jaw[i] == jaw[i]]
    active = [i for i in valid if audio[i].get("global_voice") is True]
    inactive = [i for i in valid if audio[i].get("global_voice") is False]
    def stats(indices):
        vals = jaw[indices]
        if not len(vals):
            return {"n": 0, "median": None, "p90": None}
        return {"n": len(vals), "median": float(np.median(vals)), "p90": float(np.percentile(vals, 90))}
    payload = {
        "scope": "exploratory synchrony audit; not speaker identification or accuracy measurement",
        "feature_file": str(feature_path),
        "audio_file": str(audio_path),
        "source_time_range": [float(pts[0]), float(pts[-1])],
        "valid_target_face_frames": len(valid),
        "global_vad_active_valid_frames": len(active),
        "global_vad_inactive_valid_frames": len(inactive),
        "global_vad_active_fraction": len(active) / len(valid) if valid else None,
        "jaw_activity_by_global_vad": {"active": stats(active), "inactive": stats(inactive)},
        "existing_possible_av_sync_cues": len(cues),
        "cue_source_time_spans": [],
        "cue_control_result": {
            "n_with_all_four_shift_controls": sum(
                all(v is not None for v in r["time_shift_controls_spearman"].values())
                for r in results
            ),
            "n_zero_lag_exceeding_every_control": sum(r["zero_lag_exceeds_all_controls"] for r in results),
            "note": "Adjacent cue frames are highly dependent; do not treat cue count as independent trials.",
        },
        "cues": results,
        "interpretation": "Global mono audio can contain another participant. Even zero-lag jaw/RMS correlation does not establish who spoke; retain speaker=unknown without independently validated active-speaker evidence.",
    }
    if cues:
        groups = []
        start = prev = cues[0]
        for i in cues[1:]:
            if i > prev + 1:
                groups.append([round(float(pts[start]), 3), round(float(pts[prev]), 3)])
                start = i
            prev = i
        groups.append([round(float(pts[start]), 3), round(float(pts[prev]), 3)])
        payload["cue_source_time_spans"] = groups
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("features")
    p.add_argument("audio_frames")
    p.add_argument("output")
    a = p.parse_args()
    result = audit(a.features, a.audio_frames, a.output)
    print(json.dumps({k: result[k] for k in (
        "source_time_range", "valid_target_face_frames", "global_vad_active_valid_frames",
        "global_vad_inactive_valid_frames", "global_vad_active_fraction",
        "existing_possible_av_sync_cues", "cue_source_time_spans", "cue_control_result",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
