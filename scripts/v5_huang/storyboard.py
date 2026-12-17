"""Rebuild the exact 2867-frame V3 edit as the V5 Huang timeline (same cuts, beats and 28 reading cards)."""
import json
from .config import ROOT


def _frames(cuts):
    frames = []
    for a, b, rep, j in cuts:
        for i in range(a, b):
            for q in range(rep):
                frames.append({"film": len(frames), "source": i, "kind": j, "repeat": rep, "q": q})
    return frames


def build_storyboard(cfg):
    sb = cfg["story"]
    cuts = [tuple(x) for x in sb["cuts"]]
    frames = _frames(cuts)
    starts = {}
    for f in frames:
        if f["q"] == 0:
            starts[(f["kind"], f["source"])] = f["film"]
    beats = []
    for j, items in sb["beats"].items():
        for src, theme, word, tell in items:
            n = starts[(int(j), int(src))]
            beats.append({"n": n, "src": int(src), "kind": int(j), "theme": theme, "word": word, "tell": tell})
    beats.sort(key=lambda x: x["n"])
    readings = []
    for j, src, head, l1, l2 in sb["readings"]:
        n = starts[(int(j), int(src))]
        readings.append({"n": n, "src": int(src), "kind": int(j), "headline": head, "l1": l1, "l2": l2})
    readings.sort(key=lambda x: x["n"])
    if beats[0]["n"] != 0 or readings[0]["n"] != 0:
        raise ValueError("timeline must start with a beat and a card at output frame 0")
    if any(a["n"] > b["n"] for a, b in zip(beats, beats[1:])):
        raise ValueError("beats not sorted")
    cards_t = [c["n"] for c in readings]
    for a, b in zip(cards_t, cards_t[1:]):
        if b - a < 45:
            print("warning: short card", a, b, (b - a) / 30)
    timeline = {
        "target": "黄婷婷", "title": "黄婷婷微表情细读 V5｜说完“对”，为什么又说“也不是”？",
        "fps": int(cfg["analysis"]["fps"]), "cuts": cuts,
        "total_frames": len(frames), "duration_s": round(len(frames) / cfg["analysis"]["fps"], 6),
        "source_frames": 2122, "frames": frames, "beats": beats, "cards": readings,
        "audio": "legacy_v3_mix", "audio_source": cfg["analysis"]["legacy_audio"],
        "note": "same 2867-frame V3 cut: 5 replays (4x/4x/2x/4x/2x); live blocks keep original sound; audio is the accepted V3 mix; V5 redraws UI/data/copy only.",
    }
    (ROOT / cfg["analysis"]["output_dir"] / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=1), encoding="utf-8")
    return timeline

