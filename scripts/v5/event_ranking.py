"""Internal editorial ranking. Scores only decide which events deserve screen time; they are not emotions."""
import json
import numpy as np
from .config import ROOT


def _norm(x, lo, hi):
    return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1))


def _timing_bonus(ev, cfg):
    q1 = cfg["analysis"]["known_questions"][0]
    q2 = cfg["analysis"]["known_questions"][1]
    s = ev.get("source_start_s")
    e = ev.get("source_end_s")
    if s is None:
        return 0.65  # derived comparison; useful but not a new occurrence
    if ev["event_id"] == "E00_pre_question_smile":
        return 1.0
    if ev["event_id"] == "E01_short_close":
        return 0.95
    if e is not None and s < q2["start"] < e:
        return 1.0
    if s >= q2["start"] and s <= 46.0:
        return 0.85
    if 46.0 <= s <= 52.0:
        return 0.7
    if s >= 78.0:
        return 0.85
    return 0.4


def rank_events(events, smile_events, data, cfg):
    weights = cfg["thresholds"]["event_ranking"]
    sm = {x["event_id"]: x for x in smile_events}
    out = []
    for e in events:
        m = e.get("measurements", {})
        ev_id = e["event_id"]
        amp = 0.0
        multi = 0.0
        dur = 0.0
        contrast = 0.0
        if ev_id == "E03_complex_smile":
            amp = _norm(m.get("smile_peak", 0), 0.15, 0.85)
            multi = 1.0
            dur = _norm(m.get("smile_end", 0) + m.get("press_peak", 0), 0.1, 0.8)
            contrast = 1.0
        elif ev_id == "E05_contrast_laugh":
            amp = _norm(m.get("smile_peak", 0), 0.15, 0.85)
            multi = 1.0
            dur = _norm(m.get("jaw_at_apex", 0), 0.0, 0.12)
            contrast = 1.0
        elif ev_id == "E02_long_close":
            amp = _norm(m.get("pre_cut_duration", 0), 0.2, 1.2)
            multi = 0.45
            dur = _norm(m.get("pre_cut_frames", 0), 6, 40)
            contrast = 0.8
        elif ev_id == "E01_short_close":
            amp = _norm(m.get("after_smile_peak", 0), 0.0, 0.35)
            multi = 0.25
            dur = _norm(m.get("close_frames", 0), 3, 20)
            contrast = 0.7
        elif ev_id == "E04_self_description":
            amp = _norm(m.get("brief_smile_peak", 0), 0.1, 0.5)
            multi = 0.55
            dur = _norm(m.get("brief_smile_duration", 0), 0.1, 0.8)
            contrast = 0.45
        elif ev_id == "E00_pre_question_smile":
            amp = _norm(m.get("smile_peak", 0), 0.15, 0.85)
            multi = 0.5
            dur = 0.3
            contrast = 0.8
        elif ev_id == "E06_compare":
            amp = 0.8
            multi = 1.0
            dur = 0.7
            contrast = 1.0
        # evidence quality: fraction of event window with measured, non-low-confidence face
        s, t = e.get("source_start"), e.get("source_end")
        if s is not None and t is not None:
            qfrac = float(data.qok[s:t + 1].mean())
            cut_penalty = 0.15 if e.get("evidence_quality", "").startswith("中") and any("切" in x for x in e.get("limitations", [])) else 0.0
            evq = _norm(qfrac, 0.5, 1.0) - cut_penalty
        else:
            evq = 0.85
        evq = float(np.clip(evq, 0, 1))
        timing = _timing_bonus(e, cfg)
        comps = {
            "amplitude": round(amp, 3), "duration": round(dur, 3), "multi_region": round(multi, 3),
            "timing": round(timing, 3), "contrast": round(contrast, 3), "evidence_quality": round(evq, 3),
        }
        score = round(sum(weights[k] * comps[k] for k in weights), 4)
        out.append({"event_id": ev_id, "importance_score": score, "components": comps,
                    "note": "仅用于剪辑排序；不是情绪概率，也不是心理测量。"})
    out.sort(key=lambda x: (-x["importance_score"], x["event_id"]))
    for k, x in enumerate(out, 1):
        x["rank"] = k
    path = ROOT / cfg["analysis"]["output_dir"] / "event_ranking.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    score_by = {x["event_id"]: x for x in out}
    for e in events:
        x = score_by[e["event_id"]]
        e["importance_score"] = x["importance_score"]
        e["importance_components"] = x["components"]
    return out

