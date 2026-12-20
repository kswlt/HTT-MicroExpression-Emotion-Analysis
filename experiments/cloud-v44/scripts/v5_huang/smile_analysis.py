"""Describe the structure of smile episodes; candidate labels are transparent rules, not calibrated emotions."""
import json
import numpy as np

from .config import ROOT
from .baseline import robust_z


def _clip01(x, lo, hi):
    return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


def _seg_stats(signal, raw, a, s, e, key):
    sl = slice(s, e + 1)
    return {
        "smooth_min": round(float(np.nanmin(signal[sl])), 5),
        "smooth_max": round(float(np.nanmax(signal[sl])), 5),
        "smooth_mean": round(float(np.nanmean(signal[sl])), 5),
        "raw_min": round(float(np.nanmin(raw[sl])), 5),
        "raw_max": round(float(np.nanmax(raw[sl])), 5),
    }


def analyse_smile(ev, data, temporal, baseline, cfg):
    sig = temporal["smooth"]
    a = data.a
    s, p, e = ev["start"], ev["apex"], ev["end"]
    sm, raw = sig["smile"], a["smile"]
    peak = float(sm[p])
    # 10% to 90% rise, measured on the smoothed signal; 30 fps means 33.3 ms resolution.
    pre = sm[s:p + 1]
    hi = s + int(np.flatnonzero(pre >= 0.9 * peak)[0]) if (pre >= 0.9 * peak).any() else p
    lo_candidates = np.flatnonzero(pre <= 0.1 * peak)
    lo = s + int(lo_candidates[-1]) if len(lo_candidates) else s
    rise_s = max(0.0, (hi - lo) / data.fps)
    # Eye closure lead: last blink episode that starts before or at smile onset and overlaps it.
    prior = None
    for b in temporal["blinks"]:
        if b["start"] <= s and b["end"] >= s - 2 and b["peak"] >= 0.40:
            if prior is None or b["start"] > prior["start"]:
                prior = b
    lead_s = round((s - prior["start"]) / data.fps, 4) if prior else None
    # Lip press before the smile, at the apex, and in the tail after smile offset.
    tail_end = min(data.n - 1, e + max(8, int(0.9 * data.fps)))
    # Do not extend a tail across a cut; after a cut the visible action belongs to another shot.
    for f in range(e + 1, tail_end + 1):
        if data.shot[f] != data.shot[e]:
            tail_end = f - 1
            break
    tail_end = max(tail_end, e)
    press_before = float(np.nanmean(a["press"][max(0, s - int(0.35 * data.fps)):s])) if s > 0 else float(a["press"][s])
    press_tail = float(np.nanmax(a["press"][e:tail_end + 1]))
    smile_tail = float(np.nanmean(sm[max(e, tail_end - 4):tail_end + 1]))
    jaw_at_apex = float(a["jaw"][p])
    press_at_apex = float(a["press"][p])
    blink_at_apex = float(a["blink"][p])
    ear_at_apex = float(a["ear"][p])
    eye_closed = bool(blink_at_apex >= 0.45 or ear_at_apex <= 0.20)
    cheek_max = float(np.nanmax(a["cheek"][s:tail_end + 1]))
    # Transparent evidence dimensions. They are not probabilities.
    amp = _clip01(peak, 0.10, 0.85)
    eye_before = 1.0 if (lead_s is not None and lead_s >= 0.15) else 0.0
    press_dim = _clip01(max(press_at_apex, press_tail), 0.05, 0.40)
    jaw_dim = _clip01(jaw_at_apex, 0.0, 0.12)
    eye_dim = 1.0 if eye_closed else 0.0
    support = {
        "smile_amplitude": round(amp, 3),
        "eye_closure_before": round(eye_before, 3),
        "lip_press": round(press_dim, 3),
        "jaw_open": round(jaw_dim, 3),
        "eye_closed_at_apex": round(eye_dim, 3),
    }
    if peak >= 0.65 and not eye_closed and jaw_at_apex >= 0.06 and press_at_apex <= 0.09:
        candidate = "明显笑意"
        subtype = "笑开"
        evidence = "较强（可见动作与时序一致）"
        alternatives = ["被现场逗笑", "礼貌性或气氛性笑意", "真实开心程度无法由画面确认"]
    elif peak >= 0.30 and eye_closed and (press_at_apex >= 0.10 or press_tail >= 0.20):
        candidate = "复杂笑意"
        subtype = "收住笑意" if (press_tail >= press_at_apex + 0.10 or smile_tail <= 0.10) else "闭眼时的笑意"
        evidence = "中等（动作结构清楚，原因不唯一）"
        alternatives = ["嘴角上扬后主动收住", "听问题时的局促或自我安抚", "对现场玩笑的延迟回应", "自然表情过渡"]
    elif peak >= 0.25:
        candidate = "轻微笑意"
        subtype = "短暂上扬"
        evidence = "有限（幅度/对照不足）"
        alternatives = ["自然说话口型", "短暂笑意", "表情过渡"]
    else:
        candidate = "表情过渡"
        subtype = "证据不足"
        evidence = "有限"
        alternatives = ["自然动作", "口型变化", "画面/跟踪误差"]
    fer_happy_apex = float(data.fer_display[p, 3] * 100) if np.isfinite(data.fer_display[p, 3]) else None
    fer_happy_mean = float(np.nanmean(data.fer_display[s:tail_end + 1, 3]) * 100) if np.isfinite(data.fer_display[s:tail_end + 1, 3]).any() else None
    fer_conflict = bool(fer_happy_apex is not None and fer_happy_apex >= 85.0 and candidate != "明显笑意")
    return {
        "event_id": ev["id"],
        "cut_bridged": bool(ev.get("cut_bridged", False)),
        "cut_limited": bool(ev.get("cut_limited", False)),
        "shots": ev.get("shots", []),
        "start": s, "apex": p, "end": e,
        "start_s": round(s / data.fps, 4), "apex_s": round(p / data.fps, 4), "end_s": round(e / data.fps, 4),
        "duration_s": round((e - s + 1) / data.fps, 4),
        "smile_peak": round(peak, 5), "smile_peak_raw": round(float(np.nanmax(raw[s:e + 1])), 5),
        "smile_start_raw": round(float(raw[s]), 5),
        "smile_tail_smooth": round(smile_tail, 5),
        "rise_10_90_s": round(rise_s, 4),
        "eye_to_smile_lag_s": lead_s,
        "prior_blink": prior["id"] if prior else None,
        "eye_closed_at_apex": eye_closed,
        "blink_at_apex": round(blink_at_apex, 5), "ear_at_apex": round(ear_at_apex, 5),
        "press_before": round(press_before, 5), "press_at_apex": round(press_at_apex, 5),
        "press_tail_peak": round(press_tail, 5),
        "tail_end": int(tail_end),
        "jaw_at_apex": round(jaw_at_apex, 5),
        "browDown_at_apex": round(float(a["browDown"][p]), 5),
        "browUp_at_apex": round(float(a["browUp"][p]), 5),
        "asym_at_apex": round(float(a["asym"][p]), 5),
        "squint_at_apex": round(float(a["squint"][p]), 5),
        "cheek_max": round(cheek_max, 5),
        "cheek_available": bool(np.nanmax(a["cheekSquintLeft"]) > 0.01 or np.nanmax(a["cheekSquintRight"]) > 0.01),
        "fer_happy_at_apex_pct": round(fer_happy_apex, 3) if fer_happy_apex is not None else None,
        "fer_happy_mean_pct": round(fer_happy_mean, 3) if fer_happy_mean is not None else None,
        "fer_conflict": fer_conflict,
        "support": support,
        "candidate_label": candidate,
        "subtype": subtype,
        "evidence_strength": evidence,
        "alternative_explanations": alternatives,
        "z_smile_peak": round(robust_z(baseline, "smile", peak, "stable_neutral"), 3),
        "z_press_tail": round(robust_z(baseline, "press", press_tail, "stable_neutral"), 3),
    }


def build_smile_events(data, temporal, baseline, cfg):
    out = []
    for ev in temporal["smiles"]:
        out.append(analyse_smile(ev, data, temporal, baseline, cfg))
    path = ROOT / cfg["analysis"]["output_dir"] / "smile_events.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
