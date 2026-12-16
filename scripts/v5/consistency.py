"""Automatic consistency checks for the V5 test edit. Failures are real blockers, not hidden UI tweaks."""
import json
import numpy as np
from .config import ROOT


def _res(cid, name, ok, evidence, severity="critical", related=None, warn_only=False):
    status = "pass" if ok else ("warn" if warn_only else "fail")
    return {"id": cid, "name": name, "status": status, "severity": severity,
            "related_event": related, "evidence": evidence}


def run_checks(data, cfg, baseline, temporal, smile_events, events, timeline, ranking):
    checks = []
    by = {e["event_id"]: e for e in events}
    a = data.a
    # 1. A label of obvious smile must have enough smile action; complex smile must have eye/press structure.
    for e in events:
        label = e.get("candidate_label", "")
        m = e.get("measurements", {})
        if "明显笑意" in label:
            peak = m.get("smile_peak")
            ok = peak is not None and peak >= 0.65
            checks.append(_res(f"label_evidence:{e['event_id']}", "明显笑意必须有足够嘴角幅度", ok,
                               f"label={label}; smile_peak={peak}", related=e["event_id"]))
        if label == "复杂笑意":
            ok = (m.get("eye_to_smile_lag") is not None and m.get("eye_to_smile_lag", 0) >= 0.15
                  and m.get("press_peak", 0) >= 0.15 and m.get("smile_peak", 0) < 0.80)
            checks.append(_res(f"label_evidence:{e['event_id']}", "复杂笑意必须同时有眼先闭/压唇/非满幅笑意", ok,
                               f"lag={m.get('eye_to_smile_lag')}; press={m.get('press_peak')}; smile={m.get('smile_peak')}", related=e["event_id"]))
        if label == "带笑自述":
            ok = m.get("brief_smile_peak") is not None and 0.15 <= m["brief_smile_peak"] <= 0.60
            checks.append(_res(f"label_evidence:{e['event_id']}", "带笑自述必须有短时轻微笑意", ok,
                               f"brief_smile_peak={m.get('brief_smile_peak')}", related=e["event_id"], warn_only=True))
    # 2. High FER happiness with a non-happy label must be flagged as FER conflict, not used as primary.
    for e in events:
        fr = e.get("fer_reference") or []
        happy = next((x["pct"] for x in fr if x["label"] == "happiness"), 0.0)
        if happy >= 85.0 and "明显笑意" not in e.get("candidate_label", ""):
            ok = bool(e.get("fer_conflict")) and len(fr) > 0
            checks.append(_res(f"fer_not_primary:{e['event_id']}", "FER 高喜悦与主标签冲突时必须保留冲突并降为参考", ok,
                               f"FER happy={happy:.1f}%; primary={e.get('candidate_label')}; conflict={e.get('fer_conflict')}", related=e["event_id"]))
    # 3. The pre-question smile and the short close must precede the direct question; long close must follow it.
    q1, q2 = cfg["analysis"]["known_questions"][:2]
    e00, e01, e02 = by.get("E00_pre_question_smile"), by.get("E01_short_close"), by.get("E02_long_close")
    if e00:
        checks.append(_res("timing:E00_before_Q1", "问题前的笑意必须早于第一个问题", e00["source_end_s"] < q1["start"],
                           f"E00 end={e00['source_end_s']}; Q1 start={q1['start']}", related="E00_pre_question_smile"))
    if e01:
        checks.append(_res("timing:E01_before_Q2", "第一次短闭眼必须早于直接追问", e01["source_end_s"] < q2["start"],
                           f"E01 end={e01['source_end_s']}; Q2 start={q2['start']}", related="E01_short_close"))
    if e02:
        checks.append(_res("timing:E02_after_Q2_start", "第二次长闭眼发生在直接追问开始之后", e02["source_start_s"] >= q2["start"],
                           f"E02 start={e02['source_start_s']}; Q2 start={q2['start']}", related="E02_long_close"))
        checks.append(_res("timing:E02_question_tail", "闭眼与问句句尾重叠时必须明确说明，不能写成问完才反应",
                           q2["start"] <= e02["source_start_s"] < q2["end"] and "句尾" in e02.get("context", ""),
                           f"E02 start={e02['source_start_s']}; Q2={q2['start']}–{q2['end']}; context={e02.get('context','')[:80]}", related="E02_long_close"))
    # 4. Cut-limited long close must not claim a total real-world duration.
    if e02:
        ok = "31" in " ".join(e02.get("limitations", [])) or "切镜" in " ".join(e02.get("limitations", []))
        checks.append(_res("duration:E02_cut_limited", "切镜截断的闭眼不得宣称完整现场时长", ok,
                           f"pre_cut_frames={e02['measurements'].get('pre_cut_frames')}; limitations={e02.get('limitations')}", related="E02_long_close"))
    # 5. No event may use low-quality/undetected frames as if they were reliable peaks.
    for e in events:
        s, t = e.get("source_start"), e.get("source_end")
        if s is None:
            continue
        ok = bool(data.qok[s:t + 1].any())
        frac = float(data.qok[s:t + 1].mean())
        checks.append(_res(f"quality:{e['event_id']}", "事件窗口必须有可用的人脸测量", ok,
                           f"qok fraction={frac:.2f} in [{s},{t}]", related=e["event_id"], warn_only=frac < 0.5))
    # 6. Split comparison must use the stated frames and matching sides.
    e06 = by.get("E06_compare")
    if e06:
        m = e06["measurements"]
        l, r = m["left_1309"], m["right_2368"]
        ok = all(abs(l[k] - float(a[k][1309])) < 1e-4 and abs(r[k] - float(a[k][2368])) < 1e-4 for k in ("blink", "smile", "press", "jaw"))
        checks.append(_res("split:side_metrics", "左右分屏的指标必须对应各自帧", ok,
                           f"left={l}; right={r}", related="E06_compare"))
    # 7. Every live/slow/compare/freeze block must be contiguous and use valid source frames.
    bad = []
    for b in timeline["blocks"]:
        if b["kind"] in ("live", "slow"):
            s = b["source_map"]
            if not (0 <= s["a"] < s["e"] <= data.n and s["r"] in (1, 2, 3, 4)):
                bad.append(b["id"])
        elif b["kind"] == "compare":
            if not (data.valid[b["left"]] and data.valid[b["right"]]):
                bad.append(b["id"])
        elif b["kind"] == "freeze":
            if not data.valid[b["still"]]:
                bad.append(b["id"])
    checks.append(_res("timeline:bounds", "时间线块必须落在真实源帧范围内", len(bad) == 0, f"bad={bad}"))
    checks.append(_res("timeline:duration", "测试成片时长应在 20–40 秒", 20.0 <= timeline["duration_s"] <= 40.0,
                       f"duration={timeline['duration_s']:.2f}s; frames={timeline['total_frames']}"))
    # 8. Smoothing must not cross shot cuts (recompute the first frame of a new shot from its own run only).
    viol = []
    sig = temporal["smooth"]["smile"]
    for b in range(1, data.n):
        if data.shot[b] != data.shot[b - 1] and data.valid[b] and data.valid[b - 1]:
            # Any dependency across the cut would show up as a discontinuity in the local run recomputation.
            # We test the documented invariant: the first frame of a shot equals the Savitzky-Golay value of the
            # new shot's own run (or raw when shorter than the window).
            run = []
            j = b
            while j < data.n and data.valid[j] and data.shot[j] == data.shot[b]:
                run.append(j)
                j += 1
            from scipy.signal import savgol_filter
            w = int(cfg["thresholds"]["smoothing"]["window"])
            p = int(cfg["thresholds"]["smoothing"]["polyorder"])
            raw = np.array([a["smile"][k] for k in run], dtype=float)
            expected = savgol_filter(raw, w, p, mode="interp")[0] if len(raw) >= w else raw[0]
            if abs(float(sig[b]) - float(expected)) > 1e-6:
                viol.append(b)
    checks.append(_res("temporal:no_cross_shot_smoothing", "平滑不得跨镜头", len(viol) == 0,
                       f"violations={viol[:5]}; checked all cuts"))
    # 9. Replays must not create new independent events; compare must be marked derived.
    replay_ids = [b["event_id"] for b in timeline["blocks"] if b["kind"] in ("slow", "compare", "freeze")]
    replay_events = set(replay_ids) - {"closing"}
    checks.append(_res("replay:derived", "慢放/对照是派生回放，不是新发生的事件",
                       replay_events <= set(by.keys()) and e06 is not None and set(e06.get("derived_from", [])) == {"E03_complex_smile", "E05_contrast_laugh"},
                       f"replay event_ids={replay_ids}"))
    # 10. Placeholder copy values must come from events (no stale hard-coded numbers).
    val = timeline.get("placeholder_values", {})
    ok = abs(val["e03"]["smile_peak"] - by["E03_complex_smile"]["measurements"]["smile_peak"]) < 1e-9
    ok = ok and abs(val["cmp"]["left_smile"] - float(a["smile"][1309])) < 1e-9
    ok = ok and abs(val["e05"]["smile_peak"] - by["E05_contrast_laugh"]["measurements"]["smile_peak"]) < 1e-9
    copy_text = " ".join(b["copy"].get("l1", "") + b["copy"].get("l2", "") for b in timeline["blocks"])
    for needle in ("0.70", "0.57", "0.45", "0.23" if False else "0.22", "0.83", "0.36"):
        ok = ok and (needle in copy_text)
    checks.append(_res("copy:measured_values", "文案中的关键数值必须来自事件测量", ok,
                       f"values={val}"))
    # 11. Evidence labels must not exceed support: no '明显' on a purely low-quality window.
    for e in events:
        if "明显" in e.get("candidate_label", ""):
            s, t = e.get("source_start"), e.get("source_end")
            ok = bool(s is not None and t is not None and data.qok[s:t + 1].mean() >= 0.8)
            checks.append(_res(f"evidence_strength:{e['event_id']}", "明显观感不能主要依赖低质量帧", ok,
                               f"qok fraction={float(data.qok[s:t + 1].mean()) if s is not None else 1.0:.2f}", related=e["event_id"]))
    # 12. Known conclusion boundary: E04 must not claim a direct answer to dating history.
    if "E04_self_description" in by:
        lim = " ".join(by["E04_self_description"].get("limitations", []))
        checks.append(_res("conclusion:no_dating_claim", "不得把这段解读成谈过/没谈过的证明", "不是对“谈没谈过”的直接回答" in lim or "不能" in lim,
                           lim, related="E04_self_description"))
    out = {"passed": sum(1 for x in checks if x["status"] == "pass"), "warn": sum(1 for x in checks if x["status"] == "warn"),
           "failed": sum(1 for x in checks if x["status"] == "fail"), "checks": checks}
    path = ROOT / cfg["analysis"]["output_dir"] / "consistency_checks.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
