"""Huang V5 structured events, candidates and ranking (rule-based; not calibrated emotions)."""
import json
import numpy as np

from .config import ROOT
from .baseline import robust_z
from .temporal import _episode_obj
from .smile_analysis import analyse_smile


def _fer_ref(data, i):
    zh = {"anger": "愤怒", "disgust": "厌恶", "fear": "恐惧", "happiness": "喜悦", "neutral": "中性", "sadness": "悲伤", "surprise": "惊讶"}
    return [{"label": k, "zh": zh.get(k, k), "pct": round(v * 100, 2)} for k, v in data.top_fer(i, 2)]


def _base(data, baseline, m):
    out = {}
    for k in ("smile", "press", "blink", "jaw", "squint", "browUp", "browDown"):
        if m.get(k) is not None:
            out[k] = {"value": round(float(m[k]), 4), "z_stable": round(robust_z(baseline, k, float(m[k]), "stable_neutral"), 2),
                      "stable_median": round(baseline["states"]["stable_neutral"]["stats"][k]["median"], 4)}
    return out


def _stage(data, i, label, value, note=""):
    v = float(value) if value is not None and np.isfinite(value) else None
    return {"frame": int(i), "time_s": round(i / 30, 4), "label": label, "value": round(v, 4) if v is not None else None, "note": note}


def _dialogue(cfg, film_ids):
    p = ROOT / cfg["analysis"]["output_dir"] / "dialogue_alignment.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        by = {x["id"]: x for x in d.get("utterances", [])}
        return [by[i] for i in film_ids if i in by]
    return []


def build_smile_events(data, temporal, baseline, cfg):
    """Split the continuous 916-957 smile into the two visible peaks (923 and 946)."""
    ev = temporal["smiles"][0]
    sm = temporal["smooth"]["smile"]
    raw = data.a["smile"]
    s, e = ev["start"], ev["end"]
    # Use the raw peaks (923 and 946) for reported values and the raw trough (940); keep smoothing only
    # for the onset/offset envelope. Smoothing overshoots the first peak to 1.0 and moves the apex to 921/945.
    p1 = s + int(np.nanargmax(raw[s:e + 1]))
    p2 = p1 + 5 + int(np.nanargmax(raw[p1 + 5:e + 1]))
    trough = p1 + int(np.argmin(raw[p1:p2 + 1]))
    parts = [(s, trough - 1, p1, "S01"), (trough, e, p2, "S02")]
    out = []
    for a, b, apex, sid in parts:
        o = _episode_obj(sm, data.a["smile"], data, [a, b], "smile", baseline)
        o["id"] = sid
        o["apex_blink"] = round(float(data.a["blink"][apex]), 5)
        o["apex_ear"] = round(float(data.a["ear"][apex]), 5)
        o["apex_jaw"] = round(float(data.a["jaw"][apex]), 5)
        o["apex_press"] = round(float(data.a["press"][apex]), 5)
        o["apex_browDown"] = round(float(data.a["browDown"][apex]), 5)
        o["apex_browUp"] = round(float(data.a["browUp"][apex]), 5)
        o["apex_fer_happy"] = round(float(data.fer_display[apex, 3] * 100), 3) if np.isfinite(data.fer_display[apex, 3]) else None
        se = analyse_smile(o, data, temporal, baseline, cfg)
        se.update({
            "start": a, "end": b, "apex": apex, "start_s": round(a / 30, 4), "end_s": round(b / 30, 4), "apex_s": round(apex / 30, 4),
            "smile_peak": round(float(raw[apex]), 5), "smile_peak_raw": round(float(raw[apex]), 5), "raw_peak_value": round(float(raw[apex]), 5),
            "blink_at_apex": round(float(data.a["blink"][apex]), 5), "ear_at_apex": round(float(data.a["ear"][apex]), 5),
            "jaw_at_apex": round(float(data.a["jaw"][apex]), 5), "press_at_apex": round(float(data.a["press"][apex]), 5),
            "eye_closed_at_apex": bool(data.a["blink"][apex] >= 0.45),
            "smile_start_raw": round(float(raw[a]), 5),
            "peak_basis": "raw eyeBlink/mouthSmile max at 923/946 (smoothed apex would overshoot to 1.0 at 921/945)",
        })
        se["trough_frame"] = int(trough)
        se["trough_smile"] = round(float(raw[trough]), 4)
        out.append(se)
    out[0].update({"candidate_label": "明显笑意（笑到闭眼）", "subtype": "接住玩笑的“对”", "eye_closed_at_apex": True,
                   "alternative_explanations": ["被苏醒的玩笑逗笑", "顺着玩笑接话的低头笑", "真实开心程度不能由系数确定"]})
    out[1].update({"candidate_label": "明显笑意（笑开）", "subtype": "抬头说“也不是”", "eye_closed_at_apex": False,
                   "alternative_explanations": ["被现场气氛逗笑", "先接玩笑再改口", "真实开心程度不能由系数确定"]})
    (ROOT / cfg["analysis"]["output_dir"] / "smile_events.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def build_events(data, temporal, smiles, baseline, cfg, audio_summary=None):
    by = {x["event_id"]: x for x in smiles}
    s1, s2 = smiles[0], smiles[1]
    b07 = min([b for b in temporal["blinks"] if b["start"] >= 1200], key=lambda x: x["start"])
    b06 = min([b for b in temporal["blinks"] if 990 <= b["start"] <= 1005], key=lambda x: x["start"])
    b12 = min([b for b in temporal["blinks"] if 1820 <= b["start"] <= 1845], key=lambda x: x["start"])
    A = data.a
    # raw-eye evidence for 1204-1212: 9 frames with eyeBlink >= 0.70, EAR <= 0.06
    close = list(range(1204, 1213))
    close_peak = 1206
    h01 = 923; h02 = 946; trough = 940
    h04 = 1204; h05 = 1204
    events = []
    events.append({
        "event_id": "H01_dui_smile", "source_start": 916, "source_peak": h01, "source_end": 939,
        "source_start_s": round(916 / 30, 4), "source_peak_s": round(h01 / 30, 4), "source_end_s": round(939 / 30, 4),
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U19"]),
        "context": "苏醒打趣“是想留在第二季自己去是不是？”；她低头、眼睛笑到闭合，接了一声“对”。",
        "observations": [
            f"嘴角上提峰 {s1['smile_peak']:.3f}（原片 30.77 秒），比“也不是”早 23 帧（0.77 秒）。",
            f"峰值时 eyeBlink {s1['blink_at_apex']:.2f}、EAR {s1['ear_at_apex']:.3f}，眼睛几乎闭合；下颌 {s1['jaw_at_apex']:.2f}，双唇 {s1['press_at_apex']:.2f}。",
            "FER 参考：喜悦约 99.9%；与“笑”外观一致，但不能说明她是否真开心、是否答应去第二季。",
        ],
        "measurements": {"smile_peak": s1["smile_peak"], "smile_raw_peak": s1["raw_peak_value"], "blink_at_apex": s1["blink_at_apex"],
                         "ear_at_apex": s1["ear_at_apex"], "jaw_at_apex": s1["jaw_at_apex"], "press_at_apex": s1["press_at_apex"],
                         "fer_happy_at_apex_pct": s1["fer_happy_at_apex_pct"]},
        "temporal_sequence": [_stage(data, 916, "smile_onset", A["smile"][916]), _stage(data, 921, "eye_close_peak", A["blink"][921]),
                              _stage(data, h01, "smile_apex", A["smile"][h01]), _stage(data, 939, "smile_end", A["smile"][939])],
        "candidate_label": "明显笑意（笑到闭眼）", "subtype": "接住玩笑的“对”",
        "evidence_strength": "较强（可见动作与语境一致，真实开心程度不确定）",
        "interpretations": [{"label": "明显笑意（笑到闭眼）", "role": "主要观感", "support": ["嘴角峰 0.956", "下颌 0.06、双唇 0.13，不是先压唇再小笑", "低头/闭眼与笑同时"]},
                            {"label": "顺着玩笑接话", "role": "语境候选", "support": ["苏醒问是否留到第二季，她接“对”", "下一句立刻“也不是”"]}],
        "alternative_explanations": ["被苏醒的玩笑逗笑", "顺着玩笑接话的低头笑", "开心程度无法由系数确定", "节目笑声/现场气氛强化了“笑”的读感"],
        "limitations": ["嘴角 0.956、FER≈99.9% 只说明可见笑的外观；不能当“真开心”或“答应去第二季”的证明", "低头/闭眼可能是笑到眯眼，不是独立情绪"],
        "evidence_quality": "中高（动作清楚；原因与真实情绪未定）", "fer_reference": _fer_ref(data, h01), "fer_conflict": False,
        "baseline_comparison": _base(data, baseline, {"smile": s1["smile_peak"], "jaw": s1["jaw_at_apex"], "press": s1["press_at_apex"], "blink": s1["blink_at_apex"]}),
        "importance": 0.88, "render_cues": [923],
    })
    events.append({
        "event_id": "H02_yeshi_smile", "source_start": 940, "source_peak": h02, "source_end": 957,
        "source_start_s": round(940 / 30, 4), "source_peak_s": round(h02 / 30, 4), "source_end_s": round(957 / 30, 4),
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U20"]),
        "context": "“对”之后紧接着改口“也不是”；嘴角先收到 0.29，再抬头笑开到 0.915，下颌明显张开。",
        "observations": [
            f"嘴角峰 {s2['smile_peak']:.3f}，与 H01 峰相距 23 帧（0.767 秒）；中间最低 {smiles[0]['trough_smile']:.3f}（原片 31.33 秒）。",
            f"峰值时 eyeBlink {s2['blink_at_apex']:.2f}、EAR {s2['ear_at_apex']:.3f}，眼睛未完全闭合；下颌 {s2['jaw_at_apex']:.2f}、双唇 {s2['press_at_apex']:.2f}。",
            "FER 参考：喜悦约 100%；两套高喜悦分之间，动作上是“收口→再笑开”。",
        ],
        "measurements": {"smile_peak": s2["smile_peak"], "smile_raw_peak": s2["raw_peak_value"], "blink_at_apex": s2["blink_at_apex"],
                         "ear_at_apex": s2["ear_at_apex"], "jaw_at_apex": s2["jaw_at_apex"], "press_at_apex": s2["press_at_apex"],
                         "fer_happy_at_apex_pct": s2["fer_happy_at_apex_pct"], "trough_smile": smiles[0]["trough_smile"]},
        "temporal_sequence": [_stage(data, 940, "trough", A["smile"][940]), _stage(data, h02, "smile_apex", A["smile"][h02]),
                              _stage(data, 955, "smile_decay", A["smile"][955]), _stage(data, 957, "smile_end", A["smile"][957])],
        "candidate_label": "明显笑意（笑开）", "subtype": "抬头说“也不是”",
        "evidence_strength": "较强（可见动作；含义不唯一）",
        "interpretations": [{"label": "明显笑意（笑开）", "role": "主要观感", "support": ["嘴角峰 0.915", "下颌 0.22、双唇 0.04，笑开时口部打开"]},
                            {"label": "笑着改口", "role": "语境候选", "support": ["“对”后 0.77 秒又说“也不是”", "下一句开始解释为什么没问"]}],
        "alternative_explanations": ["被现场逗笑", "用笑缓和“改口”", "先接玩笑再澄清", "真实开心程度不能由系数确定"],
        "limitations": ["FER 两帧都近 100%，但无法区分“答应”与“改口”的心理含义", "“也不是”具体否认什么，需要听她后面的解释，不能只看笑"],
        "evidence_quality": "中高（动作清楚；含义靠语境）", "fer_reference": _fer_ref(data, h02), "fer_conflict": False,
        "baseline_comparison": _base(data, baseline, {"smile": s2["smile_peak"], "jaw": s2["jaw_at_apex"], "press": s2["press_at_apex"], "blink": s2["blink_at_apex"]}),
        "importance": 0.86, "render_cues": [946],
    })
    events.append({
        "event_id": "H03_two_smiles", "source_start": None, "source_peak": None, "source_end": None,
        "source_start_s": None, "source_peak_s": None, "source_end_s": None,
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U19", "U20"]),
        "context": "把“对”和“也不是”拆成两段慢放：同一次问答里，嘴角 0.956 → 0.290 → 0.915，两次峰相隔 23 帧；FER 参考却都近满分。",
        "observations": [
            "H01 与 H02 的嘴角峰 0.956 / 0.915，中间谷 0.290（原片 923 / 940 / 946 帧）。",
            "间隔 23 帧 = 0.767 秒；FER 参考：99.92% → 99.95% → 100%，几乎不动。",
            "动作上两次笑之间确实收了口；这不是“FER 分变了”才有的结论。",
        ],
        "measurements": {"left_923": {"smile": round(float(A["smile"][923]), 4), "blink": round(float(A["blink"][923]), 4), "jaw": round(float(A["jaw"][923]), 4), "press": round(float(A["press"][923]), 4)},
                         "trough_940": {"smile": round(float(A["smile"][940]), 4), "fer_happy_pct": round(float(data.fer_display[940, 3] * 100), 2)},
                         "right_946": {"smile": round(float(A["smile"][946]), 4), "blink": round(float(A["blink"][946]), 4), "jaw": round(float(A["jaw"][946]), 4), "press": round(float(A["press"][946]), 4)},
                         "gap_frames": 23, "gap_s": 0.7667, "fer_left_pct": round(float(data.fer_display[923, 3] * 100), 2), "fer_right_pct": round(float(data.fer_display[946, 3] * 100), 2)},
        "temporal_sequence": [_stage(data, 923, "dui_smile_peak", A["smile"][923]), _stage(data, 940, "trough", A["smile"][940]), _stage(data, 946, "yeshi_smile_peak", A["smile"][946])],
        "candidate_label": "两次笑开，中间收口", "subtype": "对 → 也不是",
        "evidence_strength": "较强（同一人物、同一问答、同镜头）",
        "interpretations": [{"label": "两次笑开，中间收口", "role": "可见动作", "support": ["0.956 → 0.290 → 0.915", "23 帧间隔 0.767 秒", "FER 参考近满分、几乎不动"]},
                            {"label": "先接玩笑再改口", "role": "语境候选", "support": ["“对”与“也不是”只隔 0.77 秒", "后续话题转回“为什么没问”"]}],
        "alternative_explanations": ["第一次是接玩笑的笑，第二次是改口时的笑", "句间换气/口型也会改变嘴角", "FER 无法判断改口的真实动机", "不能据此判断她是否真想去第二季"],
        "limitations": ["0.77 秒的间隔是嘴角峰间隔，不等于“思考时间”", "“对/也不是”的具体含义以她后面的解释为准", "回放为派生；慢放不提供新的心理信息"],
        "evidence_quality": "高（动作对照）", "fer_reference": _fer_ref(data, 946), "fer_conflict": False,
        "baseline_comparison": _base(data, baseline, {"smile": A["smile"][923], "jaw": A["jaw"][946]}),
        "derived_from": ["H01_dui_smile", "H02_yeshi_smile"], "importance": 0.94, "render_cues": [923, 940, 946],
    })
    close_obs = [
        "原片 40.13–40.40 秒（1204–1212，共 9 帧）eyeBlink 0.70–0.82，EAR 0.016–0.060；嘴角全程 0.00。",
        "峰值 0.821（1206）；此前 40.0 秒嘴角 0.00；手势摊开、重复“不”出现在这段声音里。",
        "FER 参考在 1204 为中性 99.64%；与“紧绷/为难”的听感并不一致——FER 不能裁决。",
    ]
    events.append({
        "event_id": "H04_long_close", "source_start": 1204, "source_peak": close_peak, "source_end": 1212,
        "source_start_s": round(1204 / 30, 4), "source_peak_s": round(close_peak / 30, 4), "source_end_s": round(1212 / 30, 4),
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U28"]),
        "context": "说到当时“已经不联系了”，她重复“不”、摊手，眼睛接近闭合；这段闭眼与前面接到“第二季”玩笑时带笑闭眼，放在一起对照。",
        "observations": close_obs,
        "measurements": {"close_frames": 9, "close_duration": 0.3, "blink_peak": round(float(max(A["blink"][f] for f in close)), 4),
                         "ear_min": round(float(min(A["ear"][f] for f in close)), 4), "smile_max": round(float(max(A["smile"][f] for f in close)), 4),
                         "fer_neutral_at_start_pct": round(float(data.fer_display[1204, 4] * 100), 2)},
        "temporal_sequence": [_stage(data, 1204, "close_onset", A["blink"][1204]), _stage(data, 1206, "close_peak", A["blink"][1206]), _stage(data, 1212, "close_end", A["blink"][1212])],
        "candidate_label": "长闭眼（紧绷）", "subtype": "说“不联系了”时",
        "evidence_strength": "中等（闭眼明确；含义靠声音/手势/语境）",
        "interpretations": [{"label": "长闭眼（紧绷）", "role": "主要观感", "support": ["9 帧 eyeBlink 0.70–0.82", "EAR 最低 0.016", "嘴角全程 0"]},
                            {"label": "一句说得吃力", "role": "语境候选", "support": ["重复“不”、摊手", "后面接“算了吧”"]}],
        "alternative_explanations": ["自然眨眼", "闭眼叹气/整理措辞", "说到“不联系”时的为难或无奈", "眼镜反光/低头造成 EAR 降低"],
        "limitations": ["FER 参考为中性 99.64%，与“为难”的读感不同；FER 只说明外观，不能证明她没有情绪", "闭眼 9 帧按 raw eyeBlink≥0.70；平滑值到 1213 仍略高", "没有语音情感/声纹；手势来自原片与前轮复核"],
        "evidence_quality": "中（动作清楚，含义不唯一）", "fer_reference": _fer_ref(data, 1204), "fer_conflict": True,
        "baseline_comparison": _base(data, baseline, {"blink": 0.821, "smile": 0.0, "press": float(A["press"][1206])}),
        "importance": 0.9, "render_cues": [1204, 1206, 1212],
    })
    events.append({
        "event_id": "H05_compare_closes", "source_start": None, "source_peak": None, "source_end": None,
        "source_start_s": None, "source_peak_s": None, "source_end_s": None,
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U19", "U28"]),
        "context": "两次都快闭眼：一次是接到“第二季”玩笑的“对”，嘴角 0.95；一次是说“不联系了”，嘴角 0.00。并排看同一个动作放在不同句子里。",
        "observations": [
            "左边原片 30.70 秒（921）：eyeBlink 0.717、EAR 0.041、嘴角 0.950；右边原片 40.13 秒（1204）：eyeBlink 0.793、EAR 0.027、嘴角 0.000。",
            "两次 FER 参考：喜悦 99.81% vs 中性 99.64%；与“带笑闭眼/无笑闭眼”的动作差一致，但不能说明内心。",
            "对照的是“闭眼时嘴角在做什么”，不是给两次闭眼排名谁更真。",
        ],
        "measurements": {"left_921": {"blink": round(float(A["blink"][921]), 4), "ear": round(float(A["ear"][921]), 4), "smile": round(float(A["smile"][921]), 4), "fer_happy_pct": round(float(data.fer_display[921, 3] * 100), 2)},
                         "right_1204": {"blink": round(float(A["blink"][1204]), 4), "ear": round(float(A["ear"][1204]), 4), "smile": round(float(A["smile"][1204]), 4), "fer_neutral_pct": round(float(data.fer_display[1204, 4] * 100), 2)}},
        "temporal_sequence": [],
        "candidate_label": "同样闭眼，嘴角不同", "subtype": "对 vs 不联系了",
        "evidence_strength": "较强（同人物同动作系数的并排对照）",
        "interpretations": [{"label": "同样闭眼，嘴角不同", "role": "可见动作", "support": ["左：笑到闭眼，嘴角 0.95", "右：嘴角平，eyeBlink 0.79 / EAR 0.027"]},
                            {"label": "闭眼本身不是情绪", "role": "方法边界", "support": ["两次闭眼 FER 参考一个近喜悦、一个近中性", "必须连嘴角、声音、手势和语境一起读"]}],
        "alternative_explanations": ["左：笑到眯眼/低头；右：眨眼、叹气、低头或为难", "两次镜头距离和角度不同，EAR/eyeBlink 不完全可比", "回放为派生，不是新事件"],
        "limitations": ["不是“哪一个闭眼更真实”的判决；只说明可见动作结构", "左为源 921 帧；右为源 1204 帧；成片回放中右图会继续移动", "FER 在两次都近满分/近中性，不能用来裁决“为难”"],
        "evidence_quality": "高（对照展示）", "fer_reference": [], "fer_conflict": False,
        "derived_from": ["H01_dui_smile", "H04_long_close"], "importance": 0.92, "render_cues": [1191, 1211],
    })
    pause = None
    if audio_summary:
        ps = [p for p in audio_summary.get("window_checks", {}).get("wobizhi", {}).get("pause_segments", []) if 980 <= p["start_frame"] <= 1010]
        pause = ps[0] if ps else None
    events.append({
        "event_id": "H06_wobizhi_pause", "source_start": 960, "source_peak": 1002, "source_end": 1036,
        "source_start_s": round(960 / 30, 4), "source_peak_s": round(1002 / 30, 4), "source_end_s": round(1036 / 30, 4),
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U21", "U22", "U23", "U24"]),
        "context": "她解释“这个答案……我有了，好像”，随后补“所以我没问”。原片停顿/找词在声音里比脸上明显。",
        "observations": [
            f"“答案”后音频活动出现约 {pause['duration_s']:.2f} 秒停顿（原片 {pause['start_s']:.2f}–{pause['end_s']:.2f} 秒，源片音轨；含现场音乐，VAD 只是活动近似）。" if pause else "源片音频活动门未检出可靠停顿；不能据此定量“停了半秒”。",
            f"表情：b06 {b06['start']}–{b06['end']}（{b06['frames']} 帧）眼色轻微闭合；嘴角接近 0；FER 参考以中性为主。",
            "“好像”是句尾补上的词；它是话术上的留余地，不等于撒谎或真实想法。",
        ],
        "measurements": {"blink_event": b06["id"], "blink_frames": b06["frames"], "blink_peak": b06["peak"], "pause_s": pause["duration_s"] if pause else None,
                         "pause_source_frames": [pause["start_frame"], pause["end_frame"]] if pause else None,
                         "fer_neutral_at_1002_pct": round(float(data.fer_display[1002, 4] * 100), 2)},
        "temporal_sequence": [_stage(data, 985, "speech_pause_start", A["smile"][985]), _stage(data, 1002, "blink_peak", b06["peak"]), _stage(data, 1020, "ruoxiang", A["smile"][1020])],
        "candidate_label": "停顿/找词", "subtype": "“我有了，好像”",
        "evidence_strength": "有限（脸上没有强表情；主要靠声音与语境）",
        "interpretations": [{"label": "停顿/找词", "role": "主要观感", "support": ["“答案”后约 0.47 秒活动间隙", "句尾补“好像”", "嘴角接近 0"]},
                            {"label": "给答案留余地", "role": "语境候选", "support": ["“我有了”后加“好像”", "后面解释“所以我没问”"]}],
        "alternative_explanations": ["正常换气/找词停顿", "面对镜头在组织语言", "节目剪辑/音乐影响 VAD 停顿测量", "不能据此判断她在隐瞒或说谎"],
        "limitations": ["原片音轨含现场音乐；VAD 活动度高（全片约 98.5%），停顿检测不可靠；“约半秒”只是源音频近似", "无 ASR/声纹；词界来自 V3 字幕", "本段 replay 为 2× 慢放"],
        "evidence_quality": "有限（音频/语境为主）", "fer_reference": _fer_ref(data, 1002), "fer_conflict": False,
        "importance": 0.66, "render_cues": [985, 1012],
    })
    events.append({
        "event_id": "H07_suanleba", "source_start": 1484, "source_peak": 1491, "source_end": 1542,
        "source_start_s": round(1484 / 30, 4), "source_peak_s": round(1491 / 30, 4), "source_end_s": round(1542 / 30, 4),
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U34", "U35", "U36"]),
        "context": "她摆着手拖长“没法儿”，连说两遍“算了吧”；脸上没有强笑/强闭眼。V3 的反问文案保留，V5 把“后一句低约 2 分贝”按 V3 音轨重测改为约 1.2 dB。",
        "observations": [
            "V3 成片音轨分段 RMS：第一遍“算了吧” −15.37 dBFS，第二遍（含“算了吧，算了吧”）−16.59 dBFS，差约 1.2 dB。",
            f"脸上：嘴角 0.00–0.01、browUp {float(np.nanmax(A['browUp'][1484:1542])):.2f}；没有足以独立判“低落”的动作。",
            "“算了吧”重复两遍是声音/手势/语境事件；不能把 FER 中性或眉部当作内心证据。",
        ],
        "measurements": {"first_suanleba_rms_dbfs": -15.37, "second_suanleba_rms_dbfs": -16.59, "second_minus_first_db": -1.22,
                         "smile_max": round(float(np.nanmax(A["smile"][1484:1542])), 4), "browUp_max": round(float(np.nanmax(A["browUp"][1484:1542])), 4)},
        "temporal_sequence": [_stage(data, 1484, "wufa", A["browUp"][1484]), _stage(data, 1491, "first_suanleba", A["browUp"][1491]), _stage(data, 1542, "end", A["browUp"][1542])],
        "candidate_label": "重复/收尾", "subtype": "两遍“算了吧”",
        "evidence_strength": "有限（以原声/语境为主；脸上无强动作）",
        "interpretations": [{"label": "重复/收尾", "role": "主要观感", "support": ["连说两遍“算了吧”", "后一句 V3 音轨 RMS 低约 1.2 dB", "脸上嘴角平、无明显压唇"]},
                            {"label": "第一遍收尾，第二遍自言自语", "role": "编辑解读（V3 保留）", "support": ["重复与降低音量", "摆手动作（原片，本轮未自动跟踪）"]}],
        "alternative_explanations": ["口播收尾的重复", "说话时自然降低音量", "摆手/镜头节奏影响听感", "不能仅凭此判断“低落”程度"],
        "limitations": ["V3 原文“约 2 分贝”在 V3 音轨上重测为约 1.2 dB，已改文案", "V3 成片音轨含慢放器乐/混音，不是纯人声；RMS 不是语音情感指标", "花瓣/手势/镜头剪辑影响听感"],
        "evidence_quality": "有限（音频/语境）", "fer_reference": _fer_ref(data, 1491), "fer_conflict": False,
        "importance": 0.62, "render_cues": [1491],
    })
    events.append({
        "event_id": "H08_bieren", "source_start": 1812, "source_peak": 1832, "source_end": 1887,
        "source_start_s": round(1812 / 30, 4), "source_peak_s": round(1832 / 30, 4), "source_end_s": round(1887 / 30, 4),
        "speaker": "黄婷婷", "dialogue": _dialogue(cfg, ["U42", "U43", "U44"]),
        "context": "她说“从……别人那儿看到的一些……截图”，中间合眼、停顿、视线落下；0.5× 回看的是“别人那儿”，不是“截图”本身。",
        "observations": [
            f"原片 61.07–61.27（{b12['id']}，{b12['frames']} 帧）eyeBlink 峰值 {b12['peak']:.2f}；1872 年起嘴角约 0.00。",
            "眼神下落/找词的读法来自原片画面与前轮复核；V5 无自动视线追踪，不把它写成量化眼动指标。",
            "FER 参考在该段以中性为主（1722 帧中性 95.15%）；不能据此证明‘思索’或‘回避’。",
        ],
        "measurements": {"blink_frames": b12["frames"], "blink_peak": round(float(b12["peak"]), 4), "smile_at_1872": round(float(A["smile"][1872]), 4),
                         "fer_neutral_at_1722_pct": round(float(data.fer_display[1722, 4] * 100), 2)},
        "temporal_sequence": [_stage(data, 1812, "start", A["browUp"][1812]), _stage(data, 1832, "blink_peak", b12["peak"]), _stage(data, 1872, "bieren", A["smile"][1872])],
        "candidate_label": "垂眼/思索", "subtype": "“别人那儿”",
        "evidence_strength": "有限（眼神/语境为主；只有眨眼是自动动作）",
        "interpretations": [{"label": "垂眼/思索", "role": "主要观感", "support": ["61.07s 合眼 6 帧", "随后视线落向下方（原片/前轮复核）", "连续停顿后接“别人那儿”"]},
                            {"label": "找词/组织语言", "role": "替代解释", "support": ["“从”后停顿、“一些”后又停", "句子较长、信息量大"]}],
        "alternative_explanations": ["正常眨眼", "低头/找词", "在回忆朋友转述的内容", "镜头/字幕遮挡视线"],
        "limitations": ["V5 没有自动视线跟踪；“视线落下”是人工读片，不是量化凝视", "0.5× 回放是派生；不能据此确认她在回避什么", "无 ASR/声纹；词界来自 V3 字幕"],
        "evidence_quality": "有限（语境/人工读片）", "fer_reference": _fer_ref(data, 1722), "fer_conflict": False,
        "importance": 0.6, "render_cues": [1832],
    })
    events.append({
        "event_id": "H09_fer_disgust", "source_start": None, "source_peak": 1158, "source_end": None,
        "source_start_s": None, "source_peak_s": round(1158 / 30, 4), "source_end_s": None,
        "speaker": "黄婷婷", "dialogue": [],
        "context": "FER 参考在 38.60 秒（1158）显示厌恶 61.44%、48.47 秒（1454）显示厌恶 60.07%；旧 V3 把大字写成“凝重/纠结”。V5 把这两帧当作 FER 与动作/语境不一致的负例。",
        "observations": [
            f"1158：FER 参考 厌恶 61.44%（raw 68.12%）、中性 38.20%；动作 smile {float(A['smile'][1158]):.3f}、blink {float(A['blink'][1158]):.2f}、press {float(A['press'][1158]):.3f}、browDown {float(A['browDown'][1158]):.3f}。",
            f"1454：FER 参考 厌恶 60.07%（raw 80.55%）、中性 39.50%；动作 smile {float(A['smile'][1454]):.3f}、blink {float(A['blink'][1454]):.2f}、press {float(A['press'][1454]):.3f}、browDown {float(A['browDown'][1454]):.3f}。",
            "两帧均 qok（facePx 97.5/94.6、yaw −17.8/−3.7°），不能用低质量解释；但动作上没有与“厌恶”一致的强压唇/皱眉，语境在讲旧关系与决定。FER 可能是口型/嘴部外观偏移。",
        ],
        "measurements": {"frame_1158": {"fer_disgust_pct": round(float(data.fer_display[1158, 1] * 100), 2), "fer_neutral_pct": round(float(data.fer_display[1158, 4] * 100), 2), "smile": round(float(A["smile"][1158]), 4), "press": round(float(A["press"][1158]), 4), "browDown": round(float(A["browDown"][1158]), 4)},
                         "frame_1454": {"fer_disgust_pct": round(float(data.fer_display[1454, 1] * 100), 2), "fer_neutral_pct": round(float(data.fer_display[1454, 4] * 100), 2), "smile": round(float(A["smile"][1454]), 4), "press": round(float(A["press"][1454]), 4), "browDown": round(float(A["browDown"][1454]), 4)}},
        "temporal_sequence": [_stage(data, 1158, "fer_disgust_high", A["press"][1158]), _stage(data, 1454, "fer_disgust_high", A["press"][1454])],
        "candidate_label": "FER 参考与动作/语境不一致", "subtype": "厌恶高分负例",
        "evidence_strength": "参考用；不支撑“厌恶”主标签",
        "interpretations": [{"label": "FER 参考与动作/语境不一致", "role": "审计负例", "support": ["两帧厌恶 60%+", "但 smile/低 browDown/低 press，语境是旧关系与决定"]},
                            {"label": "不宜把厌恶当主结论", "role": "方法边界", "support": ["口型/绷嘴/镜头/灯光可能影响 FER", "旧 V3 已用“凝重/纠结”而非“厌恶”做编辑词"]}],
        "alternative_explanations": ["说话时嘴唇收紧/口型被 FER 读成厌恶", "眼镜反光、角度、压缩", "她确实有些复杂情绪，但“厌恶 60%”不是可校准读数"],
        "limitations": ["FER 输出是 7 类外观分类，不能当情绪概率", "没有人工情绪金标；不能证明她“不厌恶”，只能说 FER 分数不能单独支撑", "旧 V3 大字“凝重/纠结”仍属编辑解读"],
        "evidence_quality": "中（质量可，但 FER-动作不一致）", "fer_reference": _fer_ref(data, 1158), "fer_conflict": True,
        "importance": 0.72, "render_cues": [1158, 1454],
    })
    f697 = 697
    events.append({
        "event_id": "H10_paper_smile_lowq", "source_start": 695, "source_peak": f697, "source_end": 703,
        "source_start_s": round(695 / 30, 4), "source_peak_s": round(f697 / 30, 4), "source_end_s": round(703 / 30, 4),
        "speaker": "黄婷婷", "dialogue": [],
        "context": "V3 卡片写“纸笔一递，她才笑开”；但原片 697 帧（23.23 秒）facePx 小、处于低质量门控，FER/动作数值不应作为主证据。",
        "observations": [
            f"697 帧 raw smile {float(A['smile'][f697]):.3f}，但 facePx {float(A['facePx'][f697]):.1f}、yaw {float(A['yaw'][f697]):.1f}°、qok=False；按 V5 门控隐藏数值、仅保留语境。",
            "V3 旧版同样对低质量帧不显示 FER 数值；V5 进一步不把它计入微笑事件/基线主证据。",
            "这段“笑开”的读法来自原片动作+纸笔/玩笑语境，不是 FER 高喜悦分。",
        ],
        "measurements": {"raw_smile": round(float(A["smile"][f697]), 4), "facePx": round(float(A["facePx"][f697]), 1), "yaw": round(float(A["yaw"][f697]), 1), "qok": False, "fer_display": None},
        "temporal_sequence": [_stage(data, 697, "raw_smile_peak_lowq", A["smile"][697])],
        "candidate_label": "低质量帧的“纸笔笑”", "subtype": "只作语境，不作主证据",
        "evidence_strength": "低（facePx<60；数值不可作主证据）",
        "interpretations": [{"label": "低质量帧的“纸笔笑”", "role": "语境候选", "support": ["raw smile 0.657", "纸笔/写下名字的玩笑", "但 facePx 小于 60"]},
                            {"label": "不进入主证据", "role": "质量门控", "support": ["V5 隐藏低质量数值", "不把该帧计入 smile_events"]}],
        "alternative_explanations": ["低质量小脸/角度造成的系数误读", "画面外笑因（纸笔/玩笑）", "镜头切换/遮挡"],
        "limitations": ["facePx<60；qok=False", "无人工标注；纸笔语境来自旧 V3 文案/原片", "不能把这一帧的 raw smile 当主结论"],
        "evidence_quality": "低（门控）", "fer_reference": [], "fer_conflict": False,
        "importance": 0.35, "render_cues": [697],
    })
    # attach derived / sorted ranking
    events.sort(key=lambda e: -e["importance"])
    for k, e in enumerate(events, 1):
        e["rank"] = k
    ranking = [{"rank": e["rank"], "event_id": e["event_id"], "importance_score": e["importance"],
                "note": "内部证据/叙事排序；不是情绪概率；H10 为低质量负例，H09 为 FER 负例。"} for e in events]
    (ROOT / cfg["analysis"]["output_dir"] / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
    interp = [{"event_id": e["event_id"], "candidate_label": e["candidate_label"], "subtype": e["subtype"],
               "evidence_strength": e["evidence_strength"], "observations": e["observations"], "measurements": e["measurements"],
               "interpretations": e["interpretations"], "alternative_explanations": e["alternative_explanations"],
               "limitations": e["limitations"], "fer_reference": e["fer_reference"], "fer_conflict": e["fer_conflict"],
               "origin": "rule_based_candidates_from_measurements_plus_editorial_context"} for e in events]
    (ROOT / cfg["analysis"]["output_dir"] / "interpretations.json").write_text(json.dumps(interp, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / cfg["analysis"]["output_dir"] / "event_ranking.json").write_text(json.dumps(ranking, ensure_ascii=False, indent=1), encoding="utf-8")
    return events
