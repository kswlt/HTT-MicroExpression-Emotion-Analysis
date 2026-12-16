"""Structured events and transparent candidate readings.

Visible actions come from MediaPipe coefficients/geometry; FER is retained as a clearly labelled
auxiliary classifier. Candidate labels are rule-based editorial readings, not calibrated emotions.
"""
import json
import numpy as np

from .baseline import robust_z
from .config import ROOT


def _dialogue(cfg, ids):
    """Prefer the audio-refined alignment written by audio_analysis.py; fall back to config."""
    p = ROOT / cfg["analysis"]["output_dir"] / "dialogue_alignment.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            by = {u["id"]: u for u in d.get("utterances", [])}
            out = [by[i] for i in ids if i in by]
            if len(out) == len(ids):
                return out
        except Exception:
            pass
    return [d for d in cfg["analysis"]["known_dialogue"] if d["id"] in ids]


def _fcopy(x, fmt=".2f"):
    return format(float(x), fmt) if x is not None and np.isfinite(x) else "—"


def _fer_ref(data, i):
    return [{"label": k, "pct": round(v * 100, 2)} for k, v in data.top_fer(i, 2)]


def _baseline_compare(data, baseline, measurements):
    out = {}
    for k in ("smile", "press", "blink", "jaw", "squint", "browUp", "browDown"):
        if k in measurements and measurements[k] is not None:
            out[k] = {
                "value": round(float(measurements[k]), 4),
                "z_stable": round(robust_z(baseline, k, float(measurements[k]), "stable_neutral"), 2),
                "stable_median": round(baseline["states"]["stable_neutral"]["stats"][k]["median"], 4),
            }
    return out


def _stage(data, i, label, value, note=""):
    return {
        "frame": int(i), "time_s": round(i / data.fps, 4),
        "label": label, "value": round(float(value), 4) if value is not None and np.isfinite(value) else None,
        "note": note,
    }


def build_events(data, temporal, smile_events, baseline, cfg):
    blinks = temporal["blinks"]
    sm = smile_events
    # Pick by measured behaviour, not by a fixed emotion label.
    e00 = max([s for s in sm if s["end"] < 1028 and s["smile_peak"] > 0.5], key=lambda x: x["smile_peak"], default=None)
    b01 = min([b for b in blinks if 1200 <= b["start"] < 1250 and b["frames"] <= 12], key=lambda x: x["start"], default=None)
    s_after = min([s for s in sm if b01 and b01["end"] <= s["start"] < 1253], key=lambda x: x["start"], default=None)
    b02 = min([b for b in blinks if 1280 <= b["start"] < 1300], key=lambda x: x["start"], default=None)
    b02b = min([b for b in blinks if b02 and b02["end"] < b["start"] <= 1365], key=lambda x: x["start"], default=None)
    s03 = next((s for s in sm if s["eye_closed_at_apex"] and s["cut_bridged"]), None)
    s04 = next((s for s in sm if 1440 <= s["start"] < 1490), None)
    s05 = max([s for s in sm if s["start"] > 2300 and s["smile_peak"] > 0.65], key=lambda x: x["smile_peak"], default=None)
    if not all([e00, b01, b02, s03, s05]):
        raise RuntimeError("core event detection incomplete: %s" % [bool(x) for x in [e00, b01, b02, s03, s05]])

    events = []
    # E00: pre-question smile.
    apex = e00["apex"]
    events.append({
        "event_id": "E00_pre_question_smile",
        "source_start": e00["start"], "source_peak": apex, "source_end": e00["end"],
        "source_start_s": e00["start_s"], "source_peak_s": e00["apex_s"], "source_end_s": e00["end_s"],
        "speaker": "李艺彤", "dialogue": _dialogue(cfg, ["D1"]),
        "context": "问题提出之前，她已带着明显的闭口笑意；下一帧切远景，靳梦佳才问“这个小白到底有多么小白”。",
        "observations": [
            f"问题提出前，嘴角上提已到 {e00['smile_peak']:.2f}；下颌仅 {e00['jaw_at_apex']:.2f}。",
            "下一帧切远景后问题才出现，不能把这次笑算成对“你谈过恋爱吗”的回答。",
        ],
        "measurements": {
            "smile_peak": e00["smile_peak"], "jaw_at_apex": e00["jaw_at_apex"],
            "press_at_apex": e00["press_at_apex"], "blink_at_apex": e00["blink_at_apex"],
            "fer_happy_at_apex_pct": e00["fer_happy_at_apex_pct"],
        },
        "temporal_sequence": [
            _stage(data, e00["start"], "smile_onset", data.a["smile"][e00["start"]]),
            _stage(data, apex, "smile_apex", e00["smile_peak"]),
            _stage(data, e00["end"], "cut_before_question", data.a["smile"][e00["end"]]),
        ],
        "candidate_label": "明显笑意（闭口）",
        "subtype": "问题前的余笑",
        "evidence_strength": "较强（可见动作清楚；原因不唯一）",
        "interpretations": [
            {"label": "明显笑意（闭口）", "role": "可见动作", "support": ["嘴角上提 0.86，眼睛未闭", "下颌几乎不动，双唇未明显压紧"]},
            {"label": "问题前的余笑", "role": "时序限定", "support": ["笑在 34.0–34.23 秒，问题在 34.27 秒后才出现"]},
        ],
        "alternative_explanations": ["上一段话题的余笑", "现场气氛性的礼貌笑", "真实开心程度无法由画面确认"],
        "limitations": ["笑停在切镜前，看不到它原本会持续多久", "没有观众/其他机位来确认她因何而笑"],
        "evidence_quality": "中（切镜前可见，原因未定）",
        "fer_reference": _fer_ref(data, apex), "fer_conflict": False,
        "baseline_comparison": _baseline_compare(data, baseline, {"smile": e00["smile_peak"], "press": e00["press_at_apex"], "jaw": e00["jaw_at_apex"]}),
        "visual_focus": "嘴角、下颌", "render_mode": "live",
    })
    # E01: short close before the direct question.
    apex = b01["apex"]
    after_peak = s_after["smile_peak"] if s_after else None
    events.append({
        "event_id": "E01_short_close",
        "source_start": b01["start"], "source_peak": apex, "source_end": b01["end"],
        "source_start_s": b01["start_s"], "source_peak_s": b01["apex_s"], "source_end_s": b01["end_s"],
        "speaker": "李艺彤", "dialogue": _dialogue(cfg, ["D2"]),
        "context": "问题“小白到底有多么小白”之后，她歪头、拖长一声“嗯”；第一次闭眼只有 6 帧，随后睁眼，直接追问“你谈过恋爱吗”才到。",
        "observations": [
            f"歪头时合眼 {b01['frames']} 帧，约 {b01['duration_s']:.2f} 秒；闭眼前嘴角仅 {data.a['smile'][b01['start']]:.2f}。",
            f"睁眼后嘴角短暂上扬到 {after_peak:.2f}，又回落到 {data.a['smile'][1252]:.2f}；追问尚未出现。" if after_peak is not None else "睁眼后未见明显笑意。",
            "这次闭眼在时间上先于直接追问，不能算作听到“你谈过恋爱吗”之后的回答。",
        ],
        "measurements": {
            "close_frames": b01["frames"], "close_duration": b01["duration_s"], "blink_peak": b01["peak"],
            "ear_min": b01["ear_min"], "after_smile_peak": after_peak,
            "fer_happy_at_peak_pct": round(float(data.fer_display[apex, 3] * 100), 2),
        },
        "temporal_sequence": [
            _stage(data, b01["start"], "eye_close_onset", data.a["blink"][b01["start"]]),
            _stage(data, apex, "eye_close_apex", b01["peak"]),
            _stage(data, b01["end"], "eye_reopen", data.a["blink"][b01["end"]]),
            _stage(data, s_after["apex"] if s_after else b01["end"], "brief_smile_after", after_peak),
        ],
        "candidate_label": "短暂停顿", "subtype": "歪头时合眼",
        "evidence_strength": "有限（可见动作短，情绪指向不明）",
        "interpretations": [
            {"label": "短暂停顿", "role": "主要观感", "support": ["6 帧合眼，约 0.20 秒", "随后睁眼，嘴角仅短暂到 0.22"]},
            {"label": "自然眨眼/歪头时合眼", "role": "其他解释", "support": ["时长短，与普通眨眼相近"]},
        ],
        "alternative_explanations": ["自然眨眼", "听问题时的停顿/酝酿", "低头角度造成的眼裂变窄"],
        "limitations": ["6 帧接近眨眼时长，不能据此推断为难或心虚", "没有逐词对齐，无法确认她在“嗯”的哪一帧合眼"],
        "evidence_quality": "中（动作可见，含义有限）",
        "fer_reference": _fer_ref(data, apex), "fer_conflict": bool(data.fer_display[apex, 3] >= .85),
        "baseline_comparison": _baseline_compare(data, baseline, {"blink": b01["peak"], "smile": after_peak or 0, "press": data.a["press"][apex]}),
        "visual_focus": "眼睛、嘴角", "render_mode": "live",
    })
    # E02: long close, cut-limited.
    apex = b02["apex"]
    events.append({
        "event_id": "E02_long_close",
        "source_start": b02["start"], "source_peak": apex, "source_end": b02["end"],
        "source_start_s": b02["start_s"], "source_peak_s": b02["apex_s"], "source_end_s": b02["end_s"],
        "speaker": "李艺彤", "dialogue": _dialogue(cfg, ["D3"]),
        "context": "直接追问“你谈过恋爱吗”的句尾，她仍看着提问者，眼睛慢慢合上。音频细化问句约在 42.13–42.93 秒；闭眼从 42.83 秒起，落在问句最后约 0.10 秒。",
        "observations": [
            f"第二次闭眼从 {b02['start_s']:.2f} 秒开始，切镜前已持续 {b02['frames']} 帧，约 {b02['duration_s']:.2f} 秒。",
            f"闭眼期间嘴角上提仍接近 0（峰值 {data.a['smile'][b02['start']:b02['end'] + 1].max():.2f}），没有同步笑意。",
            f"切到近景后（{b02b['start_s']:.2f} 秒起）眼睛仍接近闭合 {b02b['frames']} 帧；完整持续时间不可知。" if b02b else "切镜后无法继续测量。",
            "音频估计问句到 42.93 秒；闭眼 42.83 秒起，与问句句尾重叠约 0.10 秒，不能断言她等问完才闭眼。",
        ],
        "measurements": {
            "pre_cut_frames": b02["frames"], "pre_cut_duration": b02["duration_s"], "blink_peak": b02["peak"],
            "ear_min": b02["ear_min"], "post_cut_frames": b02b["frames"] if b02b else None,
            "fer_happy_at_peak_pct": round(float(data.fer_display[apex, 3] * 100), 2),
        },
        "temporal_sequence": [
            _stage(data, b02["start"], "eye_close_onset", data.a["blink"][b02["start"]]),
            _stage(data, apex, "eye_close_apex_pre_cut", b02["peak"]),
            _stage(data, b02["end"], "cut_while_closed", data.a["blink"][b02["end"]]),
            _stage(data, b02b["start"], "closeup_continuation", data.a["blink"][b02b["start"]]) if b02b else {},
        ],
        "candidate_label": "长闭眼（切镜前）", "subtype": "追问后的停顿",
        "evidence_strength": "中等（闭眼明确；心理含义不唯一）",
        "interpretations": [
            {"label": "长闭眼（切镜前）", "role": "可见动作", "support": ["切镜前 31 帧、约 1.03 秒眼睛接近闭合", "嘴角基本平坦"]},
            {"label": "迟疑/停顿", "role": "观感候选", "support": ["闭眼发生在直接追问之后，且长于本人普通眨眼"]},
        ],
        "alternative_explanations": ["听清追问后的停顿", "用闭眼整理回答", "紧张或回避的观感但不能确认", "切镜/后期音效放大了停顿感"],
        "limitations": ["42.83–43.87 秒的 31 帧只算到切镜前；切镜后近景是否连续，不能确认现场总时长", "问句结束 42.93 秒为音频/听校近似；闭眼起点与句尾重叠约 0.10 秒，不能断言是问完之后的反应", "后期音效与他人的话不属于李艺彤的动作", "不能据此判断她是否谈过恋爱"],
        "evidence_quality": "中高（动作清楚，时长跨切镜）",
        "fer_reference": _fer_ref(data, apex), "fer_conflict": bool(data.fer_display[apex, 3] >= .85),
        "baseline_comparison": _baseline_compare(data, baseline, {"blink": b02["peak"], "smile": float(data.a["smile"][b02["start"]:b02["end"] + 1].max())}),
        "visual_focus": "眼睛、嘴唇", "render_mode": "compare_pair",
    })
    # E03: complex smile: eye closure precedes smile; press tail and rapid decay.
    apex = s03["apex"]
    events.append({
        "event_id": "E03_complex_smile",
        "source_start": s03["start"], "source_peak": apex, "source_end": s03["end"],
        "source_start_s": s03["start_s"], "source_peak_s": s03["apex_s"], "source_end_s": s03["end_s"],
        "speaker": "李艺彤", "dialogue": _dialogue(cfg, ["D3"]),
        "context": "追问句尾、切到近景前后，她眼睛仍闭着，嘴角才从 43.53 秒开始上扬（比闭眼晚 0.70 秒）；随后双唇明显压紧，笑意回落。",
        "observations": [
            f"眼睛先闭：嘴角明显上扬比闭眼晚 {s03['eye_to_smile_lag_s']:.2f} 秒。" if s03["eye_to_smile_lag_s"] is not None else "无法确定眼嘴先后。",
            f"嘴角峰值 {s03['smile_peak']:.2f}（对照明显笑意 {s05['smile_peak']:.2f}），10%→90% 上升约 {s03['rise_10_90_s']:.2f} 秒。",
            f"峰值时眼睛仍闭着；下颌仅 {s03['jaw_at_apex']:.2f}，双唇压紧峰值 {s03['press_tail_peak']:.2f}，嘴角末尾回落到 {s03['smile_tail_smooth']:.2f}。",
            "眼周 squint 升高（闭眼时同步），但 MediaPipe cheekSquint 两个通道全片近乎 0（最大约 1e-5）：面颊抬升无法确认。",
        ],
        "measurements": {
            "smile_peak": s03["smile_peak"], "smile_start_raw": s03["smile_start_raw"],
            "smile_end": s03["smile_tail_smooth"], "rise_10_90": s03["rise_10_90_s"],
            "eye_to_smile_lag": s03["eye_to_smile_lag_s"], "blink_at_apex": s03["blink_at_apex"],
            "ear_at_apex": s03["ear_at_apex"], "press_before": s03["press_before"],
            "press_at_apex": s03["press_at_apex"], "press_peak": s03["press_tail_peak"],
            "jaw_at_apex": s03["jaw_at_apex"], "browDown_at_apex": s03["browDown_at_apex"],
            "fer_happy_at_apex_pct": s03["fer_happy_at_apex_pct"],
            "fer_happy_peak_pct": round(float(np.nanmax(data.fer_display[s03["start"]:s03["tail_end"] + 1, 3]) * 100), 2),
            "cheek_available": s03["cheek_available"],
        },
        "temporal_sequence": [
            _stage(data, b02["start"], "eye_close_onset", data.a["blink"][b02["start"]]),
            _stage(data, s03["start"], "smile_onset", data.a["smile"][s03["start"]]),
            _stage(data, s03["apex"], "smile_apex", s03["smile_peak"]),
            _stage(data, s03["tail_end"], "press_peak_tail", s03["press_tail_peak"]),
            _stage(data, s03["end"], "smile_offset", s03["smile_tail_smooth"]),
        ],
        "candidate_label": "复杂笑意", "subtype": "收住笑意",
        "evidence_strength": "中等（动作结构清楚，原因不唯一）",
        "interpretations": [
            {"label": "复杂笑意", "role": "主要观感", "support": ["先闭眼 0.70 秒，嘴角才明显上扬", "峰值 0.57，明显低于笑开的 0.83", "峰值时下颌几乎不动（0.00），双唇随后压紧到 0.45"]},
            {"label": "收住笑意", "role": "时序候选", "support": ["嘴角在 44.3 秒达峰后回落，末尾回到约 0.04", "双唇压紧上升与笑意回落相接"]},
            {"label": "略显局促/克制的笑", "role": "语境解读", "support": ["闭眼、压唇、幅度小、收得快同时出现"]},
        ],
        "alternative_explanations": ["听追问时的局促或自我安抚", "对现场玩笑的延迟回应", "把笑咽回去/忍住笑", "自然表情过渡或说话前口型"],
        "limitations": ["cheekSquint 不可用，不能确认面颊与 AU6 是否同步", "43.87 秒切近景，笑意的连续时长被镜头切分", "FER 高喜悦分不等于真实开心；模型在该帧不稳定", "不能据此判断恋爱经历或说谎"],
        "evidence_quality": "中（多区域动作，原因未定）",
        "fer_reference": _fer_ref(data, s03["apex"]), "fer_conflict": True,
        "baseline_comparison": _baseline_compare(data, baseline, {"smile": s03["smile_peak"], "press": s03["press_tail_peak"], "jaw": s03["jaw_at_apex"], "blink": s03["blink_at_apex"]}),
        "visual_focus": "眼睛、嘴角、双唇", "render_mode": "slow_motion",
    })
    # E04: self-description and gesture; brief smile while saying "面露难色".
    apex = s04["apex"] if s04 else 1465
    events.append({
        "event_id": "E04_self_description",
        "source_start": 1439, "source_peak": apex, "source_end": 1519,
        "source_start_s": round(1439 / data.fps, 4), "source_peak_s": round(apex / data.fps, 4), "source_end_s": round(1519 / data.fps, 4),
        "speaker": "李艺彤", "dialogue": _dialogue(cfg, ["D5", "D6"]),
        "context": "切回近景后，她用手托住下巴，说自己“面露难色”；随后说“不想总是提”，手掌向外摆了摆。",
        "observations": [
            f"说“面露难色”时，嘴角短暂上扬到 {s04['smile_peak']:.2f}，下颌张开约 {s04['jaw_at_apex']:.2f}。" if s04 else "未见可靠短笑。",
            f"该短笑持续约 {s04['duration_s']:.2f} 秒，眼睛睁着；此前嘴角约 {data.a['smile'][1439]:.2f}。" if s04 else "未见可靠短笑。",
            "手托下巴与摆手来自前轮人工复核；V5 没有自动手部跟踪，也没有把其当成情绪证据。",
        ],
        "measurements": {
            "brief_smile_peak": s04["smile_peak"] if s04 else None,
            "brief_smile_duration": s04["duration_s"] if s04 else None,
            "jaw_at_brief_smile": s04["jaw_at_apex"] if s04 else None,
            "press_at_brief_smile": s04["press_at_apex"] if s04 else None,
            "browUp_peak_handwave": round(float(np.nanmax(data.a["browUp"][1488:1520])), 3),
            "hand_gesture": "prior_human_review_not_automated",
        },
        "temporal_sequence": [
            _stage(data, 1439, "self_description_start", data.a["blink"][1439]),
            _stage(data, apex, "brief_smile_apex", s04["smile_peak"] if s04 else None),
            _stage(data, 1488, "hand_wave_browup", data.a["browUp"][1488]),
            _stage(data, 1519, "hand_returns", data.a["browUp"][1519]),
        ],
        "candidate_label": "带笑自述", "subtype": "表情收敛后的短笑",
        "evidence_strength": "有限（短笑明确，含义需靠原话）",
        "interpretations": [
            {"label": "带笑自述", "role": "主要观感", "support": ["说“面露难色”时嘴角短扬 0.36、下颌张开 0.17", "眼睛睁着，未先压紧双唇"]},
            {"label": "表情收敛", "role": "前后状态", "support": ["切回近景时嘴角 0.02，闭眼系数仍高但正在打开"]},
            {"label": "解释性手势", "role": "语境", "support": ["“不想总是提”处抬手，掌心向外；手部动作为前轮人工复核"]},
        ],
        "alternative_explanations": ["自嘲式笑意", "用笑缓和“面露难色”的尴尬", "说话口型造成的嘴角变化", "礼貌性短笑"],
        "limitations": ["短笑仅约 0.3 秒，不能据此判断真实开心", "摆手未做自动跟踪；语境依赖人工听校", "这段不是对“谈没谈过”的直接回答"],
        "evidence_quality": "有限到中（短笑可见，语境强于情绪）",
        "fer_reference": _fer_ref(data, apex), "fer_conflict": True,
        "baseline_comparison": _baseline_compare(data, baseline, {"smile": s04["smile_peak"] if s04 else 0, "jaw": s04["jaw_at_apex"] if s04 else 0, "press": s04["press_at_apex"] if s04 else 0}),
        "visual_focus": "嘴角、下颌、手势", "render_mode": "live",
    })
    # E05: contrast, an obvious open smile.
    apex = s05["apex"]
    events.append({
        "event_id": "E05_contrast_laugh",
        "source_start": s05["start"], "source_peak": apex, "source_end": s05["end"],
        "source_start_s": s05["start_s"], "source_peak_s": s05["apex_s"], "source_end_s": s05["end_s"],
        "speaker": "李艺彤", "dialogue": [],
        "context": "现场有人喊“沉默”后，她俯身笑开；这是与 43 秒附近长闭眼／短笑相对照的明显笑意。",
        "observations": [
            f"嘴角在约 {s05['rise_10_90_s']:.2f} 秒内从 10% 升到 90%，峰值 {s05['smile_peak']:.2f}；眼睛仍睁着（blink {s05['blink_at_apex']:.2f}）。",
            f"峰值时下颌张开 {s05['jaw_at_apex']:.2f}，双唇没有先压紧（{s05['press_at_apex']:.2f}）；随后才在回落段眨眼、闭眼。",
            "这是明显笑意的可见参照，不等于可以测出真实快乐的比例。",
        ],
        "measurements": {
            "smile_peak": s05["smile_peak"], "rise_10_90": s05["rise_10_90_s"],
            "blink_at_apex": s05["blink_at_apex"], "ear_at_apex": s05["ear_at_apex"],
            "jaw_at_apex": s05["jaw_at_apex"], "press_at_apex": s05["press_at_apex"],
            "press_tail_peak": s05["press_tail_peak"],
            "fer_happy_at_apex_pct": s05["fer_happy_at_apex_pct"],
        },
        "temporal_sequence": [
            _stage(data, s05["start"], "smile_onset", data.a["smile"][s05["start"]]),
            _stage(data, s05["apex"], "smile_apex", s05["smile_peak"]),
            _stage(data, s05["end"], "smile_offset", data.a["smile"][s05["end"]]),
        ],
        "candidate_label": "明显笑意", "subtype": "笑开",
        "evidence_strength": "较强（幅度、速度、下颌、眼嘴同步）",
        "interpretations": [
            {"label": "明显笑意", "role": "可见动作", "support": ["嘴角峰 0.83，在约 0.20 秒内完成主要上升", "眼睛未闭、下颌张开 0.12、双唇未先压紧"]},
            {"label": "被现场逗笑/气氛笑", "role": "语境候选", "support": ["前后有现场笑声、有人喊“沉默”"]},
        ],
        "alternative_explanations": ["被现场玩笑逗笑", "气氛性/礼貌性笑", "真实开心程度不能由系数确定"],
        "limitations": ["口型和现场笑声可能放大笑容幅度", "没有自评量表，不能测出“快乐百分比”", "之后眼睛闭合属于回落段，不应单独算作第二次长闭眼"],
        "evidence_quality": "高（明显动作）",
        "fer_reference": _fer_ref(data, apex), "fer_conflict": False,
        "baseline_comparison": _baseline_compare(data, baseline, {"smile": s05["smile_peak"], "jaw": s05["jaw_at_apex"], "press": s05["press_at_apex"], "blink": s05["blink_at_apex"]}),
        "visual_focus": "嘴角、下颌、眼睛", "render_mode": "live",
    })
    # E06: explicit comparison; derived from E03/E05, not a new occurrence.
    left, right = 1309, 2368
    events.append({
        "event_id": "E06_compare",
        "source_start": None, "source_peak": None, "source_end": None,
        "source_start_s": None, "source_peak_s": None, "source_end_s": None,
        "speaker": "李艺彤", "dialogue": [],
        "context": "并列回看两张定格：43.63 秒（闭眼、短笑）与 78.93 秒（睁眼、笑开）。这是同一人物的两个可见片段，不把回放当成新动作。",
        "observations": [
            f"43.63：闭眼 {data.a['blink'][left]:.2f}、嘴角 {data.a['smile'][left]:.2f}、双唇压紧 {data.a['press'][left]:.2f}、下颌 {data.a['jaw'][left]:.2f}。",
            f"78.93：闭眼 {data.a['blink'][right]:.2f}、嘴角 {data.a['smile'][right]:.2f}、双唇压紧 {data.a['press'][right]:.2f}、下颌 {data.a['jaw'][right]:.2f}。",
            "两张脸都可测；差异是动作结构，不是“哪一次更真心”的判决。",
        ],
        "measurements": {
            "left_1309": {"blink": round(float(data.a["blink"][left]), 4), "smile": round(float(data.a["smile"][left]), 4), "press": round(float(data.a["press"][left]), 4), "jaw": round(float(data.a["jaw"][left]), 4)},
            "right_2368": {"blink": round(float(data.a["blink"][right]), 4), "smile": round(float(data.a["smile"][right]), 4), "press": round(float(data.a["press"][right]), 4), "jaw": round(float(data.a["jaw"][right]), 4)},
            "cheek_available": False,
        },
        "temporal_sequence": [],
        "candidate_label": "结构对照", "subtype": "闭眼先发 vs 笑开先发",
        "evidence_strength": "高（同一人物、同类动作系数的并列）",
        "interpretations": [
            {"label": "两次笑意，起点不同", "role": "主要观感", "support": ["左侧闭眼先于嘴角；右侧嘴角先展开、眼睛还睁着"]},
            {"label": "一个收得快，一个笑开得早", "role": "动作结构", "support": ["左侧峰值较低、双唇压紧、回落快；右侧峰值较高、下颌张开"]},
        ],
        "alternative_explanations": ["两个语境不同，不能直接比较“开心程度”", "口型、镜头大小和拍摄角度影响系数", "回放只用于对照，不代表现场发生两次独立动作之外的更多事情"],
        "limitations": ["单帧定格不能展示完整时序；需结合前后帧", "不能用它判断她喜欢谁、谈没谈过恋爱或是否说谎"],
        "evidence_quality": "高（对照展示）",
        "fer_reference": [], "fer_conflict": False,
        "baseline_comparison": {},
        "derived_from": ["E03_complex_smile", "E05_contrast_laugh"],
        "visual_focus": "左右并排定格", "render_mode": "compare",
    })
    path = ROOT / cfg["analysis"]["output_dir"] / "events.json"
    path.write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
    interpretations = []
    for e in events:
        interpretations.append({
            "event_id": e["event_id"],
            "candidate_label": e["candidate_label"],
            "subtype": e["subtype"],
            "evidence_strength": e["evidence_strength"],
            "observations": e["observations"],
            "measurements": e["measurements"],
            "interpretations": e["interpretations"],
            "alternative_explanations": e["alternative_explanations"],
            "limitations": e["limitations"],
            "fer_reference": e["fer_reference"],
            "fer_conflict": e["fer_conflict"],
            "origin": "rule_based_candidates_from_measurements_plus_editorial_context",
        })
    (ROOT / cfg["analysis"]["output_dir"] / "interpretations.json").write_text(json.dumps(interpretations, ensure_ascii=False, indent=1), encoding="utf-8")
    return events


def attach_storyboard_copy(events, timeline):
    """Attach editorial copy (formatted from real measurements) to matching structured events."""
    by_id = {e["event_id"]: e for e in events}
    for b in timeline["blocks"]:
        ev = by_id.get(b.get("event_id"))
        if not ev:
            continue
        c = b.get("copy", {})
        ev["headline"] = c.get("headline", ev.get("headline", ""))
        ev["caption"] = (c.get("l1", "") + " " + c.get("l2", "")).strip()
        ev["render_block"] = b["id"]
        ev["copy_origin"] = "editorial_review_with_measured_values"
    path = ROOT / "output" / "V5" / "20261217_0450_li_core" / "events.json"
    # caller passes cfg-specific path normally; keep this for direct module use
    return events
