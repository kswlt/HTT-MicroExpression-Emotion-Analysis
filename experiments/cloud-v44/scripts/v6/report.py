"""Stage4 report aggregation: fold false positives and render timestamp-indexed Markdown."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import read_json, write_json


def _esc(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return text.strip()


def _fmt_sec(v: Any) -> str:
    try:
        return f"{float(v):.3f}s"
    except (TypeError, ValueError):
        return ""


def _timecode(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "--:--.--"
    m = int(f // 60)
    s = f - m * 60
    return f"{m:02d}:{s:05.2f}"


def collect_report_data(out: Path) -> list[dict[str, Any]]:
    events_dir = out / "events"
    results_dir = out / "astra_results"
    items = []
    for ep in sorted(events_dir.glob("event_*.json")):
        event = read_json(ep)
        idx_suffix = ep.stem.replace("event_", "")
        rp = results_dir / f"result_{idx_suffix}.json"
        result = read_json(rp) if rp.is_file() else None
        model_result = (result or {}).get("result") if isinstance(result, dict) else None
        items.append({
            "event_path": str(ep),
            "result_path": str(rp) if rp.is_file() else None,
            "event": event,
            "result_file": result,
            "model_result": model_result if isinstance(model_result, dict) else None,
            "is_false_positive": bool(model_result.get("is_false_positive")) if isinstance(model_result, dict) else False,
        })
    items.sort(key=lambda x: (float(x["event"].get("apex_time_sec", 0.0)), x["event"].get("event_id", "")))
    return items


def build_report(out: Path, video_name: str | None = None, cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or {}
    video_name = video_name or out.name
    items = collect_report_data(out)
    fold = bool(cfg.get("report", {}).get("fold_false_positives", True))
    include_audit = bool(cfg.get("report", {}).get("include_audit", True))
    confirmed = [x for x in items if not x["is_false_positive"]]
    folded = [x for x in items if x["is_false_positive"]]
    main_items = confirmed + folded if not fold else confirmed

    lines: list[str] = []
    lines.append(f"# 面部动作复核报告 · {video_name}")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- 事件总数：{len(items)}（主报告 {len(main_items)}，折叠假阳性 {len(folded) if fold else 0}）")
    lines.append("- 说明：本地 CV 触发 + GPT-6.3 Astra 辅助研判；`delta_*`/`vel_*` 为相对同镜头平静帧中位数的系数变化与速度，不是情绪概率或心理测量。")
    lines.append("")

    # Timestamp index table
    lines.append("## 时间戳索引")
    lines.append("")
    lines.append("| 时间码 | 秒 | 事件 | 镜头 | 宏表情基调 | mismatch | 说话中 | 质量分 | 证据 | 判定 |")
    lines.append("|---|---:|---|---:|---|---|:---:|---:|---|---|")
    for x in main_items:
        ev = x["event"]
        mr = x["model_result"] or {}
        apex = ev.get("apex_time_sec")
        anchor = ev.get("event_id", "")
        files = ev.get("files", {})
        clip_link = f"[clip]({_esc(files.get('clip', ''))})" if files.get("clip") else ""
        strip_link = f"[OAO]({_esc(files.get('oao_strip', ''))})" if files.get("oao_strip") else ""
        evidence = " · ".join([p for p in (clip_link, strip_link) if p])
        macro = ev.get("macro_context_hsemotion", {}) or {}
        macro_text = macro.get("top1") or "-"
        if macro.get("top1_prob") is not None:
            macro_text += f" {float(macro['top1_prob']) * 100:.0f}%"
        if x["model_result"]:
            verdict = "假阳性" if x["is_false_positive"] else f"复核({float(mr.get('confidence', 0)) * 100:.0f}%)"
        elif x["result_file"]:
            verdict = f"错误:{x['result_file'].get('status')}"
        else:
            verdict = "未研判"
        lines.append("| {} | {} | [{}](#{}) | {} | {} | {} | {} | {:.2f} | {} | {} |".format(
            _timecode(apex), _fmt_sec(apex), _esc(anchor), _esc(anchor).lower(),
            _esc(ev.get("shot_id", "")), _esc(macro_text),
            "✓" if ev.get("mismatch_flag") else "",
            "✓" if ev.get("is_speaking_at_apex") else "",
            float(ev.get("face_quality_score", 0.0) or 0.0), evidence, _esc(verdict),
        ))
    if not items:
        lines.append("| - | - | 未检出满足条件的事件 | - | - | - | - | - | - | - |")
    lines.append("")

    def render_item(x: dict[str, Any], level: int = 2) -> list[str]:
        ev = x["event"]
        mr = x["model_result"] or {}
        rf = x["result_file"] or {}
        apex = ev.get("apex_time_sec")
        h = "#" * level
        sub = "#" * (level + 1)
        out_lines = [f"{h} <a id=\"{_esc(ev.get('event_id', '')).lower()}\"></a>{_timecode(apex)} · {_esc(ev.get('event_id'))}"]
        out_lines.append("")
        out_lines.append(f"- 镜头：`{_esc(ev.get('shot_id'))}`　时间窗：`{_esc(ev.get('time_range_sec'))}`　尖峰窗：`{_esc(ev.get('spike_time_range_sec'))}`")
        out_lines.append(f"- 峰值时间：`{_fmt_sec(apex)}`　微动作持续：`{_esc(ev.get('duration_ms'))} ms`　证据片段时长：`{_esc(ev.get('clip_duration_ms'))} ms`　质量分：`{_esc(ev.get('face_quality_score'))}`")
        out_lines.append(f"- Apex 时说话：`{_esc(ev.get('is_speaking_at_apex'))}`　宏-微反差：`{_esc(ev.get('mismatch_flag'))}`　事件分：`{_esc(ev.get('event_score'))}`")
        macro = ev.get("macro_context_hsemotion", {}) or {}
        lines_tail = ""
        if macro:
            dist = macro.get("distribution", {})
            dist_text = ", ".join(f"{k}={v}" for k, v in dist.items())
            lines_tail = f"（{dist_text}；n={macro.get('n_frames')}）"
        out_lines.append(f"- HSEmotion 宏表情窗口基调：`{_esc(macro.get('top1'))}` {_esc(macro.get('top1_prob'))}{lines_tail}")
        files = ev.get("files", {})
        links = []
        if files.get("clip"):
            links.append(f"[原声证据片段]({_esc(files['clip'])})")
        if files.get("oao_strip"):
            links.append(f"[Onset/Apex/Offset 特写]({_esc(files['oao_strip'])})")
        if files.get("event"):
            links.append(f"[事件 JSON]({_esc(files['event'])})")
        if x["result_path"]:
            rel = Path(x["result_path"]).relative_to(out).as_posix()
            links.append(f"[Astra 结果]({_esc(rel)})")
        if links:
            out_lines.append("- 证据：" + " · ".join(links))
        peaks = ev.get("triggered_peaks", []) or []
        if peaks:
            out_lines.append("")
            out_lines.append(f"{sub} 触发尖峰")
            out_lines.append("")
            out_lines.append("| 指标 | 区域 | 方向 | Onset | Apex | Offset | 时长ms | delta峰 | vel峰 | 说话中 | 话后停顿 | 权重后分 |")
            out_lines.append("|---|---|---||---:|---:|---:|---:|---:|:---:|:---:|---:|")
            for p in peaks:
                out_lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    _esc(p.get("metric")), _esc(p.get("region")), _esc(p.get("direction")),
                    _esc(p.get("onset_time_sec")), _esc(p.get("apex_time_sec")), _esc(p.get("offset_time_sec")),
                    _esc(p.get("duration_ms")), _esc(p.get("delta_peak")), _esc(p.get("velocity_peak")),
                    "✓" if p.get("is_speaking_at_apex") else "", "✓" if p.get("is_after_speech_pause") else "",
                    _esc(p.get("base_score")),
                ))
        out_lines.append("")
        out_lines.append(f"{sub} Astra 研判")
        out_lines.append("")
        if x["model_result"]:
            out_lines.append(f"- 判定：`{'假阳性' if x['is_false_positive'] else '进入复核'}`　置信度：`{_esc(mr.get('confidence'))}`　宏微一致性：`{_esc(mr.get('macro_micro_consistency'))}`")
            out_lines.append(f"- 触发解释：{_esc(mr.get('trigger_interpretation'))}")
            out_lines.append(f"- 反差的判断：{_esc(mr.get('mismatch_assessment'))}")
            out_lines.append(f"- 结论：{_esc(mr.get('conclusion'))}")
            alt = mr.get("alternative_explanations") or []
            if alt:
                out_lines.append("- 替代解释：" + "；".join(_esc(a) for a in alt))
            lim = mr.get("evidence_limitations") or []
            if lim:
                out_lines.append("- 证据局限：" + "；".join(_esc(a) for a in lim))
            out_lines.append(f"- 复核备注：{_esc(mr.get('review_notes'))}")
        elif x["result_file"] is not None:
            out_lines.append(f"- 状态：`{_esc(rf.get('status'))}`　错误：{_esc('; '.join(rf.get('validation_errors') or []))}")
        else:
            out_lines.append("- 尚无 Astra 结果文件。")
        if include_audit and x["result_file"]:
            usage = rf.get("usage") or {}
            audit = rf.get("audit") or {}
            vrc = rf.get("video_read_call") or audit.get("video_read_call") or {}
            out_lines.append(f"- 审计：mode=`{_esc(audit.get('mode'))}` model=`{_esc(audit.get('model') or rf.get('model'))}` "
                             f"tokens={_esc(usage.get('prompt_tokens'))}/{_esc(usage.get('completion_tokens'))}/{_esc(usage.get('total_tokens'))} "
                             f"cached={_esc(usage.get('cached_tokens'))} video_read_call={_esc(vrc.get('count'))} type={_esc(vrc.get('type'))} "
                             f"request_id={_esc(audit.get('request_id'))} batch_id={_esc(audit.get('batch_id'))}")
        out_lines.append("")
        return out_lines

    lines.append("## 事件详情")
    lines.append("")
    if main_items:
        for x in main_items:
            lines.extend(render_item(x, 3))
    else:
        lines.append("无需要展示的事件。")
        lines.append("")

    if fold and folded:
        lines.append("## 假阳性附录（已折叠）")
        lines.append("")
        lines.append(f"<details><summary>展开 {len(folded)} 个 is_false_positive=true 事件</summary>")
        lines.append("")
        for x in folded:
            lines.extend(render_item(x, 3))
        lines.append("</details>")
        lines.append("")

    if include_audit:
        lines.append("## 调用与 Token 审计")
        lines.append("")
        total_prompt = total_completion = total_tokens = total_cached = 0
        vrc_total = 0
        mode_counts: dict[str, int] = {}
        for x in items:
            rf = x["result_file"] or {}
            usage = rf.get("usage") or {}
            for key, acc in (("prompt_tokens", "p"), ("completion_tokens", "c"), ("total_tokens", "t"), ("cached_tokens", "k")):
                val = usage.get(key) or 0
                try:
                    val = int(val)
                except (TypeError, ValueError):
                    val = 0
                if key == "prompt_tokens":
                    total_prompt += val
                elif key == "completion_tokens":
                    total_completion += val
                elif key == "total_tokens":
                    total_tokens += val
                else:
                    total_cached += val
            vrc = rf.get("video_read_call") or {}
            try:
                vrc_total += int(vrc.get("count", 0) or 0)
            except (TypeError, ValueError):
                pass
            mode = str((rf.get("audit") or {}).get("mode") or "none")
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        lines.append(f"- 结果文件：{len(items)}；调用模式：{mode_counts}")
        lines.append(f"- Token 合计：prompt={total_prompt}，completion={total_completion}，total={total_tokens}，cached={total_cached}")
        lines.append(f"- video_read_call 合计：{vrc_total}")
        lines.append("")

    report_path = out / "report.md"
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    write_json(out / "report_summary.json", {
        "video_name": video_name,
        "events_total": len(items),
        "events_main": len(main_items),
        "false_positives_folded": len(folded) if fold else 0,
        "report": "report.md",
    })
    return report_path


def run_stage4(video_or_name: str | Path, cfg: dict[str, Any], *,
               out_root: str | Path | None = None) -> Path:
    from .config import output_dir
    p = Path(video_or_name)
    video_name = p.stem if p.is_file() else p.name
    out = output_dir(cfg, video_name, out_root)
    if not (out / "events").is_dir():
        raise FileNotFoundError(f"events directory missing under {out}; run stage2/3 first")
    return build_report(out, video_name, cfg)
