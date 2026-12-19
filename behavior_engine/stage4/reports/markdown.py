"""Stage4 Markdown report with five explicit epistemic layers and evidence links."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...core.io import write_json


def _esc(v: Any) -> str:
    return str(v if v is not None else "").replace("|", "\\|").replace("\n", " ")


def _tc(sec: Any) -> str:
    try:
        f = float(sec)
        return f"{int(f // 60):02d}:{f % 60:05.2f}"
    except Exception:
        return "--:--.--"


def build_markdown_report(timeline: dict[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    clusters = timeline.get("event_clusters", [])
    atomic = timeline.get("atomic_events", [])
    packs = {p.get("pack_id"): p for p in timeline.get("evidence_packs", [])}
    outputs = timeline.get("reasoner_outputs", [])
    out_by_cluster = {o.get("cluster_id"): o for o in outputs}
    routing = {r.get("cluster_id"): r for r in timeline.get("routing_decisions", [])}
    assessments = timeline.get("assessments", [])
    observations = timeline.get("observations", [])
    rejected = timeline.get("rejected_events", [])
    vmeta = timeline.get("video_meta") or {}
    lines: list[str] = []
    lines.append(f"# 多模态行为分析报告 · {timeline.get('video_name', '')}")
    lines.append("")
    lines.append(f"- 生成时间：{timeline.get('generated_at')}")
    lines.append(f"- 时间轴：真实 PTS 秒（`timebase={timeline.get('timebase')}`）；分辨率：{vmeta.get('width')}×{vmeta.get('height')}；标称帧率：{vmeta.get('fps_nominal')}；时长：{vmeta.get('duration_sec')}s；VFR：{vmeta.get('is_vfr')}")
    lines.append(f"- 源文件：`{vmeta.get('source_path')}`　SHA-256：`{vmeta.get('source_sha256')}`")
    lines.append(f"- 事件簇：{len(clusters)}；原子事件：{len(atomic)}；观测：{len(observations)}；评估：{len(assessments)}；拒绝/伪影候选：{len(rejected)}")
    lines.append("- 说明：本报告只做可复核的行为证据整理；不输出撒谎概率、真实心理状态概率、人格判断或隐藏情绪确定性结论；时间相关不等于因果关系。")
    lines.append("")
    lines.append("## 1. 时间戳索引")
    lines.append("")
    lines.append("| 时间码 | 秒 | 事件簇 | 人物 | 模态 | 宏微反差 | 状态 | 复核状态 | 路由 | 证据质量 |")
    lines.append("|---|---:|---|---|---|---|---|---|---|---|")
    for c in clusters:
        cid = c.get("cluster_id")
        ass = [a for a in assessments if a.get("cluster_id") == cid]
        status = ass[0].get("status") if ass else "unassessed"
        out_obj = out_by_cluster.get(cid) or {}
        rs = out_obj.get("review_status")
        route = (routing.get(cid) or {}).get("route", "-")
        eq = out_obj.get("evidence_quality") or {}
        mods = ",".join(sorted({(e.get("modality") or "") for e in atomic if e.get("event_id") in c.get("atomic_event_ids", [])}))
        tr = c.get("time_range") or {}
        lines.append(f"| {_tc(tr.get('start_sec'))} | {_esc(tr.get('start_sec'))} | {_esc(cid)} | {_esc(','.join(c.get('person_ids', [])) or 'unknown')} | {_esc(mods)} | {'✓' if c.get('mismatch_flag') else ''} | {_esc(status)} | {_esc(rs)} | {_esc(route)} | {_esc(eq.get('score'))} |")
    if not clusters:
        lines.append("| - | - | 未检出事件簇 | - | - | - | - | - | - | - |")
    lines.append("")

    # Layer 1: direct observations.
    lines.append("## 2. 直接观察到的事实")
    lines.append("")
    if observations:
        for o in observations:
            lines.append(f"- `{o.get('cluster_id')}` {_esc(o.get('text'))}（引用：{_esc(', '.join(o.get('evidence_refs', [])))}）")
    else:
        lines.append("- 无可用的直接观测记录（可能所有感知后端均不可用或未触发事件）。")
    lines.append("")

    # Layer 2: algorithm candidate events.
    lines.append("## 3. 算法检测到的候选事件")
    lines.append("")
    lines.append("### 3.1 事件簇")
    lines.append("")
    for c in clusters:
        tr = c.get("time_range") or {}
        lines.append(f"#### {c.get('cluster_id')} · {_tc(tr.get('start_sec'))}–{_tc(tr.get('end_sec'))}s")
        lines.append("")
        lines.append(f"- 人物：`{c.get('person_ids')}`　镜头：`{c.get('shot_ids')}`　score：`{c.get('score')}`　mismatch_flag：`{c.get('mismatch_flag')}`")
        lines.append(f"- 原子边界保留：`{c.get('metadata', {}).get('atomic_boundaries_preserved')}`；聚类策略：`{c.get('metadata', {}).get('clustering_policy')}`；摘要：{_esc(c.get('summary'))}")
        macro = c.get("metadata", {}).get("macro_context_hsemotion") or {}
        if macro:
            lines.append(f"- HSEmotion 窗口基调（仅辅助）：`{macro.get('top1')}` {macro.get('top1_prob')}；分布 {_esc(macro.get('distribution'))}")
        pack = packs.get(c.get("evidence_pack_id")) or {}
        links = []
        for lvl in ("l0_micro", "l1_behavior", "l2_context", "l3_global"):
            for ref in pack.get(lvl, []) or []:
                if ref.get("kind") in ("image", "video", "json") and lvl in ("l0_micro", "l1_behavior"):
                    links.append(f"[{ref.get('kind')}:{ref.get('ref_id')}](../{_esc(ref.get('uri'))})")
        if links:
            lines.append("- 证据：" + " · ".join(links[:10]))
        out_obj = out_by_cluster.get(c.get("cluster_id")) or {}
        eq = out_obj.get("evidence_quality") or {}
        ass = [a for a in assessments if a.get("cluster_id") == c.get("cluster_id")]
        if ass:
            a0 = ass[0]
            lines.append(f"- 规则状态：`{a0.get('status')}`；标签：`{a0.get('label')}`；说明：{_esc(a0.get('explanation'))}")
        if eq:
            lines.append(f"- 证据质量：score={_esc(eq.get('score'))}，coverage={_esc(eq.get('coverage'))}，missing_modalities={_esc(eq.get('missing_modalities'))}，warnings={_esc(eq.get('warnings'))}")
        lines.append("")
    lines.append("### 3.2 原子事件")
    lines.append("")
    lines.append("| event_id | 人物 | 镜头 | 模态 | 类型 | onset | apex | offset | 完整形态 | 截断 | 质量 |")
    lines.append("|---|---|---:|---|---|---:|---:|---:|:---:|:---:|---:|")
    for e in atomic:
        lines.append(f"| {_esc(e.get('event_id'))} | {_esc(e.get('person_id'))} | {_esc(e.get('shot_id'))} | {_esc(e.get('modality'))} | {_esc(e.get('event_type'))} | {_esc(e.get('onset_sec'))} | {_esc(e.get('apex_sec'))} | {_esc(e.get('offset_sec'))} | {_esc(e.get('complete_shape'))} | {_esc(e.get('truncated_by_occlusion'))} | {_esc(e.get('quality_score'))} |")
    if not atomic:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # Layer 3: contextual explanations.
    lines.append("## 4. 结合语境得到的可能解释")
    lines.append("")
    if outputs:
        for o in outputs:
            lines.append(f"### {o.get('cluster_id')} · {o.get('reasoner_id')} · {o.get('review_status')}")
            lines.append("")
            for a in o.get("assessments", []):
                lines.append(f"- **{_esc(a.get('status'))} / {_esc(a.get('label'))}**：{_esc(a.get('explanation'))}")
                if a.get("alternative_explanations"):
                    lines.append(f"  - 其他解释：{'；'.join(_esc(x) for x in a.get('alternative_explanations', []))}")
            lines.append("")
    else:
        lines.append("- 尚无推理输出。")
        lines.append("")

    # Layer 4: counter evidence.
    lines.append("## 5. 反证与其他合理解释")
    lines.append("")
    found_counter = False
    for o in outputs:
        for cce in o.get("counter_evidence", []):
            found_counter = True
            lines.append(f"- `{o.get('cluster_id')}` {_esc(cce.get('description'))}；替代解释：{_esc(cce.get('alternative_explanation'))}（引用：{_esc(cce.get('evidence_refs'))}）")
    if not found_counter:
        lines.append("- 规则引擎未列出进一步的反证；这不等于事件已被确认。")
    lines.append("")

    # Layer 5: unknowns/limitations.
    lines.append("## 6. 当前无法确定的信息")
    lines.append("")
    any_lim = False
    for o in outputs:
        eq = o.get("evidence_quality") or {}
        if eq.get("warnings"):
            any_lim = True
            lines.append(f"- `{o.get('cluster_id')}` warnings：{_esc(eq.get('warnings'))}")
        if eq.get("missing_modalities"):
            any_lim = True
            lines.append(f"- `{o.get('cluster_id')}` 缺失模态：{_esc(eq.get('missing_modalities'))}")
        if o.get("review_status") == "codex_pending":
            any_lim = True
            lines.append(f"- `{o.get('cluster_id')}` 已进入 Codex 待复核队列，尚无外部复核结果。")
    if not any_lim:
        lines.append("- 没有额外限制信息；仍应结合原始视频人工复核。")
    lines.append("")

    lines.append("## 7. 伪影/拒绝事件")
    lines.append("")
    if rejected:
        for r in rejected:
            a = r.get("assessment") or {}
            lines.append(f"- `{r.get('cluster_id')}` {_esc(a.get('status') or r.get('status'))} · {_esc(a.get('label'))}：{_esc(a.get('explanation'))}")
    else:
        lines.append("- 无。")
    lines.append("")

    lines.append("## 8. 外部复核队列与报告文件")
    lines.append("")
    for item in timeline.get("review_queue", []):
        lines.append(f"- {_esc(item.get('task_id'))} · {_esc(item.get('status'))} · `{_esc(item.get('path'))}`")
    if not timeline.get("review_queue"):
        lines.append("- review_queue 为空。")
    lines.append("")
    lines.append("- 结构化时间轴：`timeline.json`；观测：`observations.json`；评估：`assessments.json`；拒绝事件：`rejected_events.json`；HTML：`report.html`。")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out
