#!/usr/bin/env python3
"""Compare baseline V3 output vs adaptive tracker + independent per-AU quality.

Outputs machine-readable metrics JSON and a compact Markdown report.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiments.side_profile.common import (AU_NAMES, SEATS, WINDOWS, gaps_from_flags,
                                             read_jsonl)


def _load_map(path: Path, key_fields=("window", "frame")) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for r in read_jsonl(path):
        out[(int(r["window"]), int(r["frame"]))] = r
    return out


def _per_au_valid_flags(frames: list[int], window: int, baseline_au: dict, recovered: dict,
                        au: str) -> list[bool]:
    flags = []
    for frame in frames:
        key = (window, frame)
        b = baseline_au.get(key)
        if b and b.get("intensity"):
            flags.append(True)
            continue
        rec = recovered.get(key)
        flags.append(bool(rec and rec.get("per_au", {}).get(au, {}).get("valid")))
    return flags


def evaluate(video: str, baseline_root: Path, tracking_dir: Path, au_dir: Path, out_dir: Path,
             seats: list[str]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"source": video,
                              "method": {
                                  "baseline": "cached kh-duo V3.7 face/AU (fixed ROI, yaw/pitch <=25 AU gate)",
                                  "optimized": "adaptive pose crop tracker + visible-weighted alignment + independent per-AU visibility/repeatability gate",
                                  "repeat_threshold_0_5": 0.15,
                                  "missing_policy": "no interpolation/held values; recovered values only from actual detections and model passes",
                              },
                              "seats": {}}
    md_rows = []
    for seat in seats:
        face_base = _load_map(baseline_root / seat / "face" / "observations.jsonl")
        au_base = _load_map(baseline_root / seat / "deep" / "au.jsonl")
        adaptive = _load_map(tracking_dir / f"{seat}_adaptive_face.jsonl")
        rec_rows = read_jsonl(au_dir / f"{seat}_au_profile.jsonl") if (au_dir / f"{seat}_au_profile.jsonl").is_file() else []
        recovered = {(int(r["window"]), int(r["frame"])): r for r in rec_rows}
        seat_out: dict[str, Any] = {"windows": {}}
        for window, (lo, hi) in enumerate(WINDOWS):
            frames = list(range(lo, hi))
            base_face_valid = [bool(face_base.get((window, f), {}).get("state") in ("detected", "redetected")
                                    and face_base.get((window, f), {}).get("quality_ok")) for f in frames]
            opt_face_geom = [bool(adaptive.get((window, f), {}).get("state") in ("detected", "redetected"))
                             for f in frames]
            base_au_valid = [bool(au_base.get((window, f), {}).get("intensity")) for f in frames]
            opt_au_valid = []
            for f in frames:
                key = (window, f)
                if au_base.get(key, {}).get("intensity"):
                    opt_au_valid.append(True)
                else:
                    rec = recovered.get(key)
                    opt_au_valid.append(bool(rec and rec.get("any_valid")))
            # Baseline AU failure breakdown.
            fail_groups: dict[str, list[int]] = {}
            for f, ok in zip(frames, base_au_valid):
                if ok:
                    continue
                key = (window, f)
                bau = au_base.get(key, {})
                bface = face_base.get(key, {})
                reason = bau.get("reason")
                if reason is None:
                    reason = "no_row"
                # Split pose gate into mild 25-35 vs severe >35 by face yaw.
                yaw = abs(float(bface.get("yaw"))) if bface.get("yaw") is not None else None
                if reason == "pose" and yaw is not None and yaw <= 35:
                    g = "pose_25_35_mild_profile"
                elif reason == "pose":
                    g = "pose_gt35"
                elif reason == "large_profile":
                    g = "large_profile_face"
                elif reason == "no_face":
                    g = "no_face_face"
                else:
                    g = str(reason)
                fail_groups.setdefault(g, []).append(f)
            group_stats = {}
            for g, fs in sorted(fail_groups.items()):
                detected = sum(1 for f in fs if adaptive.get((window, f), {}).get("state") in ("detected", "redetected"))
                recovered_any = 0
                recovered_cells = 0
                recovered_full = 0
                recovered_partial = 0
                recovered_frames_by_au: dict[str, int] = Counter()
                for f in fs:
                    rec = recovered.get((window, f))
                    if rec and rec.get("any_valid"):
                        recovered_any += 1
                        recovered_cells += rec.get("valid_count", 0)
                        recovered_full += rec.get("full_valid_count", 0)
                        recovered_partial += rec.get("partial_valid_count", 0)
                        for au in rec.get("valid_aus", []):
                            recovered_frames_by_au[au] += 1
                group_stats[g] = {
                    "frames": len(fs), "adaptive_face_detected": detected,
                    "recovered_any_valid": recovered_any,
                    "recovered_any_valid_rate": round(recovered_any / max(len(fs), 1), 4),
                    "recovered_valid_cells": recovered_cells,
                    "recovered_full_cells": recovered_full,
                    "recovered_partial_cells": recovered_partial,
                    "recovered_frames_by_au": dict(recovered_frames_by_au),
                }
            # Per-AU gap statistics (baseline vs hybrid optimized).
            per_au = {}
            for au in AU_NAMES:
                bflags = _per_au_valid_flags(frames, window, au_base, {}, au)
                oflags = _per_au_valid_flags(frames, window, au_base, recovered, au)
                per_au[au] = {"baseline": gaps_from_flags(bflags), "optimized": gaps_from_flags(oflags)}
            # 16-frame temporal-window availability (same as deep.py sliding step 10).
            def temporal_windows_ok(flags: list[bool]) -> int:
                count = 0
                n = len(flags)
                for start in range(0, max(0, n - 15), 10):
                    if all(flags[start:start + 16]):
                        count += 1
                return count
            face_temporal_base = temporal_windows_ok(base_face_valid)
            face_temporal_opt = temporal_windows_ok(opt_face_geom)
            au_temporal_base = temporal_windows_ok(base_au_valid)
            au_temporal_opt = temporal_windows_ok(opt_au_valid)
            # Reliability on evaluated recovery/control rows.
            eval_rows = [r for r in rec_rows if int(r["window"]) == window]
            diffs = []
            accepted_diffs = []
            residuals = []
            reasons = Counter()
            cell_valid_by_au = Counter()
            cell_full = cell_partial = 0
            for r in eval_rows:
                if r.get("alignment_a_residual") is not None:
                    residuals.append(float(r["alignment_a_residual"]))
                for au in AU_NAMES:
                    info = (r.get("per_au") or {}).get(au) or {}
                    if info.get("diff_0_5") is not None:
                        diffs.append(float(info["diff_0_5"]))
                        if info.get("valid"):
                            accepted_diffs.append(float(info["diff_0_5"]))
                    if info.get("valid"):
                        cell_valid_by_au[au] += 1
                        if info.get("scope") == "full":
                            cell_full += 1
                        else:
                            cell_partial += 1
                    for reason in info.get("reasons", []):
                        reasons[reason] += 1
            control_rows = [r for r in eval_rows if r.get("selected_kind") == "control_sample"]
            control_any = sum(1 for r in control_rows if r.get("any_valid"))
            control_full = sum(1 for r in control_rows if r.get("full_valid_count") == 12)
            base_diffs = []
            for r in control_rows:
                bd = r.get("baseline_intensity_diff")
                if bd:
                    base_diffs.append(bd["p95"])
            recovered_rows = [r for r in eval_rows if r.get("selected_kind") == "baseline_failed"]
            recovered_any = sum(1 for r in recovered_rows if r.get("any_valid"))
            alignment_a_ok = sum(1 for r in eval_rows if r.get("alignment_a_residual") is not None)
            alignment_b_ok = sum(1 for r in eval_rows if r.get("alignment_b_residual") is not None)
            seat_out["windows"][str(window)] = {
                "frame_range": [lo, hi],
                "frames": len(frames),
                "baseline_face_valid": gaps_from_flags(base_face_valid),
                "adaptive_face_geometry": gaps_from_flags(opt_face_geom),
                "baseline_au_frame": gaps_from_flags(base_au_valid),
                "optimized_au_frame": gaps_from_flags(opt_au_valid),
                "per_au": per_au,
                "baseline_au_failure_groups": group_stats,
                "temporal_16frame_windows": {
                    "baseline_face_valid": face_temporal_base,
                    "optimized_face_geometry": face_temporal_opt,
                    "baseline_au_valid": au_temporal_base,
                    "optimized_au_any": au_temporal_opt,
                },
                "reliability": {
                    "evaluated_rows": len(eval_rows),
                    "recovered_rows": len(recovered_rows),
                    "recovered_any_valid": recovered_any,
                    "control_rows": len(control_rows),
                    "control_any_valid": control_any,
                    "control_all12_valid": control_full,
                    "alignment_a_success": alignment_a_ok,
                    "alignment_b_success": alignment_b_ok,
                    "alignment_a_residual_p50": round(float(np.percentile(residuals, 50)), 3) if residuals else None,
                    "alignment_a_residual_p95": round(float(np.percentile(residuals, 95)), 3) if residuals else None,
                    "repeat_diff_all_p50": round(float(np.percentile(diffs, 50)), 4) if diffs else None,
                    "repeat_diff_all_p95": round(float(np.percentile(diffs, 95)), 4) if diffs else None,
                    "repeat_diff_accepted_p50": round(float(np.percentile(accepted_diffs, 50)), 4) if accepted_diffs else None,
                    "repeat_diff_accepted_p95": round(float(np.percentile(accepted_diffs, 95)), 4) if accepted_diffs else None,
                    "accepted_cells": cell_full + cell_partial,
                    "accepted_full_cells": cell_full,
                    "accepted_partial_cells": cell_partial,
                    "accepted_cells_by_au": dict(cell_valid_by_au),
                    "rejection_reasons": dict(reasons),
                    "control_baseline_diff_p95_median": round(float(np.median(base_diffs)), 4) if base_diffs else None,
                    "control_baseline_diff_p95_max": round(float(np.max(base_diffs)), 4) if base_diffs else None,
                },
            }
            md_rows.append((seat, window, frames, base_face_valid, opt_face_geom, base_au_valid, opt_au_valid,
                            fail_groups, group_stats, seat_out["windows"][str(window)]))
        result["seats"][seat] = seat_out
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(result, out_dir / "SIDE_PROFILE_REPORT.md")
    return result


def _write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = ["# 侧脸感知断档优化实验（独立分支）", ""]
    lines.append("## 根因定位")
    lines.append("")
    lines.append("- 旧 LibreFace AU 入口在 `deep.py` 中对整帧使用 `max(|yaw|,|pitch|) > 25° => reason=pose` 的全局姿态硬门控；轻度侧脸（25–35°）不是严重侧脸，却被整组 12 项 AU 全部丢弃。")
    lines.append("- MediaPipe 固定座位 ROI + 上一框固定扩边重检；在侧脸/低头时检测失败或 yaw>35 被 `large_profile` 判 invalid，导致脸轨迹和 AU 长缺口。")
    lines.append("- 对齐使用固定 5 点等权相似变换，远侧眼/嘴角在侧脸时被压缩，独立 AU 质量没有按可见半脸/区域判断；LibreFace 对角度和镜像敏感（已有实验报告）。")
    lines.append("- DFER-CLIP/S2D 是 16 帧窗口分类器，输入依赖同一批人脸裁剪；缺帧会直接拒绝窗口，且报告已表明其不适合作为逐帧 AU 替代。")
    lines.append("")
    lines.append("## 改进方法")
    lines.append("")
    lines.append("- 头姿自适应裁剪：依据上一帧 yaw/pitch 预测头部中心与尺度，增加座位 ROI / 预测头框 / 上一框扩边 / 宽 ROI 多候选重捕获；只接受真实 MediaPipe 检测，不做数值插值。")
    lines.append("- 追踪保留侧脸几何：旧质量门控只作记录，不在追踪阶段丢弃 yaw>35 的真实关键点；严格区分检测几何覆盖与 AU 有效覆盖。")
    lines.append("- 局部可见区域：由眼宽/脸高、嘴宽/脸高构造可见半脸与区域掩码，为 12 项 AU 分配 `full` / `unilateral_visible` / `partial_mouth` / 不可见。")
    lines.append("- 独立 AU 质量：可见区域 + 两次独立对齐（自适应关键点加权对齐 vs 备选裁剪重检/均匀对齐）的 LibreFace 输出重复性（0–5 强度差 <= 0.15）共同决定每项 AU 是否有效；保留原始 raw 与拒绝原因。")
    lines.append("- 基线有效帧保留原测量；仅在旧入口缺测帧上启用恢复，控制抽样用于验证不回归。")
    lines.append("")
    lines.append("## 真实视频结果")
    lines.append("")
    for seat, sw in result["seats"].items():
        for win, w in sw["windows"].items():
            r = w["reliability"]
            lines.append(f"### {seat} / window {win} ({w['frame_range'][0]}–{w['frame_range'][1]-1}, {w['frames']} 帧)")
            lines.append("")
            lines.append(f"- 人脸几何覆盖：旧 {w['baseline_face_valid']['valid']}/{w['frames']} ({w['baseline_face_valid']['coverage']*100:.2f}%)，新 {w['adaptive_face_geometry']['valid']}/{w['frames']} ({w['adaptive_face_geometry']['coverage']*100:.2f}%)；最长缺口 {w['baseline_face_valid']['longest_gap_frames']}→{w['adaptive_face_geometry']['longest_gap_frames']} 帧")
            lines.append(f"- 帧级 AU 覆盖：旧 {w['baseline_au_frame']['valid']}/{w['frames']} ({w['baseline_au_frame']['coverage']*100:.2f}%)，新 {w['optimized_au_frame']['valid']}/{w['frames']} ({w['optimized_au_frame']['coverage']*100:.2f}%)；最长缺口 {w['baseline_au_frame']['longest_gap_frames']}→{w['optimized_au_frame']['longest_gap_frames']} 帧；≥5帧缺口 {w['baseline_au_frame']['gaps_ge_5']}→{w['optimized_au_frame']['gaps_ge_5']}")
            for g, gs in w["baseline_au_failure_groups"].items():
                lines.append(f"  - 失败组 `{g}`：{gs['frames']} 帧；自适应有脸 {gs['adaptive_face_detected']}；恢复任一有效 AU {gs['recovered_any_valid']}（{gs['recovered_any_valid_rate']*100:.1f}%）；有效 AU 单元 {gs['recovered_valid_cells']}（full {gs['recovered_full_cells']} / partial {gs['recovered_partial_cells']}）")
            lines.append(f"- 16帧时序窗口可用数：人脸 {w['temporal_16frame_windows']['baseline_face_valid']}→{w['temporal_16frame_windows']['optimized_face_geometry']}；AU {w['temporal_16frame_windows']['baseline_au_valid']}→{w['temporal_16frame_windows']['optimized_au_any']}")
            key_aus = []
            for au in ("AU06", "AU12", "AU25"):
                if au in w["per_au"]:
                    b = w["per_au"][au]["baseline"]
                    o = w["per_au"][au]["optimized"]
                    key_aus.append(f"{au} {b['valid']}→{o['valid']} 帧/最长缺口 {b['longest_gap_frames']}→{o['longest_gap_frames']}")
            if key_aus:
                lines.append("- 关键 AU 覆盖：" + "；".join(key_aus))
            lines.append(f"- 恢复可靠性：评估 {r['evaluated_rows']} 行（基线缺测 {r['recovered_rows']}，控制抽样 {r['control_rows']}）；恢复有效 {r['recovered_any_valid']}；控制行有效 {r['control_any_valid']}/{r['control_rows']}（12项全通过 {r['control_all12_valid']}/{r['control_rows']}）；对齐成功 A={r['alignment_a_success']} B={r['alignment_b_success']}；A残差 P50/P95={r['alignment_a_residual_p50']}/{r['alignment_a_residual_p95']}；重复差 P95 全部={r['repeat_diff_all_p95']} 接受={r['repeat_diff_accepted_p95']}；接受单元 full={r['accepted_full_cells']} partial={r['accepted_partial_cells']}；控制行相对基线差 P95 中位/最大={r['control_baseline_diff_p95_median']}/{r['control_baseline_diff_p95_max']}")
            lines.append("")
    lines.append("## 限制")
    lines.append("")
    lines.append("- 没有人工 AU 真值；覆盖率和重复性不是准确率。")
    lines.append("- 仅对基线缺测帧做恢复推断，基线有效帧保留原测量并用控制抽样检验。")
    lines.append("- 阈值（区域可见性、重复性 0.15、对齐残差 42）为实验预设，未做大规模调参；不声称显著侧脸已完全解决。")
    lines.append("- DFER-CLIP/S2D 分数未重算；只报告其窗口输入可用性变化。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate side-profile experiment")
    ap.add_argument("--video", required=True)
    ap.add_argument("--baseline-root", required=True)
    ap.add_argument("--tracking-dir", required=True)
    ap.add_argument("--au-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seats", default="huang,li")
    args = ap.parse_args(argv)
    evaluate(args.video, Path(args.baseline_root).resolve(), Path(args.tracking_dir).resolve(),
             Path(args.au_dir).resolve(), Path(args.out).resolve(),
             [s.strip() for s in args.seats.split(",") if s.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
