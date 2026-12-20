#!/usr/bin/env python3
"""LibreFace 12-AU extraction with visible-region alignment and independent per-AU quality.

Run with the existing torch/timm experiment environment (no new model downloaded):
  PYTHONPATH=. ../astra-core/outputs/astra/env/bin/python experiments/side_profile/au_profile.py \
      --video "$SOURCE" --tracking-dir outputs/side_profile/tracking \
      --baseline-root ../kh-duo/outputs/duo --out outputs/side_profile/au

For baseline-failed frames (old pose/large_profile/no_face/AU gate) plus a deterministic
control sample, align two crops:
  A: visible-weighted similarity alignment from adaptive landmarks
  B: visible-weighted alignment from independently re-detected alternate crop landmarks
     (or uniform alignment from the same landmarks when alternate landmarks are absent)
An AU is accepted only if (1) its anatomical region is visible, (2) alignment succeeded,
and (3) A/B repeatability difference <= 0.15 on the 0-5 intensity scale. Raw values and
all rejection reasons are preserved; no gap fill/interpolation is used.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import cv2 as cv
import numpy as np

# Allow running from repository root.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.side_profile.common import (AU_INTENSITY, AU_NAMES, NOSE_AUS, MOUTH_AUS,
                                             SEATS, UPPER_AUS, WINDOWS, per_au_regions,
                                             read_jsonl, visibility_weights, weighted_align)

WEIGHT_SHA256 = "6b50fa3421de494fa6c4325477716b652878a27242ab37976d492e4c9fa0d8f5"
ARCH_SHA256 = "0579c7ee757e453dd98579822dda8eb755a218b397da306003b82bfadb7530ae"
REPEAT_THRESHOLD_0_5 = 0.15


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_libreface(arch: Path, weights: Path):
    import torch
    import timm
    if _sha(arch) != ARCH_SHA256:
        raise ValueError(f"LibreFace architecture sha mismatch: {arch}")
    if _sha(weights) != WEIGHT_SHA256:
        raise ValueError(f"LibreFace weight sha mismatch: {weights}")
    spec = importlib.util.spec_from_file_location("libreface_repvgg", arch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    create_model = timm.create_model

    def _no_pretrained(name, *args, **kwargs):
        kwargs["pretrained"] = False
        return create_model(name, *args, **kwargs)

    with patch.object(timm, "create_model", _no_pretrained):
        net = mod.RepVGG(SimpleNamespace(fm_distillation=False, dropout=.1, num_labels=12))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state["model"], strict=True)
    net.eval()
    return net, torch


def _normalize_tensor(torch, crops: list[np.ndarray]):
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    sd = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (x - mean) / sd


def _uniform_align(img: np.ndarray, lm: np.ndarray):
    from experiments.side_profile.common import weighted_align as wa
    return wa(img, lm, weights=np.ones(5, dtype=np.float64))


def _load_baseline(seat: str, baseline_root: Path):
    base = baseline_root / seat
    face_rows = read_jsonl(base / "face" / "observations.jsonl")
    au_rows = read_jsonl(base / "deep" / "au.jsonl")
    au_map = {(r["window"], r["frame"]): r for r in au_rows}
    face_map = {(r["window"], r["frame"]): r for r in face_rows}
    return face_map, au_map


def extract_au(video: Path, tracking_dir: Path, baseline_root: Path, out_dir: Path,
               net, torch, seats: list[str], progress: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for seat in seats:
        t0 = time.time()
        rows = read_jsonl(tracking_dir / f"{seat}_adaptive_face.jsonl")
        points = np.load(tracking_dir / f"{seat}_adaptive_points.npy", mmap_mode="r")
        alt_points = np.load(tracking_dir / f"{seat}_adaptive_alt_points.npy", mmap_mode="r")
        alt_rows = read_jsonl(tracking_dir / f"{seat}_adaptive_alt_meta.jsonl")
        alt_map = {(r["window"], r["frame"]): r for r in alt_rows}
        face_map, au_map = _load_baseline(seat, baseline_root)
        # Selected frames: all baseline face/AU failures + deterministic control sample.
        selected = []
        for r in rows:
            key = (r["window"], r["frame"])
            if not r.get("need_alt"):
                continue
            if r["state"] not in ("detected", "redetected"):
                continue
            selected.append(r)
        by_window: dict[int, list[dict[str, Any]]] = {}
        for r in selected:
            by_window.setdefault(r["window"], []).append(r)
        cap = cv.VideoCapture(str(video))
        if not cap.isOpened():
            raise IOError(str(video))
        out_rows: list[dict[str, Any]] = []
        batch_items: list[dict[str, Any]] = []
        batch_crops_a: list[np.ndarray] = []
        batch_crops_b: list[np.ndarray] = []

        def flush():
            if not batch_items:
                return
            with torch.inference_mode():
                va = net(_normalize_tensor(torch, batch_crops_a)).cpu().numpy()
                vb = net(_normalize_tensor(torch, batch_crops_b)).cpu().numpy()
            if va.shape != (len(batch_items), 12) or vb.shape != (len(batch_items), 12):
                raise ValueError("LibreFace output shape")
            if not np.isfinite(va).all() or not np.isfinite(vb).all():
                raise ValueError("LibreFace non-finite output")
            for item, a_raw, b_raw in zip(batch_items, va, vb):
                a5 = np.clip(a_raw * 5.0, 0, 5)
                b5 = np.clip(b_raw * 5.0, 0, 5)
                diff = np.abs(a5 - b5)
                regions = item["regions"]
                per_au = {}
                valid_names = []
                full_count = partial_count = 0
                for j, name in enumerate(AU_NAMES):
                    reg = regions[name]
                    rep_ok = bool(diff[j] <= REPEAT_THRESHOLD_0_5)
                    align_ok = item["alignment_ok"]
                    valid = bool(reg["visible"] and align_ok and rep_ok)
                    reasons = []
                    if not align_ok:
                        reasons.append("alignment_failed")
                    if not reg["visible"]:
                        reasons.append("region_not_visible")
                    if align_ok and not rep_ok:
                        reasons.append("repeatability_exceeded")
                    scope = reg["scope"] if valid else "none"
                    if valid:
                        valid_names.append(name)
                        if scope == "full":
                            full_count += 1
                        else:
                            partial_count += 1
                    per_au[name] = {
                        "visible": bool(reg["visible"]), "region": reg["region"], "scope": scope,
                        "repeat_ok": rep_ok, "diff_0_5": round(float(diff[j]), 4),
                        "intensity_0_5": round(float(a5[j]), 4), "valid": valid, "reasons": reasons,
                    }
                # Sanity comparison against cached baseline when baseline was valid (control).
                base_int = item.get("baseline_intensity")
                base_diff = None
                if base_int:
                    bvals = np.array([base_int[f"AU{k:02d}"] for k in AU_INTENSITY], dtype=float)
                    base_diff = {"p50": round(float(np.percentile(np.abs(a5 - bvals), 50)), 4),
                                 "p95": round(float(np.percentile(np.abs(a5 - bvals), 95)), 4),
                                 "max": round(float(np.max(np.abs(a5 - bvals))), 4)}
                out_rows.append({
                    "person_id": seat, "window": item["window"], "frame": item["frame"],
                    "pts": item["pts"], "selected_kind": item["selected_kind"],
                    "baseline_au_reason": item["baseline_au_reason"],
                    "state": item["state"], "used_crop": item["used_crop"],
                    "yaw": item["yaw"], "pitch": item["pitch"], "roll": item["roll"],
                    "geometry": item["geometry"], "visibility_weights": item["weights"],
                    "alignment_a_residual": item["residual_a"],
                    "alignment_b_residual": item["residual_b"],
                    "repeat_source": item["repeat_source"],
                    "alt_agree": item["alt_agree"],
                    "raw_a": [round(float(x), 5) for x in a_raw],
                    "intensity_a": {name: round(float(a5[j]), 4) for j, name in enumerate(AU_NAMES)},
                    "raw_b": [round(float(x), 5) for x in b_raw],
                    "intensity_b": {name: round(float(b5[j]), 4) for j, name in enumerate(AU_NAMES)},
                    "repeat_diff_0_5": {name: round(float(diff[j]), 4) for j, name in enumerate(AU_NAMES)},
                    "per_au": per_au,
                    "valid_aus": valid_names,
                    "any_valid": bool(valid_names),
                    "valid_count": len(valid_names),
                    "full_valid_count": full_count,
                    "partial_valid_count": partial_count,
                    "baseline_intensity_diff": base_diff,
                })
            batch_items.clear()
            batch_crops_a.clear()
            batch_crops_b.clear()

        for window in sorted(by_window):
            items = sorted(by_window[window], key=lambda x: x["frame"])
            lo, hi = WINDOWS[window]
            cap.set(cv.CAP_PROP_POS_FRAMES, lo)
            current = lo
            for r in items:
                target = r["frame"]
                while current < target:
                    if not cap.grab():
                        raise IOError(current)
                    current += 1
                ok, frame = cap.read()
                if not ok:
                    raise IOError(current)
                current += 1
                fi = r["local_index"]
                lm = np.asarray(points[fi])
                alt_lm = np.asarray(alt_points[fi])
                key = (window, target)
                base_au = au_map.get(key, {})
                base_face = face_map.get(key, {})
                baseline_failed = bool(base_au.get("intensity") is None) if base_au else True
                selected_kind = "baseline_failed" if baseline_failed else "control_sample"
                base_int = base_au.get("intensity")
                base_reason = base_au.get("reason", "no_baseline_au")
                # Alignment A: visible-weighted from primary adaptive landmarks.
                wa = weighted_align(frame, lm)
                # Alignment B: visible-weighted from alt landmarks if available, else uniform primary.
                repeat_source = None
                wb = None
                if np.isfinite(alt_lm).all():
                    wb = weighted_align(frame, alt_lm)
                    if wb is not None:
                        repeat_source = "alt_landmarks"
                if wb is None:
                    wb = _uniform_align(frame, lm)
                    repeat_source = "uniform_primary"
                if wa is None:
                    # cannot produce primary AU; preserve explicit missing row
                    out_rows.append({
                        "person_id": seat, "window": window, "frame": target, "pts": target / 25.0,
                        "selected_kind": selected_kind, "baseline_au_reason": base_reason,
                        "state": r["state"], "used_crop": r.get("used_crop"),
                        "yaw": r.get("yaw"), "pitch": r.get("pitch"), "roll": r.get("roll"),
                        "geometry": r.get("geometry") or {}, "visibility_weights": None,
                        "alignment_a_residual": None, "alignment_b_residual": None if wb is None else wb[2],
                        "repeat_source": repeat_source, "alt_agree": alt_map.get(key, {}).get("alt_agree"),
                        "raw_a": None, "intensity_a": None, "raw_b": None, "intensity_b": None,
                        "repeat_diff_0_5": None, "per_au": {},
                        "valid_aus": [], "any_valid": False, "valid_count": 0,
                        "full_valid_count": 0, "partial_valid_count": 0,
                        "baseline_intensity_diff": None,
                        "reasons": ["alignment_a_failed"],
                    })
                    continue
                crop_a, m_a, res_a, wts, geo = wa
                if wb is None:
                    # alignment B failed: still record A value but no AU can pass repeatability
                    crop_b = crop_a
                    res_b = None
                    alignment_ok = False
                else:
                    crop_b, m_b, res_b, wts_b, _ = wb
                    alignment_ok = True
                weights, _ = visibility_weights(lm)
                regions = per_au_regions(geo)
                item = {
                    "person_id": seat, "window": window, "frame": target, "pts": target / 25.0,
                    "selected_kind": selected_kind, "baseline_au_reason": base_reason,
                    "state": r["state"], "used_crop": r.get("used_crop"),
                    "yaw": r.get("yaw"), "pitch": r.get("pitch"), "roll": r.get("roll"),
                    "geometry": geo, "weights": [round(float(x), 4) for x in weights],
                    "residual_a": round(float(res_a), 3),
                    "residual_b": None if res_b is None else round(float(res_b), 3),
                    "repeat_source": repeat_source,
                    "alt_agree": alt_map.get(key, {}).get("alt_agree"),
                    "alignment_ok": alignment_ok,
                    "regions": regions,
                    "baseline_intensity": base_int,
                }
                batch_items.append(item)
                batch_crops_a.append(crop_a)
                batch_crops_b.append(crop_b)
                if len(batch_items) >= 16:
                    flush()
                if progress and len(out_rows) > 0 and len(out_rows) % 250 == 0:
                    print(f"[au] {seat} rows={len(out_rows)} batch={len(batch_items)} elapsed={time.time()-t0:.1f}s", flush=True)
        flush()
        cap.release()
        with (out_dir / f"{seat}_au_profile.jsonl").open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        summary = {
            "person_id": seat, "evaluated_rows": len(out_rows),
            "baseline_failed_rows": sum(1 for x in out_rows if x["selected_kind"] == "baseline_failed"),
            "control_rows": sum(1 for x in out_rows if x["selected_kind"] == "control_sample"),
            "mean_alignment_a_residual": round(float(np.mean([x["alignment_a_residual"] for x in out_rows if x.get("alignment_a_residual") is not None])), 3) if any(x.get("alignment_a_residual") is not None for x in out_rows) else None,
            "rows_any_valid": sum(1 for x in out_rows if x["any_valid"]),
            "rows_no_valid": sum(1 for x in out_rows if not x["any_valid"]),
            "valid_au_cells": sum(x["valid_count"] for x in out_rows),
            "full_valid_cells": sum(x["full_valid_count"] for x in out_rows),
            "partial_valid_cells": sum(x["partial_valid_count"] for x in out_rows),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        summaries[seat] = summary
        print(f"[au] {seat} summary: {summary}", flush=True)
    (out_dir / "au_profile_summary.json").write_text(
        json.dumps({"seats": summaries, "repeat_threshold_0_5": REPEAT_THRESHOLD_0_5,
                    "model": {"weight_sha256": WEIGHT_SHA256, "arch_sha256": ARCH_SHA256}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summaries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LibreFace profile AU extraction with independent per-AU quality")
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracking-dir", required=True)
    ap.add_argument("--baseline-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seats", default="huang,li")
    args = ap.parse_args(argv)
    net, torch = load_libreface(Path(args.arch).resolve(), Path(args.weights).resolve())
    torch.set_num_threads(5)
    cv.setNumThreads(1)
    extract_au(Path(args.video).resolve(), Path(args.tracking_dir).resolve(),
               Path(args.baseline_root).resolve(), Path(args.out).resolve(),
               net, torch, [s.strip() for s in args.seats.split(",") if s.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
