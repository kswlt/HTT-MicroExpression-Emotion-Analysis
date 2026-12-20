"""Multi-scale evidence packs L0-L3 with shared file references and real media crops."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ...core.io import write_json
from ...core.schemas import (AtomicEvent, ContextBundle, EventCluster, EvidencePack, EvidenceRef,
                             TimeRange, TranscriptSegment)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ref(ref_id: str, kind: str, path: Path, base: Path,
         tr: TimeRange | None = None) -> EvidenceRef | None:
    if not path.is_file():
        return None
    try:
        uri = path.resolve().relative_to(base.resolve()).as_posix()
    except Exception:
        uri = str(path.resolve())
    return EvidenceRef(ref_id=ref_id, kind=kind, uri=uri, time_range=tr,
                       checksum=_sha256(path)).validate()


def _clip_window(start: float, end: float, apex: float, duration: float,
                 cfg: dict[str, Any]) -> tuple[float, float]:
    ev = cfg.get("stage2", {}).get("evidence", {})
    pad_b = float(ev.get("pad_before_sec", 2.5))
    pad_a = float(ev.get("pad_after_sec", 2.5))
    min_sec = float(ev.get("l1_clip_min_sec", 5.0))
    max_sec = float(ev.get("l1_clip_max_sec", 10.0))
    s = max(0.0, start - pad_b)
    e = min(duration, end + pad_a)
    if e - s < min_sec:
        need = min_sec - (e - s)
        s = max(0.0, s - need / 2)
        e = min(duration, e + need / 2)
        if e - s < min_sec:
            if s <= 0:
                e = min(duration, min_sec)
            elif e >= duration:
                s = max(0.0, e - min_sec)
    if e - s > max_sec:
        s = max(0.0, apex - max_sec / 2)
        e = min(duration, s + max_sec)
        if e - s < max_sec:
            s = max(0.0, e - max_sec)
    if e <= s:
        e = min(duration, s + 1.0 / 30.0)
    return round(s, 4), round(e, 4)


def _ffmpeg_clip(source: Path, start: float, end: float, out_path: Path) -> bool:
    if not shutil.which("ffmpeg"):
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.4f}", "-i", str(source),
           "-t", f"{max(end - start, 0.05):.4f}", "-map", "0:v:0", "-map", "0:a?",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out_path)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return out_path.is_file() and out_path.stat().st_size > 0
    except Exception:
        return False


def _nearest_row(rows: list[dict[str, Any]], pts: float, person_ids: list[str]) -> dict[str, Any] | None:
    best = None
    best_dt = float("inf")
    for r in rows:
        if person_ids and str(r.get("person_id")) not in person_ids and str(r.get("person_id")) != "unknown":
            continue
        t = float(r.get("pts_sec", 0.0))
        dt = abs(t - pts)
        if dt < best_dt:
            best_dt = dt
            best = r
    return best


def _read_frame(cap: cv.VideoCapture, frame_idx: int) -> np.ndarray | None:
    cap.set(cv.CAP_PROP_POS_FRAMES, int(max(0, frame_idx)))
    ok, frame = cap.read()
    return frame if ok else None


def _face_crop(frame: np.ndarray, row: dict[str, Any] | None, size: int = 320,
               margin: float = 1.35) -> np.ndarray:
    h, w = frame.shape[:2]
    if row:
        b = [row.get("bbox_x0"), row.get("bbox_y0"), row.get("bbox_x1"), row.get("bbox_y1")]
        if all(v is not None for v in b):
            x0, y0, x1, y1 = [float(v) for v in b]
            if x1 > x0 and y1 > y0:
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                side = max(x1 - x0, y1 - y0) * margin
                xa, ya = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                xb, yb = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
                if xb > xa and yb > ya:
                    return cv.resize(frame[ya:yb, xa:xb], (size, size), interpolation=cv.INTER_CUBIC)
    return cv.resize(frame, (size, size), interpolation=cv.INTER_CUBIC)


def _save_jpg(path: Path, img: np.ndarray, quality: int = 92) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def _flow_heatmap(prev_bgr: np.ndarray, cur_bgr: np.ndarray, out_path: Path,
                  raft_refiner: Any = None) -> tuple[bool, str]:
    try:
        flow = None
        method = "dis"
        if raft_refiner is not None and getattr(raft_refiner, "available", False):
            a = cv.resize(prev_bgr, (128, 128), interpolation=cv.INTER_AREA)
            b = cv.resize(cur_bgr, (128, 128), interpolation=cv.INTER_AREA)
            rflow = raft_refiner.refine_bgr(a, b)
            if rflow is not None and rflow.shape[:2] == (128, 128):
                flow = rflow
                method = "raft_small"
        if flow is None:
            g0 = cv.cvtColor(cv.resize(prev_bgr, (128, 128)), cv.COLOR_BGR2GRAY)
            g1 = cv.cvtColor(cv.resize(cur_bgr, (128, 128)), cv.COLOR_BGR2GRAY)
            dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow = dis.calc(g0, g1, None)
            base = cv.cvtColor(g1, cv.COLOR_GRAY2BGR)
        else:
            g1 = cv.cvtColor(cv.resize(cur_bgr, (128, 128)), cv.COLOR_BGR2GRAY)
            base = cv.cvtColor(g1, cv.COLOR_GRAY2BGR)
        mag = np.linalg.norm(flow, axis=2)
        mag = (mag / max(float(mag.max()), 1e-6) * 255).astype(np.uint8)
        heat = cv.applyColorMap(mag, cv.COLORMAP_JET)
        vis = cv.addWeighted(base, 0.45, heat, 0.55, 0)
        return _save_jpg(out_path, vis), method
    except Exception:
        return False, "failed"


def build_cluster_media(cluster: EventCluster, events: list[AtomicEvent],
                        rows: list[dict[str, Any]], source: Path, v2_root: Path,
                        duration: float, cfg: dict[str, Any],
                        raft_refiner: Any = None) -> dict[str, Any]:
    ev_dir = v2_root / "stage2" / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    cid = cluster.cluster_id
    tr = cluster.time_range
    apex_ev = max(events, key=lambda e: (e.apex_sec if e.apex_sec is not None else e.onset_sec))
    apex = float(apex_ev.apex_sec if apex_ev.apex_sec is not None else apex_ev.onset_sec)
    clip_start, clip_end = _clip_window(tr.start_sec, tr.end_sec, apex, duration, cfg)
    result: dict[str, Any] = {"clip_start": clip_start, "clip_end": clip_end, "files": {}}
    clip_path = ev_dir / f"clip_{cid}.mp4"
    if _ffmpeg_clip(source, clip_start, clip_end, clip_path):
        result["files"]["clip"] = clip_path
    cap = cv.VideoCapture(str(source))
    if not cap.isOpened():
        return result
    try:
        pids = sorted({e.person_id for e in events if e.person_id not in ("unknown", "interaction")})
        frames = {"onset": tr.start_sec, "apex": apex, "offset": tr.end_sec}
        row_by_stage: dict[str, dict[str, Any] | None] = {}
        fps = float(rows[0].get("_fps", 30.0)) if rows else 30.0
        # Prefer actual frame indices from atomic events for onset/apex/offset.
        frame_by_stage: dict[str, int] = {}
        onset_ev = min(events, key=lambda e: e.onset_sec)
        offset_ev = max(events, key=lambda e: e.offset_sec if e.offset_sec is not None else e.onset_sec)
        frame_by_stage["onset"] = int(onset_ev.onset_frame if onset_ev.onset_frame is not None else round(tr.start_sec * fps))
        frame_by_stage["apex"] = int(apex_ev.apex_frame if apex_ev.apex_frame is not None else round(apex * fps))
        frame_by_stage["offset"] = int(offset_ev.offset_frame if offset_ev.offset_frame is not None else round(tr.end_sec * fps))
        tiles = []
        for stage in ("onset", "apex", "offset"):
            fi = frame_by_stage[stage]
            img = _read_frame(cap, fi)
            if img is None:
                continue
            row = _nearest_row(rows, frames[stage], pids)
            row_by_stage[stage] = row
            full_path = ev_dir / f"keyframe_{cid}_{stage}.jpg"
            if _save_jpg(full_path, img, 90):
                result["files"][f"keyframe_{stage}"] = full_path
            crop = _face_crop(img, row)
            bar = np.full((30, crop.shape[1], 3), (26, 20, 34), np.uint8)
            cv.putText(bar, f"{stage.upper()} {frames[stage]:.2f}s f{fi}", (8, 20),
                       cv.FONT_HERSHEY_SIMPLEX, 0.52, (245, 238, 250), 1, cv.LINE_AA)
            tiles.append(np.vstack([bar, crop]))
        if tiles:
            strip_path = ev_dir / f"oao_strip_{cid}.jpg"
            if _save_jpg(strip_path, np.hstack(tiles), 94):
                result["files"]["oao_strip"] = strip_path
        # Flow heatmap at apex if face row available.
        apex_row = row_by_stage.get("apex")
        fi = frame_by_stage["apex"]
        if apex_row and fi > 0 and all(apex_row.get(k) is not None for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "pts_sec")):
            img_prev = _read_frame(cap, fi - 1)
            img_cur = _read_frame(cap, fi)
            if img_prev is not None and img_cur is not None:
                crop_prev = _face_crop(img_prev, apex_row, size=256)
                crop_cur = _face_crop(img_cur, apex_row, size=256)
                flow_path = ev_dir / f"flow_apex_{cid}.jpg"
                ok, flow_method = _flow_heatmap(crop_prev, crop_cur, flow_path, raft_refiner=raft_refiner)
                result["flow_method"] = flow_method
                if ok:
                    result["files"]["flow_heatmap"] = flow_path
    finally:
        cap.release()
    return result


def build_evidence_pack(cluster: EventCluster, events: list[AtomicEvent],
                        rows: list[dict[str, Any]], transcript: list[dict[str, Any]],
                        source: Path, v2_root: Path, duration: float,
                        cfg: dict[str, Any], media: dict[str, Any] | None = None,
                        raft_refiner: Any = None) -> tuple[EvidencePack, ContextBundle]:
    cid = cluster.cluster_id
    pack_id = cluster.evidence_pack_id or f"pack_{cid}"
    stage1_dir = v2_root / "stage1"
    stage2_dir = v2_root / "stage2"
    ev_dir = stage2_dir / "evidence"
    if media is None:
        media = build_cluster_media(cluster, events, rows, source, v2_root, duration, cfg,
                                    raft_refiner=raft_refiner)
    clip_start, clip_end = media.get("clip_start", cluster.time_range.start_sec), media.get("clip_end", cluster.time_range.end_sec)
    clip_tr = TimeRange(clip_start, clip_end).validate()
    files = media.get("files", {})

    l0: list[EvidenceRef] = []
    l1: list[EvidenceRef] = []
    l2: list[EvidenceRef] = []
    l3: list[EvidenceRef] = []
    def add(bucket, ref_id, kind, path, tr=None):
        ref = _ref(f"{pack_id}_{ref_id}", kind, Path(path), v2_root, tr)
        if ref is not None:
            bucket.append(ref)
    for stage in ("onset", "apex", "offset"):
        if f"keyframe_{stage}" in files:
            add(l0, f"keyframe_{stage}", "image", files[f"keyframe_{stage}"], clip_tr)
    if "oao_strip" in files:
        add(l0, "oao_strip", "image", files["oao_strip"], clip_tr)
    if "flow_heatmap" in files:
        add(l0, "flow_heatmap", "image", files["flow_heatmap"], clip_tr)
    feat_path = stage1_dir / "frame_features.parquet"
    if not feat_path.is_file():
        feat_path = stage1_dir / "frame_features.jsonl"
    add(l0, "frame_features", "feature_table", feat_path, clip_tr)
    atomic_path = stage2_dir / "atomic_events.jsonl"
    add(l0, "atomic_events", "json", atomic_path, clip_tr)
    if "clip" in files:
        add(l1, "clip", "video", files["clip"], clip_tr)
    add(l1, "pose_observations", "observations", stage1_dir / "pose_observations.jsonl", clip_tr)
    add(l1, "hand_observations", "observations", stage1_dir / "hand_observations.jsonl", clip_tr)
    # L2 interaction context: expanded transcript/dialogue window.
    ev_cfg = cfg.get("stage2", {}).get("evidence", {})
    l2_lo, l2_hi = ev_cfg.get("l2_context_sec", [20, 60])
    l2_pad = float(l2_hi if l2_hi <= 60 else 60)
    ctx_start = max(0.0, cluster.time_range.start_sec - l2_pad)
    ctx_end = min(duration, cluster.time_range.end_sec + l2_pad)
    ctx_tr = TimeRange(round(ctx_start, 4), round(ctx_end, 4)).validate()
    dialect_window = []
    for seg in transcript:
        s, e = float(seg.get("start_sec", 0.0)), float(seg.get("end_sec", 0.0))
        if s <= ctx_tr.end_sec and e >= ctx_tr.start_sec:
            dialect_window.append(seg)
    topic_index = [{"start_sec": seg.get("start_sec"), "end_sec": seg.get("end_sec"),
                    "topic": seg.get("text", "")[:40], "segment_id": seg.get("segment_id")}
                   for seg in dialect_window]
    ctx_file = ev_dir / f"context_{cid}.json"
    write_json(ctx_file, {"cluster_id": cid, "time_range": ctx_tr.to_dict(),
                          "transcript_segments": dialect_window,
                          "related_event_ids": [e.event_id for e in events],
                          "no_causal_claims": True})
    add(l2, "context_json", "json", ctx_file, ctx_tr)
    add(l2, "transcript", "json", stage1_dir / "transcript.jsonl", ctx_tr)
    # L3 global context.
    add(l3, "transcript_global", "json", stage1_dir / "transcript.jsonl", None)
    add(l3, "person_tracks", "observations", stage1_dir / "person_tracks.jsonl", None)
    add(l3, "stage1_manifest", "json", stage1_dir / "manifest.json", None)
    add(l3, "video_meta", "json", stage1_dir / "video_meta.json", None)

    pack = EvidencePack(
        pack_id=pack_id, cluster_id=cid, l0_micro=l0, l1_behavior=l1,
        l2_context=l2, l3_global=l3, context_bundle_id=f"ctx_{cid}",
        shared_refs_only=True,
        metadata={"legacy_media": {k: str(v) for k, v in files.items()},
                  "media_generated": True, "flow_heatmap_method": media.get("flow_method"),
                  "note": "L0 micro frames/crop/flow/features; L1 clip+pose/hands; L2 dialogue context; L3 global refs"},
    ).validate()
    seg_objs = []
    for seg in dialect_window:
        try:
            seg_objs.append(TranscriptSegment.from_dict(seg))
        except Exception:
            pass
    ctx = ContextBundle(
        bundle_id=f"ctx_{cid}",
        time_range=ctx_tr,
        transcript_segment_ids=[str(s.get("segment_id")) for s in dialect_window if s.get("segment_id")],
        speaker_ids=sorted({str(s.get("speaker_id", "unknown")) for s in dialect_window}),
        related_event_ids=[e.event_id for e in events],
        topic_index=topic_index,
        person_info={e.person_id: {"from_cluster": cid} for e in events if e.person_id not in ("unknown", "interaction")},
        dialogue_windows=seg_objs,
        metadata={"context_source": "stage1_transcript", "no_asr_available": len(transcript) == 0},
    ).validate()
    return pack, ctx
