"""Stage1 V2 perception runner: PTS media, shots, tracking, face, flow, pose, hands, audio, macro."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ..core.cache_manager import CacheManager, compute_fingerprint
from ..core.config import config_sha256, load_config
from ..core.io import write_json, write_jsonl
from ..core.logging import StageLogger
from ..core.schemas import DataVersion, MacroExpression
from ..core.schemas.common import utc_now
from .audio import AudioPerceiver
from .audio.active_speaker import ActiveSpeakerMatcher
from .face import FacePerceiver
from .face.openface_adapter import OpenFaceAdapter
from .features import write_stage1_features
from .hands import HandsPerceiver
from .macro import MacroExpressionPerceiver
from .optical_flow import FLOW_REGIONS, LocalOpticalFlow
from .pose import PosePerceiver
from .tracking import PersonTracker, aggregate_tracks
from .video import ShotDetectorV2, build_shots, probe_video
from .video.shots import load_manual_shots


def _default_row(frame_idx: int, pts_sec: float, person_id: str, shot_id: int) -> dict[str, Any]:
    return {
        "frame_index": int(frame_idx), "pts_sec": round(float(pts_sec), 6),
        "person_id": person_id, "track_id": None, "shot_id": int(shot_id),
        "tracking_source": None, "tracking_confidence": None,
        "bbox_x0": None, "bbox_y0": None, "bbox_x1": None, "bbox_y1": None,
        "face_valid": 0, "face_quality_score": None, "face_occluded": None,
        "face_blur_laplacian": None, "face_px": None,
        "face_yaw": None, "face_pitch": None, "face_roll": None,
        "face_reasons": None, "face_backend": None,
        "raw_face_valid": 0, "raw_face_quality_score": None, "raw_face_occluded": None,
        "raw_face_blur_laplacian": None, "raw_face_px": None,
        "raw_face_yaw": None, "raw_face_pitch": None, "raw_face_roll": None,
        "raw_flow_validity": None, "raw_flow_motion_mean": None, "raw_flow_motion_max": None,
        "raw_flow_symmetry_abs": None,
        "raw_pose_quality": None, "raw_pose_torso_lean_deg": None,
        "raw_pose_shoulder_raise": None, "raw_pose_head_turn_deg": None,
        "raw_pose_arm_span_ratio": None, "raw_pose_hands_to_torso_ratio": None,
        "raw_pose_arms_folded_hint": None,
        "raw_pose_left_elbow": None, "raw_pose_right_elbow": None,
        "raw_hand_count": 0, "raw_hand_touching_face": 0, "raw_hand_motion_speed_max": None,
        "raw_speech_mask_global": None, "raw_person_speech_mask": None,
        "raw_person_speech_confidence": None,
        "raw_rms_db": None, "raw_f0_hz": None, "raw_speech_prob": None,
        "macro_top1": None,
    }


def _merge_row(rows_by_person: dict[str, dict[str, Any]], pid: str, frame_idx: int,
               pts_sec: float, shot_id: int) -> dict[str, Any]:
    if pid not in rows_by_person:
        rows_by_person[pid] = _default_row(frame_idx, pts_sec, pid, shot_id)
    return rows_by_person[pid]


def run_stage1(video_path: str | Path, cfg: dict[str, Any] | None = None, *,
               output_root: str | Path = "outputs", config_path: str | Path | None = None,
               force: bool = False, manual_shots: str | Path | None = None,
               progress: bool = True) -> dict[str, Any]:
    src = Path(video_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(video_path)
    cfg = cfg or load_config(config_path)
    video_name = src.stem
    v2_root = (Path(output_root) / video_name / "v2").resolve()
    stage_name = "stage1"
    cache = CacheManager(v2_root, cache_enabled=bool(cfg.get("pipeline", {}).get("cache", True)),
                         resume=bool(cfg.get("pipeline", {}).get("resume", True)))
    s1 = cache.stage_dir(stage_name)
    logs_dir = v2_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = StageLogger(logs_dir / "stage1.log.jsonl", stage=stage_name, run_id="2.0")
    fp = compute_fingerprint([src], {"config_sha256": config_sha256(cfg), "stage": stage_name,
                                     "version": "2.0", "manual_shots": str(manual_shots) if manual_shots else None})
    if not force and cache.is_fresh(stage_name, fp):
        m = cache.load_manifest(stage_name)
        logger.info("stage1 cache hit", fingerprint=fp)
        return {"cached": True, "stage_dir": str(s1), "outputs": m.outputs if m else {},
                "manifest": m.to_dict() if m else None}
    data_version = DataVersion(config_sha256=config_sha256(cfg), metadata={"video_name": video_name})
    manifest = cache.begin(stage_name, "2.0", fp, data_version, {"source_path": str(src)})
    logger.info("stage1 start", source=str(src), fingerprint=fp)
    t0 = time.time()
    try:
        meta = probe_video(src, include_frames=True)
        data_version.source_sha256 = meta.source_sha256
        fps = float(meta.fps_nominal or 30.0)
        pts_list = [float(f.pts_sec) for f in meta.frames]
        write_json(s1 / "video_meta.json", meta.to_dict())
        shot_detector = ShotDetectorV2(cfg)
        tracker = PersonTracker(cfg)
        face_perceiver = FacePerceiver(cfg)
        openface = OpenFaceAdapter(cfg)
        openface.prepare(src, s1 / "openface")
        flow = LocalOpticalFlow(cfg, fps)
        pose = PosePerceiver(cfg)
        hands = HandsPerceiver(cfg)
        macro = MacroExpressionPerceiver(cfg)
        audio = AudioPerceiver(cfg)

        cap = cv.VideoCapture(str(src))
        if not cap.isOpened():
            raise IOError(f"cannot open video: {src}")
        rows: list[dict[str, Any]] = []
        track_frame_records: list[dict[str, Any]] = []
        pose_obs_list: list[Any] = []
        hand_obs_list: list[Any] = []
        macro_list: list[MacroExpression] = []
        shot_ids: list[int] = []
        shot_first = 0
        shot_id = 0
        cut_scores: dict[int, float] = {}
        frame_idx = 0
        q_brightness: list[float] = []
        q_blur: list[float] = []
        modality_errors: dict[str, dict[str, Any]] = {}

        def record_modality_error(module: str, exc: Exception, frame_no: int | None = None):
            e = modality_errors.setdefault(module, {"count": 0, "examples": []})
            e["count"] += 1
            if len(e["examples"]) < 5:
                e["examples"].append({"frame_index": frame_no,
                                      "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
            if e["count"] <= 2:
                logger.warn("modality error isolated", module=module, frame_index=frame_no,
                            error=f"{type(exc).__name__}: {str(exc)[:240]}")
        shots_cfg = cfg.get("shots") or cfg.get("video", {}).get("shots", {})
        min_shot_frames = int(shots_cfg.get("min_shot_frames", 6))
        shot_threshold = float(shots_cfg.get("threshold", 0.34))
        shots_enabled = bool(shots_cfg.get("enabled", True))
        macro_stride = max(1, int(cfg.get("macro_expression", {}).get("frame_stride", 1)))
        pose_stride = max(1, int(cfg.get("pose", {}).get("frame_stride", 1)))
        hands_stride = max(1, int(cfg.get("hands", {}).get("frame_stride", 1)))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx >= len(pts_list):
                dt = 1.0 / fps
                pts_list.append((pts_list[-1] + dt) if pts_list else 0.0)
            pts = pts_list[frame_idx]
            # Lightweight global frame quality summary on downscaled grayscale.
            gh, gw = frame.shape[:2]
            sc = min(1.0, 320.0 / max(gw, 1))
            small_gray = cv.cvtColor(cv.resize(frame, (max(1, int(gw * sc)), max(1, int(gh * sc)))) if sc < 1 else frame, cv.COLOR_BGR2GRAY)
            q_brightness.append(float(small_gray.mean()))
            q_blur.append(float(cv.Laplacian(small_gray, cv.CV_64F).var()))
            if shots_enabled and manual_shots is None:
                score = shot_detector.score(frame)
                if frame_idx > 0 and score >= shot_threshold and frame_idx - shot_first >= min_shot_frames:
                    shot_id += 1
                    shot_first = frame_idx
                    cut_scores[frame_idx] = round(float(score), 4)
            shot_ids.append(shot_id)
            if manual_shots is None and frame_idx == 0:
                shot_detector.score(frame)

            try:
                tracks = tracker.process_frame(frame, frame_idx, shot_id, pts)
            except Exception as exc:
                record_modality_error("tracking", exc, frame_idx)
                tracks = []
            try:
                faces, synthetic = face_perceiver.analyze(frame, frame_idx, pts, tracks, shot_id)
            except Exception as exc:
                record_modality_error("face", exc, frame_idx)
                faces, synthetic = [], []
            if synthetic:
                tracks = tracks + synthetic
            known_pids = {tr["person_id"] for tr in tracks}
            for fo in faces:
                if fo.person_id not in known_pids and not fo.person_id.endswith("_auto"):
                    bbox = (fo.metadata or {}).get("bbox") or (0.0, 0.0, float(frame.shape[1]), float(frame.shape[0]))
                    tracks.append({
                        "person_id": fo.person_id, "track_id": -abs(hash(fo.person_id)) % 100000,
                        "shot_id": shot_id, "frame_index": frame_idx, "pts_sec": pts,
                        "bbox": tuple(float(x) for x in bbox), "tracking_confidence": fo.quality_score,
                        "source": f"face_track:{face_perceiver.name}",
                    })
                    known_pids.add(fo.person_id)
            try:
                flow_obs = flow.process(frame, frame_idx, pts, faces, shot_id)
            except Exception as exc:
                record_modality_error("optical_flow", exc, frame_idx)
                flow_obs = []
            pose_obs = []
            if pose_stride == 1 or frame_idx % pose_stride == 0:
                try:
                    pose_obs = pose.process(frame, frame_idx, pts, tracks, shot_id)
                except Exception as exc:
                    record_modality_error("pose", exc, frame_idx)
                    pose_obs = []
            hand_obs = []
            if hands_stride == 1 or frame_idx % hands_stride == 0:
                try:
                    hand_obs = hands.process(frame, frame_idx, pts, tracks, faces, shot_id)
                except Exception as exc:
                    record_modality_error("hands", exc, frame_idx)
                    hand_obs = []
            pose_obs_list.extend(pose_obs)
            hand_obs_list.extend(hand_obs)
            macro_by_person: dict[str, MacroExpression] = {}
            if (macro.available and face_perceiver.backend is not None
                    and (macro_stride == 1 or frame_idx % macro_stride == 0)):
                buffer = getattr(face_perceiver.backend, "landmark_buffer", {})
                for fo in faces:
                    if not fo.valid:
                        continue
                    key = fo.landmarks_ref.split("#", 1)[1] if fo.landmarks_ref and "#" in fo.landmarks_ref else f"{fo.person_id}__{frame_idx}"
                    lm = buffer.get(key)
                    try:
                        mo = macro.infer(frame, fo, lm)
                    except Exception as exc:
                        record_modality_error("macro_expression", exc, frame_idx)
                        mo = None
                    if mo is not None:
                        macro_list.append(mo)
                        macro_by_person[fo.person_id] = mo

            rows_by_person: dict[str, dict[str, Any]] = {}
            track_by_pid: dict[str, dict[str, Any]] = {}
            for tr in tracks:
                pid = tr["person_id"]
                track_by_pid[pid] = tr
                track_frame_records.append(dict(tr))
                row = _merge_row(rows_by_person, pid, frame_idx, pts, shot_id)
                row.update({
                    "track_id": tr.get("track_id"), "tracking_source": tr.get("source"),
                    "tracking_confidence": tr.get("tracking_confidence"),
                    "bbox_x0": float(tr["bbox"][0]), "bbox_y0": float(tr["bbox"][1]),
                    "bbox_x1": float(tr["bbox"][2]), "bbox_y1": float(tr["bbox"][3]),
                })
            if openface.available and faces:
                au_vals = openface.for_frame(frame_idx)
                if au_vals:
                    for fo in faces:
                        fo.facs_au = dict(au_vals)
                        fo.facs_au_backend = "openface"
            face_by_pid = {fo.person_id: fo for fo in faces}
            for fo in faces:
                pid = fo.person_id
                row = _merge_row(rows_by_person, pid, frame_idx, pts, shot_id)
                bbox = (fo.metadata or {}).get("bbox")
                if bbox and row["bbox_x0"] is None:
                    row.update({"bbox_x0": float(bbox[0]), "bbox_y0": float(bbox[1]),
                                "bbox_x1": float(bbox[2]), "bbox_y1": float(bbox[3])})
                row.update({
                    "face_valid": int(bool(fo.valid)),
                    "face_quality_score": fo.quality_score,
                    "face_occluded": None if fo.occluded is None else int(bool(fo.occluded)),
                    "face_blur_laplacian": fo.blur_laplacian,
                    "face_px": (fo.metadata or {}).get("face_px"),
                    "face_yaw": fo.yaw, "face_pitch": fo.pitch, "face_roll": fo.roll,
                    "face_reasons": ",".join(fo.quality_reasons) if fo.quality_reasons else None,
                    "face_backend": (fo.metadata or {}).get("face_backend"),
                    "raw_face_valid": int(bool(fo.valid)),
                    "raw_face_quality_score": fo.quality_score,
                    "raw_face_occluded": None if fo.occluded is None else int(bool(fo.occluded)),
                    "raw_face_blur_laplacian": fo.blur_laplacian,
                    "raw_face_px": (fo.metadata or {}).get("face_px"),
                    "raw_face_yaw": fo.yaw, "raw_face_pitch": fo.pitch, "raw_face_roll": fo.roll,
                })
                for bs_name, bs_val in (fo.blendshapes or {}).items():
                    row[f"raw_bs_{bs_name}"] = float(bs_val)
                for au_name, au_val in (fo.facs_au or {}).items():
                    row[f"raw_au_{au_name}"] = float(au_val)
            flow_by_pid = {fo.person_id: fo for fo in flow_obs}
            for fo in flow_obs:
                row = _merge_row(rows_by_person, fo.person_id, frame_idx, pts, shot_id)
                row["raw_flow_validity"] = fo.validity_score
                md = fo.metadata or {}
                row["raw_flow_motion_mean"] = md.get("motion_mean")
                row["raw_flow_motion_max"] = md.get("motion_max")
                sym_vals = [r.get("symmetry") for r in fo.regions.values() if r.get("symmetry") is not None]
                row["raw_flow_symmetry_abs"] = round(float(np.mean(sym_vals)), 6) if sym_vals else None
                for rname in FLOW_REGIONS:
                    reg = fo.regions.get(rname) or {}
                    row[f"raw_flow_{rname}_magnitude"] = reg.get("magnitude")
                    row[f"raw_flow_{rname}_speed"] = reg.get("speed")
            pose_by_pid: dict[str, list[dict[str, Any]]] = {}
            for po in pose_obs:
                pose_by_pid.setdefault(po.person_id, []).append({
                    "raw_pose_quality": po.quality_score,
                    "raw_pose_torso_lean_deg": po.torso_lean_deg,
                    "raw_pose_shoulder_raise": po.shoulder_raise,
                    "raw_pose_head_turn_deg": po.head_turn_deg,
                    "raw_pose_arm_span_ratio": po.arm_span_ratio,
                    "raw_pose_hands_to_torso_ratio": po.hands_to_torso_ratio,
                    "raw_pose_arms_folded_hint": (1 if (po.metadata or {}).get("arms_folded_hint") else 0)
                    if (po.metadata or {}).get("arms_folded_hint") is not None else None,
                    "raw_pose_left_elbow": po.joint_angles.get("left_elbow"),
                    "raw_pose_right_elbow": po.joint_angles.get("right_elbow"),
                })
            for pid, vals in pose_by_pid.items():
                last = vals[-1]
                row = _merge_row(rows_by_person, pid, frame_idx, pts, shot_id)
                row.update(last)
            hands_by_pid: dict[str, list[Any]] = {}
            for ho in hand_obs:
                hands_by_pid.setdefault(ho.person_id, []).append(ho)
            for pid, hlist in hands_by_pid.items():
                row = _merge_row(rows_by_person, pid, frame_idx, pts, shot_id)
                speeds = [h.motion_speed for h in hlist if h.motion_speed is not None]
                row["raw_hand_count"] = len(hlist)
                row["raw_hand_touching_face"] = int(any(bool(h.touching_face) for h in hlist))
                row["raw_hand_motion_speed_max"] = max(speeds) if speeds else None
            for pid, mo in macro_by_person.items():
                row = _merge_row(rows_by_person, pid, frame_idx, pts, shot_id)
                row["macro_top1"] = mo.top1
                for cls, prob in mo.probabilities.items():
                    row[f"raw_macro_{cls}_prob"] = prob
            if not rows_by_person:
                # Always keep a global row so audio/global features survive even without faces/tracks.
                _merge_row(rows_by_person, "unknown", frame_idx, pts, shot_id)
            rows.extend(rows_by_person.values())
            frame_idx += 1
            if progress and frame_idx % 200 == 0:
                logger.info("stage1 progress", frames=frame_idx, elapsed=round(time.time() - t0, 1))
        cap.release()
        face_perceiver.close()
        pose.close()
        hands.close()
        n = frame_idx
        if n > 0 and q_blur:
            import numpy as _np
            bmean = float(_np.mean(q_brightness))
            blmean = float(_np.mean(q_blur))
            meta.metadata["quality_summary"] = {
                "sampled_frames": len(q_blur),
                "brightness_mean": round(bmean, 3),
                "blur_laplacian_mean": round(blmean, 3),
                "dark_frame_ratio": round(float(sum(1 for x in q_brightness if x < 16.0) / n), 4),
                "blurry_frame_ratio": round(float(sum(1 for x in q_blur if x < float(cfg.get("face", {}).get("quality", {}).get("min_laplacian_var", 35.0))) / n), 4),
                "resolution": [meta.width, meta.height],
            }
            write_json(s1 / "video_meta.json", meta.to_dict())
        if manual_shots is not None:
            shot_ids, shots = load_manual_shots(manual_shots, meta, n)
            for row in rows:
                fi = int(row["frame_index"])
                if 0 <= fi < len(shot_ids):
                    row["shot_id"] = int(shot_ids[fi])
        else:
            shots = build_shots(shot_ids, pts_list[:n], cut_scores)
        write_json(s1 / "shots.json", [s.to_dict() for s in shots])

        # Audio features are global; per-person speech remains explicitly unknown.
        try:
            audio_res = audio.process(str(src), pts_list[:n], fps, shot_ids[:n], meta.has_audio)
        except Exception as exc:
            record_modality_error("audio", exc, None)
            from .audio import AudioResult
            audio_res = AudioResult([], [], {"available": False, "reason": f"audio_error:{type(exc).__name__}"})
        audio_by_frame = {}
        for i, f in enumerate(audio_res.features):
            audio_by_frame[i] = f
        for row in rows:
            fi = int(row["frame_index"])
            af = audio_by_frame.get(fi)
            if af:
                row.update({
                    "raw_rms_db": af.get("rms_db"),
                    "raw_f0_hz": af.get("f0_hz"),
                    "raw_speech_prob": af.get("speech_prob"),
                    "raw_speech_mask_global": None if af.get("speech_mask_global") is None else int(bool(af.get("speech_mask_global"))),
                })
            row["raw_person_speech_mask"] = None
            if row.get("macro_top1") is None:
                row["macro_top1"] = None
        # Conservative person-level active-speaker assignment (unknown when unreliable).
        if audio_res.features:
            speech_mask_global = np.array(
                [bool(f.get("speech_mask_global")) if f.get("speech_mask_global") is not None else False
                 for f in audio_res.features], dtype=bool)
        else:
            speech_mask_global = None
        active = ActiveSpeakerMatcher(cfg).assign(rows, speech_mask_global, fps)
        audio_res.metadata["active_speaker"] = active
        for pid, assign in active.get("assignments", {}).items():
            conf = active.get("confidence", {}).get(pid)
            for row in rows:
                if str(row.get("person_id")) != str(pid):
                    continue
                fi = int(row.get("frame_index", 0))
                if 0 <= fi < len(assign) and assign[fi] is not None:
                    row["raw_person_speech_mask"] = bool(assign[fi])
                    row["raw_person_speech_confidence"] = conf
        write_json(s1 / "audio_summary.json", audio_res.metadata)
        write_jsonl(s1 / "audio_features.jsonl", audio_res.features)
        write_jsonl(s1 / "transcript.jsonl", [t.to_dict() for t in audio_res.transcript])

        tracks_summary = aggregate_tracks(track_frame_records)
        write_jsonl(s1 / "person_tracks.jsonl", [t.to_dict() for t in tracks_summary])
        notes = []
        for po in pose_obs_list:
            notes.append(po.to_dict() if hasattr(po, "to_dict") else po)
        write_jsonl(s1 / "pose_observations.jsonl", notes)
        write_jsonl(s1 / "hand_observations.jsonl", [h.to_dict() if hasattr(h, "to_dict") else h for h in hand_obs_list])
        write_jsonl(s1 / "macro_expressions.jsonl", [m.to_dict() for m in macro_list])

        # Save 478-point landmarks when MediaPipe produced them.
        if face_perceiver.backend is not None and getattr(face_perceiver.backend, "landmark_buffer", None):
            np.savez_compressed(s1 / "face_landmarks.npz", **face_perceiver.backend.landmark_buffer)
            landmarks_file = "face_landmarks.npz"
        else:
            landmarks_file = None

        # Normalize row schema so every row has identical keys (explicit nulls).
        all_keys = sorted({k for r in rows for k in r.keys()})
        for r in rows:
            for k in all_keys:
                r.setdefault(k, None)
        feature_meta = write_stage1_features(rows, s1, data_version, cfg)
        outputs = {
            "video_meta": "stage1/video_meta.json",
            "shots": "stage1/shots.json",
            "person_tracks": "stage1/person_tracks.jsonl",
            "frame_features": "stage1/" + Path(feature_meta.get("path", "frame_features.jsonl")).name,
            "frame_features_meta": "stage1/frame_features.meta.json",
            "audio_summary": "stage1/audio_summary.json",
            "audio_features": "stage1/audio_features.jsonl",
            "transcript": "stage1/transcript.jsonl",
            "pose_observations": "stage1/pose_observations.jsonl",
            "hand_observations": "stage1/hand_observations.jsonl",
            "macro_expressions": "stage1/macro_expressions.jsonl",
            "face_landmarks": f"stage1/{landmarks_file}" if landmarks_file else None,
            "manifest": "stage1/manifest.json",
        }
        manifest.data_version = data_version
        manifest.metadata.update({
            "backend": {
                "tracking": tracker.info(),
                "face": face_perceiver.info(),
                "optical_flow": flow.info(),
                "pose": pose.info(),
                "hands": hands.info(),
                "macro_expression": macro.info(),
                "openface_facs_au": openface.info(),
                "audio": {k: audio_res.metadata.get(k) for k in
                          ("available", "vad_backend_used", "active_frames", "transcript", "person_speech_assignment")},
            },
            "frames_processed": n,
            "rows": len(rows),
            "person_tracks": len(tracks_summary),
            "duration_sec": meta.duration_sec,
            "fps_nominal": fps,
            "time_source": meta.metadata.get("time_source"),
            "is_vfr": meta.is_vfr,
            "elapsed_sec": round(time.time() - t0, 3),
            "preserve_original_video": True,
            "no_frame_interpolation": True,
            "video_quality_summary": meta.metadata.get("quality_summary"),
            "modality_errors": modality_errors,
            "error_isolation": "per-modality inference errors isolated and audited",
        })
        cache.complete(manifest, outputs)
        logger.info("stage1 completed", frames=n, rows=len(rows), elapsed=round(time.time() - t0, 3))
        return {"cached": False, "stage_dir": str(s1), "outputs": outputs,
                "manifest": manifest.to_dict()}
    except Exception as exc:
        cache.fail(manifest, type(exc).__name__, str(exc))
        logger.error("stage1 failed", error=str(exc), error_type=type(exc).__name__)
        raise
