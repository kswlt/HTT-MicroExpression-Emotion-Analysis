"""FFprobe video probe preserving real per-frame PTS (seconds) and time base."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ...core.schemas import FrameTime, TimeRange, VideoMeta


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_rate(text: str | None) -> float | None:
    if not text:
        return None
    try:
        if "/" in text:
            a, b = text.split("/", 1)
            return float(a) / float(b) if float(b) else None
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def _ffprobe_json(path: Path) -> dict[str, Any]:
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found in PATH")
    cmd = [
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ]
    out = subprocess.check_output(cmd)
    return json.loads(out.decode("utf-8", errors="replace"))


def _ffprobe_frames(path: Path) -> list[dict[str, Any]]:
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found in PATH")
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time,pkt_duration_time,duration_time,key_frame",
        "-of", "json", str(path),
    ]
    info = json.loads(subprocess.check_output(cmd).decode("utf-8", errors="replace"))
    return info.get("frames", [])


def probe_video(source_path: str | Path, *, include_frames: bool = True) -> VideoMeta:
    src = Path(source_path).resolve()
    data = _ffprobe_json(src)
    streams = data.get("streams", [])
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    if not vstreams:
        raise ValueError(f"no video stream: {src}")
    v = vstreams[0]
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate"))
    time_base = v.get("time_base")
    width, height = int(v["width"]), int(v["height"])

    raw_frames = _ffprobe_frames(src)
    frames: list[FrameTime] = []
    fallback_used = False
    med_dt = 1.0 / fps if fps else None
    prev_t = None
    for idx, fr in enumerate(raw_frames):
        t_val = fr.get("best_effort_timestamp_time", fr.get("pts_time"))
        try:
            t = float(t_val)
        except (TypeError, ValueError):
            if med_dt is None:
                raise ValueError("no PTS and no fps available; cannot build timeline")
            t = idx * med_dt
            fallback_used = True
        # PTS must be monotonic; keep raw but clip tiny floating jitter.
        if prev_t is not None and t < prev_t - 1e-6:
            t = prev_t
            fallback_used = True
        frames.append(FrameTime(frame_index=idx, pts_sec=t, time_base=time_base))
        prev_t = t

    if frames:
        diffs = [b.pts_sec - a.pts_sec for a, b in zip(frames, frames[1:]) if b.pts_sec > a.pts_sec]
        if diffs:
            import statistics
            med = statistics.median(diffs)
            tol = max(0.002, med * 0.2)
            is_vfr = any(abs(d - med) > tol for d in diffs) if med > 0 else False
            if med_dt is None:
                med_dt = med
        else:
            is_vfr = False
        duration = frames[-1].pts_sec - frames[0].pts_sec + (med_dt or 0.0)
    else:
        is_vfr = False
        duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0.0)

    meta = VideoMeta(
        source_path=str(src),
        source_sha256=_sha256(src),
        width=width,
        height=height,
        fps_nominal=fps,
        time_base=time_base,
        duration_sec=round(float(duration), 6) if duration else None,
        frame_count=len(frames) if frames else (int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None),
        has_audio=astream is not None,
        audio_sample_rate=int(astream["sample_rate"]) if astream and str(astream.get("sample_rate", "")).isdigit() else None,
        rotation=_rotation(v),
        is_vfr=is_vfr,
        frames=frames if include_frames else [],
        metadata={
            "time_source": "fallback_fps" if fallback_used else "ffprobe_pts",
            "video_codec": v.get("codec_name"),
            "audio_codec": astream.get("codec_name") if astream else None,
            "audio_channels": int(astream.get("channels", 1)) if astream else None,
            "pts_frame_count": len(frames),
        },
    ).validate()
    return meta


def _rotation(stream: dict[str, Any]) -> int:
    try:
        for side in stream.get("side_data_list", []) or []:
            if "rotation" in side:
                return int(round(float(side["rotation"])))
    except Exception:
        pass
    try:
        return int(stream.get("tags", {}).get("rotate", 0))
    except Exception:
        return 0


def frame_times_at(meta: VideoMeta, frame_index: int) -> float:
    if not meta.frames:
        raise ValueError("VideoMeta has no frame PTS list; probe with include_frames=True")
    if frame_index < 0 or frame_index >= len(meta.frames):
        raise IndexError(frame_index)
    return float(meta.frames[frame_index].pts_sec)
