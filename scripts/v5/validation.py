"""Media + artifact + consistency validation for the V5 test deliverable."""
import json
import subprocess
import sys
from pathlib import Path

from .config import ROOT, load_all, out_dir, pub_dir


def _sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def run_validation(cfg=None, require_video=True):
    cfg = cfg or load_all()
    out = out_dir(cfg)
    checks = []

    def add(cid, name, ok, evidence, severity="critical", warn_only=False):
        checks.append({"id": cid, "name": name, "status": "pass" if ok else ("warn" if warn_only else "fail"),
                       "severity": severity, "evidence": evidence})

    required = ["raw_metrics.csv", "raw_fer_scores.csv", "face_quality.csv", "audio_features.csv",
                "baseline.json", "temporal_features.csv", "smile_events.json", "events.json",
                "interpretations.json", "timeline.json", "model_audit.md", "model_audit.json",
                "keyframes", "crops", "comparison", "curves"]
    missing = [x for x in required if not (out / x).exists()]
    add("files:required", "全部要求的原始/派生数据与证据目录存在", not missing, f"missing={missing}")

    timeline = json.loads((out / "timeline.json").read_text(encoding="utf-8")) if (out / "timeline.json").exists() else None
    events = json.loads((out / "events.json").read_text(encoding="utf-8")) if (out / "events.json").exists() else []
    consistency = json.loads((out / "consistency_checks.json").read_text(encoding="utf-8")) if (out / "consistency_checks.json").exists() else {"checks": []}
    checks.extend(consistency.get("checks", []))

    video = pub_dir(cfg) / cfg["rendering"]["video_name"]
    video_info = None
    if require_video:
        exist = video.is_file()
        add("video:exists", "测试成片存在", exist, f"path={video}; size={video.stat().st_size if exist else 0}")
    if video.is_file():
        pr = _sh(["ffprobe", "-v", "error", "-show_entries",
                  "format=duration,size,bit_rate,format_name:format_tags=title:stream=index,codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,duration,bit_rate,sample_rate,channels,channel_layout",
                  "-of", "json", str(video)])
        try:
            info = json.loads(pr.stdout)
        except Exception:
            info = {}
        video_info = info
        streams = info.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), {})
        au = next((s for s in streams if s.get("codec_type") == "audio"), {})
        fmt = info.get("format", {})
        add("video:container", "容器为 MP4", "mp4" in fmt.get("format_name", ""), fmt.get("format_name", ""))
        add("video:resolution", "画面为 1920×1080", v.get("width") == 1920 and v.get("height") == 1080, f"{v.get('width')}x{v.get('height')}")
        add("video:fps", "帧率为 30 fps", v.get("r_frame_rate") == "30/1", v.get("r_frame_rate", ""))
        add("video:codec", "视频为 H.264 / yuv420p", v.get("codec_name") == "h264" and v.get("pix_fmt") == "yuv420p", f"{v.get('codec_name')}/{v.get('pix_fmt')}")
        add("video:frames", "视频帧数与 timeline 一致", int(v.get("nb_frames", -1)) == int(timeline["total_frames"]) if timeline else False,
            f"video={v.get('nb_frames')}; timeline={timeline.get('total_frames') if timeline else None}")
        if timeline:
            add("video:duration", "视频时长与 timeline 一致（±0.05s）", abs(float(fmt.get("duration", 0)) - timeline["duration_s"]) <= 0.05,
                f"video={fmt.get('duration')}; timeline={timeline['duration_s']}")
        add("audio:exists", "包含 AAC 音轨", au.get("codec_name") == "aac", f"{au.get('codec_name')}/{au.get('channels')}ch/{au.get('sample_rate')}Hz")
        add("audio:duration", "音视频流等长（±0.05s）", abs(float(au.get("duration", 0)) - float(v.get("duration", 0))) <= 0.05,
            f"v={v.get('duration')}; a={au.get('duration')}")
        dv = _sh(["ffmpeg", "-hide_banner", "-v", "error", "-i", str(video), "-map", "0:v:0", "-f", "null", "-"])
        da = _sh(["ffmpeg", "-hide_banner", "-v", "error", "-i", str(video), "-map", "0:a:0", "-f", "null", "-"])
        add("video:decode", "整段视频完整解码", dv.returncode == 0, (dv.stderr or "ok")[-300:])
        add("audio:decode", "整段音频完整解码", da.returncode == 0, (da.stderr or "ok")[-300:])
        # faststart: moov before mdat
        raw = video.read_bytes()[:4096]
        add("video:faststart", "moov 前置（faststart）", raw.find(b"moov") >= 0 and (raw.find(b"mdat") < 0 or raw.find(b"moov") < raw.find(b"mdat")),
            f"moov={raw.find(b'moov')}; mdat={raw.find(b'mdat')}")
        add("video:size", "测试成片文件大小合理（>2MB）", video.stat().st_size > 2_000_000, f"{video.stat().st_size} bytes")
        # cross-check selected event frames are inside the output edit
        if timeline:
            ids = [b.get("event_id") for b in timeline["blocks"] if b.get("event_id")]
            ev_ids = {e["event_id"] for e in events}
            add("timeline:event_refs", "timeline 引用的事件均存在", all(x in ev_ids for x in ids if x not in ("closing",)), f"timeline_event_ids={sorted(set(ids))}")
    # audio features row count
    if (out / "audio_features.csv").exists():
        import csv
        with open(out / "audio_features.csv", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        add("audio:features_rows", "audio_features.csv 每个 30fps 帧一行", len(rows) - 1 == 2700, f"rows={len(rows) - 1}")
    summary = {"pass": sum(1 for x in checks if x["status"] == "pass"), "warn": sum(1 for x in checks if x["status"] == "warn"),
               "fail": sum(1 for x in checks if x["status"] == "fail")}
    report = {"run_id": cfg["analysis"]["run_id"], "target": cfg["analysis"]["target"],
              "video": video_info, "checks": checks, "summary": summary,
              "note": "FER is auxiliary; action metrics are model coefficients ×100, not emotion probabilities; editorial labels are not calibrated classifiers."}
    (out / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_validation()
    print(json.dumps(rep["summary"], ensure_ascii=False))
    for c in rep["checks"]:
        if c["status"] != "pass":
            print(c["status"], c["id"], c["evidence"])
    sys.exit(0 if rep["summary"]["fail"] == 0 else 1)

