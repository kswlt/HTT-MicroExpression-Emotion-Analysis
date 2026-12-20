"""Consistency + media validation for the Huang V5 short."""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from .config import ROOT, out_dir, pub_dir


def _res(cid, name, ok, evidence, severity="critical", related=None, warn_only=False):
    return {"id": cid, "name": name, "status": "pass" if ok else ("warn" if warn_only else "fail"),
            "severity": severity, "related_event": related, "evidence": evidence}


def run_consistency(cfg, data, timeline, events, smiles, baseline):
    checks = []
    A = data.a
    by = {e["event_id"]: e for e in events}
    cards = {(c["kind"], c["src"]): c for c in timeline["cards"]}
    beats = timeline["beats"]
    frames = timeline["frames"]
    # timeline integrity
    checks.append(_res("timeline:count", "成片 2867 帧 / 95.5667 秒", len(frames) == 2867 and abs(timeline["duration_s"] - 95.566667) < 1e-4, f"frames={len(frames)}; dur={timeline['duration_s']}"))
    checks.append(_res("timeline:maps", "成片帧全部映射到原片 0–2121，且五段回放保持倍数", all(0 <= f["source"] < 2122 for f in frames) and len([c for c in timeline["cuts"] if c[2] > 1]) == 5,
                       f"replay cuts={[c for c in timeline['cuts'] if c[2] > 1]}"))
    checks.append(_res("timeline:beats", "71 个短句节点、28 张长卡、从 0 开始", len(beats) == 71 and len(timeline["cards"]) == 28 and beats[0]["n"] == 0 and timeline["cards"][0]["n"] == 0,
                       f"beats={len(beats)}; cards={len(timeline['cards'])}; first={beats[0]['n']}"))
    checks.append(_res("timeline:cards", "卡片不重叠且每张至少 2.0 秒", all(b["n"] - a["n"] >= 60 for a, b in zip(timeline["cards"], timeline["cards"][1:])),
                       f"min card gap={min(b['n'] - a['n'] for a, b in zip(timeline['cards'], timeline['cards'][1:]))} frames"))
    # H03 two smiles: peaks/trough/gap and card copy
    c = by["H03_two_smiles"]
    gap = c["measurements"]["gap_frames"]
    cards_923 = cards[(5, 923)]
    txt923 = cards_923["l1"] + " " + cards_923["l2"]
    ok = gap == 23 and abs(A["smile"][923] - 0.956) < .002 and abs(A["smile"][940] - 0.290) < .003 and abs(A["smile"][946] - 0.915) < .002
    ok = ok and all(x in txt923 for x in ("0.956", "0.290", "0.915", "23 帧"))
    checks.append(_res("copy:two_smiles", "对/也不是的峰、谷、23 帧与卡片数值一致", ok, f"smile 923/940/946={A['smile'][923]:.4f}/{A['smile'][940]:.4f}/{A['smile'][946]:.4f}; card={txt923}"))
    checks.append(_res("fer:two_smiles_not_primary", "两张卡片与数据把 FER 当参考，保留“对/也不是”的动作差", "FER 参考" in cards_923["headline"] and "动作" in by["H03_two_smiles"]["context"] and "动作" in cards[(3,1211)]["l1"] or "动作上" in cards[(3,1211)]["l1"], f"923 headline={cards_923['headline']}"))
    # H04 raw near-closed 9 frames, FER neutral, card
    close = list(range(1204, 1213))
    ok = all(A["blink"][f] >= 0.69 for f in close) and all(A["blink"][f] < 0.50 for f in (1203, 1213)) and all(A["smile"][f] < 0.001 for f in close)
    checks.append(_res("measure:long_close_9", "1204–1212 共 9 帧 raw eyeBlink≈0.70–0.82，嘴角≈0", ok, f"blink min={min(A['blink'][f] for f in close):.4f}; max={max(A['blink'][f] for f in close):.4f}; smile max={max(A['smile'][f] for f in close):.5f}"))
    checks.append(_res("fer:neutral_vs_editorial", "FER 中性 99.64% 与“紧绷/为难”读感不同，事件保留 fer_conflict", by["H04_long_close"]["fer_conflict"] and abs(by["H04_long_close"]["measurements"]["fer_neutral_at_start_pct"] - 99.64) < .1,
                       f"fer_neutral={by['H04_long_close']['measurements']['fer_neutral_at_start_pct']}"))
    cards_1211 = cards[(3, 1211)]
    checks.append(_res("copy:neutral_ref", "1211 卡片明确 FER 参考中性，动作上闭眼、嘴角平", "FER 参考" in cards_1211["headline"] and "中性" in cards_1211["l1"] and "闭眼" in cards_1211["l1"], cards_1211["headline"]))
    # H05 compare exact frames
    c5 = by["H05_compare_closes"]["measurements"]
    ok = abs(c5["left_921"]["smile"] - A["smile"][921]) < 1e-4 and abs(c5["right_1204"]["smile"] - A["smile"][1204]) < 1e-4 and abs(c5["left_921"]["blink"] - A["blink"][921]) < 1e-4 and abs(c5["right_1204"]["blink"] - A["blink"][1204]) < 1e-4
    checks.append(_res("split:closes", "H05 左右分屏精确对应 921/1204 帧", ok, f"{c5}"))
    # H01/H02 FER conflict & labels
    checks.append(_res("label:H01", "H01 明显笑意有 0.956 峰值", "明显笑意" in by["H01_dui_smile"]["candidate_label"] and by["H01_dui_smile"]["measurements"]["smile_peak"] >= .9, f"{by['H01_dui_smile']['candidate_label']} / {by['H01_dui_smile']['measurements']['smile_peak']}"))
    checks.append(_res("label:H02", "H02 明显笑意有 0.915 峰值", "明显笑意" in by["H02_yeshi_smile"]["candidate_label"] and by["H02_yeshi_smile"]["measurements"]["smile_peak"] >= .9, f"{by['H02_yeshi_smile']['candidate_label']} / {by['H02_yeshi_smile']['measurements']['smile_peak']}"))
    # H09 FER outlier: qok frames, disgust high, flagged
    m9 = by["H09_fer_disgust"]["measurements"]
    ok = data.qok[1158] and data.qok[1454] and m9["frame_1158"]["fer_disgust_pct"] > 60 and m9["frame_1454"]["fer_disgust_pct"] > 60 and by["H09_fer_disgust"]["fer_conflict"]
    checks.append(_res("fer:disgust_outlier", "1158/1454 高厌恶 FER 是 qok 帧，但被标为负例/冲突", ok, f"{m9['frame_1158']['fer_disgust_pct']} / {m9['frame_1454']['fer_disgust_pct']}"))
    # H10 lowq gate
    checks.append(_res("quality:paper_smile", "697 帧 raw smile 0.657 但 qok=False，不进入主证据", (not data.qok[697]) and any(s["start"] > 697 for s in smiles), f"qok={bool(data.qok[697])}; facePx={data.face_px[697]:.1f}"))
    # 2 dB correction
    t1491 = cards[(0, 1491)]["l1"]
    checks.append(_res("copy:2db_corrected", "1491 卡片不再写约 2 分贝，改为按 V3 音轨重测约 1.2 dB", "1.2 dB" in t1491 and "2 分贝" not in t1491 and "2分贝" not in t1491, t1491))
    # replays are derived / no new events
    derived = set(by["H03_two_smiles"].get("derived_from", [])) | set(by["H05_compare_closes"].get("derived_from", []))
    checks.append(_res("replay:derived", "回放/并排为派生对照，不是新事件", derived == {"H01_dui_smile", "H02_yeshi_smile", "H04_long_close"}, f"derived={sorted(derived)}"))
    # no cross-shot smoothing (recompute first frame of each run)
    from scipy.signal import savgol_filter
    from .temporal import smooth_signals
    sig = smooth_signals(data, cfg)["smile"]
    viol = 0
    for b in range(1, data.n):
        if data.shot[b] != data.shot[b - 1] and data.valid[b] and data.valid[b - 1]:
            run = []; j = b
            while j < data.n and data.valid[j] and data.shot[j] == data.shot[b]:
                run.append(j); j += 1
            raw = np.array([A["smile"][k] for k in run], dtype=float)
            exp = savgol_filter(raw, 9, 2, mode="interp")[0] if len(raw) >= 9 else raw[0]
            exp = float(np.clip(exp, 0, 1))
            if abs(float(sig[b]) - exp) > 1e-6:
                viol += 1
    checks.append(_res("temporal:no_cross_shot", "同镜头平滑不跨镜（逐切点重算）", viol == 0, f"violations={viol}"))
    # off-camera / low quality accounting
    off_film = sum(1 for f in frames if data.off_camera[f["source"]])
    low_film = sum(1 for f in frames if data.lowq[f["source"]])
    checks.append(_res("quality:film_rows", "成片仅语境/低质量行如实计数（不插值）", off_film > 0 and low_film > 0, f"off_camera rows={off_film}; lowq rows={low_film}; source valid={int(data.valid.sum())}; qok={int(data.qok.sum())}", warn_only=False))
    # card FER primary phrases removed
    bad = [c["headline"] for c in timeline["cards"] if "喜悦分没动" in c["headline"] or "模型给了中性高分" in (c["l1"] + c["l2"])]
    checks.append(_res("copy:no_old_fer_primary", "旧版两张 FER 主位文案已替换", not bad, f"bad={bad}"))
    # film cards from V3 narrative retained
    checks.append(_res("copy:narrative_retained", "V3 已验收的 71 短句 / 28 长卡叙事保留（两张 FER 主位卡改写）", len(beats) == 71 and len(timeline["cards"]) == 28 and cards[(0, 1491)]["headline"].startswith("先说“没法儿”"), f"28 cards; 71 beats"))
    # conclusion boundary
    checks.append(_res("boundary:no_private_claim", "不推断真实开心/恋爱/说谎；局限保留", any("不能当" in x or "不是" in x for x in by["H01_dui_smile"]["limitations"]) and any("开心程度" in x for x in by["H01_dui_smile"]["alternative_explanations"]), "H01 limitations retained"))
    out = {"passed": sum(1 for x in checks if x["status"] == "pass"), "warn": sum(1 for x in checks if x["status"] == "warn"), "failed": sum(1 for x in checks if x["status"] == "fail"), "checks": checks}
    (out_dir(cfg) / "consistency_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def _sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def run_validation(cfg, require_video=True):
    out = out_dir(cfg)
    checks = []
    def add(cid, name, ok, evidence, severity="critical", warn_only=False):
        checks.append({"id": cid, "name": name, "status": "pass" if ok else ("warn" if warn_only else "fail"), "severity": severity, "evidence": evidence})
    required = ["raw_metrics.csv", "raw_fer_scores.csv", "face_quality.csv", "audio_features.csv", "audio_summary.json", "dialogue_alignment.json",
                "baseline.json", "temporal_features.csv", "smile_events.json", "events.json", "interpretations.json", "event_ranking.json",
                "timeline.json", "model_audit_huang.md", "model_audit_huang.json", "keyframes", "crops", "comparison", "curves"]
    missing = [x for x in required if not (out / x).exists()]
    add("files:required", "全部要求的原始/派生数据、审计与证据目录存在", not missing, f"missing={missing}")
    consistency = json.loads((out / "consistency_checks.json").read_text(encoding="utf-8")) if (out / "consistency_checks.json").exists() else {"checks": []}
    checks.extend(consistency.get("checks", []))
    tl = json.loads((out / "timeline.json").read_text(encoding="utf-8"))
    video = pub_dir(cfg) / cfg["rendering"]["video_name"]
    info = {}
    if require_video:
        add("video:exists", "成片存在", video.is_file(), f"{video}; bytes={video.stat().st_size if video.exists() else 0}")
    if video.is_file():
        pr = _sh(["ffprobe", "-v", "error", "-show_entries", "format=duration,size,bit_rate,format_name:format_tags=title:stream=index,codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_frames,duration,bit_rate,sample_rate,channels", "-of", "json", str(video)])
        try:
            info = json.loads(pr.stdout)
        except Exception:
            info = {}
        ss = info.get("streams", []); v = next((s for s in ss if s.get("codec_type") == "video"), {}); au = next((s for s in ss if s.get("codec_type") == "audio"), {}); fm = info.get("format", {})
        add("video:container", "MP4 容器", "mp4" in fm.get("format_name", ""), fm.get("format_name", ""))
        add("video:resolution", "1920×1080", v.get("width") == 1920 and v.get("height") == 1080, f"{v.get('width')}x{v.get('height')}")
        add("video:fps", "30 fps", v.get("r_frame_rate") == "30/1", v.get("r_frame_rate", ""))
        add("video:codec", "H.264 / yuv420p", v.get("codec_name") == "h264" and v.get("pix_fmt") == "yuv420p", f"{v.get('codec_name')}/{v.get('pix_fmt')}")
        add("video:frames", "2867 帧，与 timeline 一致", int(v.get("nb_frames", -1)) == tl["total_frames"], f"{v.get('nb_frames')} vs {tl['total_frames']}")
        add("video:duration", "95.5667 秒（±0.05）", abs(float(fm.get("duration", 0)) - tl["duration_s"]) <= .05, f"{fm.get('duration')} vs {tl['duration_s']}")
        add("audio:codec", "AAC 立体声 48k", au.get("codec_name") == "aac" and au.get("channels") == 2 and au.get("sample_rate") == "48000", f"{au.get('codec_name')}/{au.get('channels')}ch/{au.get('sample_rate')}")
        add("audio:duration", "音视频等长（±0.05）", abs(float(au.get("duration", 0)) - float(v.get("duration", 0))) <= .05, f"v={v.get('duration')}; a={au.get('duration')}")
        dv = _sh(["ffmpeg", "-hide_banner", "-v", "error", "-i", str(video), "-map", "0:v:0", "-f", "null", "-"])
        da = _sh(["ffmpeg", "-hide_banner", "-v", "error", "-i", str(video), "-map", "0:a:0", "-f", "null", "-"])
        add("video:decode", "整段视频完整解码", dv.returncode == 0, (dv.stderr or "ok")[-300:])
        add("audio:decode", "整段音频完整解码", da.returncode == 0, (da.stderr or "ok")[-300:])
        raw = video.read_bytes()[:4096]
        add("video:faststart", "moov 前置", raw.find(b"moov") >= 0 and (raw.find(b"mdat") < 0 or raw.find(b"moov") < raw.find(b"mdat")), f"moov={raw.find(b'moov')}; mdat={raw.find(b'mdat')}")
        add("video:size", "文件大小 > 10MB", video.stat().st_size > 10_000_000, f"{video.stat().st_size}")
    if (out / "audio_features.csv").exists():
        with open(out / "audio_features.csv", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        add("audio:features_rows", "audio_features.csv 2122 行 × 30fps", len(rows) - 1 == 2122, f"rows={len(rows) - 1}")
    summary = {"pass": sum(1 for x in checks if x["status"] == "pass"), "warn": sum(1 for x in checks if x["status"] == "warn"), "fail": sum(1 for x in checks if x["status"] == "fail")}
    report = {"target": "黄婷婷", "run_id": cfg["analysis"]["run_id"], "video": info if video.is_file() else None, "checks": checks, "summary": summary,
              "note": "V5 Huang: action-first left panel; FER auxiliary; editorial readings retained from V3 with two FER-primary cards rewritten; audio is the accepted V3 mix; source audio analysis is activity-only."}
    (out / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    from .config import load_all
    r = run_validation(load_all())
    print(r["summary"])
