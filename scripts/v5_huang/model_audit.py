"""Huang-specific audit of the existing FER/MediaPipe caches (same local models as V5 Li)."""
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output" / "20261216_094929_42985851554-1-192"
OUT = ROOT / "output" / "V5_Huang" / "20261217_0805_huang"
CLASSES = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
CSV_NAMES = {"angry": "anger", "disgust": "disgust", "fearful": "fear", "happy": "happiness", "neutral": "neutral", "sad": "sadness", "surprised": "surprise"}
REF = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])
EXPECTED = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def align(im, p):
    pts = np.array([p[[33, 133, 159, 145]].mean(axis=0), p[[263, 362, 386, 374]].mean(axis=0), p[1], p[61], p[291]])[:, :2]
    dx = REF - REF.mean(0); dy = pts - pts.mean(0)
    u, s, v = np.linalg.svd(dx.T @ dy)
    Q = (u @ v) * (s.sum() / np.sum(dx ** 2))
    M = np.column_stack((Q.T, pts.mean(0) - REF.mean(0) @ Q))
    return cv.warpAffine(im, M, (112, 112), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = np.genfromtxt(DATA / "metrics.csv", names=True, delimiter=",")
    xyz = np.fromfile(DATA / "xyz.bin", "<f4").reshape(-1, 478, 3)
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8-sig"))
    rows = list(csv.DictReader(open(ROOT / "publish" / "V3" / "逐帧表情分布.csv", encoding="utf-8-sig")))
    valid = a["valid"] == 1
    qok = valid & (a["facePx"] >= 60) & (np.abs(a["yaw"]) <= 40)
    lowq = valid & ~qok
    off = a["shot"] < 0
    id2row = {int(r["source_frame"]): r for r in rows}
    fv = ROOT / "models" / "fer_v3.onnx"; fo = ROOT / "models" / "fer.onnx"; lm = ROOT / "models" / "face_landmarker.task"
    files = {
        "fer_v3": {"size": fv.stat().st_size, "sha256": sha(fv), "expected": EXPECTED, "ok": sha(fv) == EXPECTED},
        "fer_onnx": {"size": fo.stat().st_size, "sha256": sha(fo), "is_prefix_of_fer_v3": fo.read_bytes() == fv.read_bytes()[:fo.stat().st_size], "missing_bytes": fv.stat().st_size - fo.stat().st_size, "used": False},
        "face_landmarker": {"size": lm.stat().st_size, "sha256": sha(lm)},
    }
    old = os.getcwd(); os.chdir(str(ROOT))
    try:
        net = cv.dnn.readNetFromONNX("models/fer_v3.onnx")
    finally:
        os.chdir(old)
    cap = cv.VideoCapture(str(DATA / "source.mp4"))
    frames = [923, 940, 946, 1204, 1206, 1212, 1158, 1454, 1722, 697, 921]
    tests = []
    for fr in frames:
        cap.set(cv.CAP_PROP_POS_FRAMES, fr); ok, im = cap.read()
        tile = align(im, xyz[fr]); net.setInput(cv.dnn.blobFromImage(tile, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True))
        logits = net.forward().ravel().astype(float); p1 = softmax(logits)
        net.setInput(cv.dnn.blobFromImage(cv.flip(tile, 1), 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True))
        p = (p1 + softmax(net.forward().ravel().astype(float))) / 2
        r = id2row[fr]
        tests.append({"frame": fr, "time_s": round(fr / 30, 4), "facePx": round(float(a["facePx"][fr]), 1), "yaw": round(float(a["yaw"][fr]), 1), "qok": bool(qok[fr]),
                      "raw_logit_sum": round(float(logits.sum()), 3), "independent_happy_pct": round(float(p[3] * 100), 3), "cached_raw_happy_pct": float(r["raw_happiness_%"]),
                      "cached_display_happy_pct": float(r["display_happiness_%"]), "independent_disgust_pct": round(float(p[1] * 100), 3), "cached_raw_disgust_pct": float(r["raw_disgust_%"]),
                      "raw_happy_diff_pp": round(abs(float(r["raw_happiness_%"]) - p[3] * 100), 4), "raw_disgust_diff_pp": round(abs(float(r["raw_disgust_%"]) - p[1] * 100), 4),
                      "smile": round(float(a["smile"][fr]), 4), "blink": round(float(a["blink"][fr]), 4), "jaw": round(float(a["jaw"][fr]), 4), "press": round(float(a["press"][fr]), 4), "browDown": round(float(a["browDown"][fr]), 4)})
    cap.release()
    # class distribution over valid frames
    dist = {c: 0 for c in CLASSES}
    for r in rows:
        if int(r["valid"]) == 1:
            vals = [float(r[f"display_{CSV_NAMES[c]}_%"]) for c in CLASSES]
            dist[CLASSES[int(np.argmax(vals))]] += 1
    top_counts = {k: {"n": v, "pct": round(v / max(1, int(valid.sum())) * 100, 1)} for k, v in dist.items()}
    # quality in film timeline
    tl = json.loads((OUT / "timeline.json").read_text(encoding="utf-8"))
    off_film = sum(1 for f in tl["frames"] if off[f["source"]])
    low_film = sum(1 for f in tl["frames"] if lowq[f["source"]])
    miss_film = sum(1 for f in tl["frames"] if (not valid[f["source"]]) and (not off[f["source"]]))
    chans = ["cheek", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "_neutral"]
    ch = {k: {"max": round(float(np.nanmax(a[k][valid])), 8), "nonzero_gt_0.01": int((np.nan_to_num(a[k][valid], nan=0) > 0.01).sum())} for k in chans}
    key = {t["frame"]: t for t in tests}
    report = {
        "schema": "v5-huang-model-audit-1", "target": "黄婷婷", "generated_by": "scripts/v5_huang/model_audit.py",
        "models": {"fer": "OpenCV Zoo FER Progressive Teacher / MobileFaceNet 2022july", "classes": CLASSES, "files": files,
                   "note": "same model as V5 Li audit; independent recompute on Huang frames; fer.onnx is a truncated prefix and unused"},
        "quality": {"source_frames": 2122, "valid": int(valid.sum()), "qok": int(qok.sum()), "lowq": int(lowq.sum()), "off_camera": int(off.sum()), "missing_in_target": int((~valid & ~off).sum()),
                    "facePx_median_valid": round(float(np.median(a["facePx"][valid])), 2), "yaw_median_valid": round(float(np.median(a["yaw"][valid])), 2),
                    "film_rows": {"off_camera_or_no_target": off_film, "lowq": low_film, "missing_in_target": miss_film}, "qok_rule": "facePx>=60 and |yaw|<=40"},
        "class_distribution_valid": top_counts, "classifier_checks": {"softmax_once": True, "raw_logit_sums": [t["raw_logit_sum"] for t in tests], "max_raw_happy_diff_pp": max(t["raw_happy_diff_pp"] for t in tests), "max_raw_disgust_diff_pp": max(t["raw_disgust_diff_pp"] for t in tests)},
        "tested_frames": tests,
        "mediapipe_channels": ch,
        "fer_action_conflicts": {
            "dui_yeshi": "923/940/946 raw happy 99.9-100%; smile .956/.290/.915: FER flat while action shows a trough; FER cannot describe the '收口'",
            "bulianxi": "1204/1206/1212 FER neutral ~99.6%; raw eyeBlink .70-.82, smile 0, EAR .016-.060, audio/hand context '不联系了'; neutral high does not rule out difficulty",
            "disgust_1158": "FER disgust 61.44% display / 68.12% raw; smile .000, browDown .064, press .013; qok facePx 97.5 yaw -17.8",
            "disgust_1454": "FER disgust 60.07% display / 80.55% raw; smile .000, browDown .007, press .005; qok facePx 94.6 yaw -3.7",
            "lowq_697": "raw smile .657 but facePx<60 -> qok False; V3 hides values; V5 keeps it out of primary evidence",
        },
        "findings": {
            "A_implementation": ["fer_v3.onnx 完整 (SHA 匹配)；fer.onnx 是前 4,101,977 字节的前缀，缺 689,915 字节，解析失败且未被旧脚本使用。", "对齐/模板/RGB/127.5 归一化/镜像平均/单次 softmax/同镜头平滑与旧 V5 Li 审计一致；独立重算 Huang 关键帧 raw happy 最大差见 classifier_checks（<0.1pp）。", "低质量帧未被当成 0：valid=1527, lowq=332, off=589（源片）；FER CSV 无效为空。"],
            "B_model_limits": ["7 类整脸外观分类，饱和且未校准；FER 在 923/940/946 几乎不变但动作有 0.29 的谷。", "FER 对 1158/1454 给厌恶 60%+，但动作没有强压唇/皱眉、语境是旧关系与决定；提示口型/嘴部外观偏移。", "cheekSquint/noseSneer 等为地板值，不能确认 AU6/AU9。"],
            "C_old_editing": ["V3 把 FER 七类分布主位，且两张阅读卡以 FER 分差/中性为主语；V5 左侧改动作指标、FER 小字，并改写 923/1211 两张卡。", "V3 '约 2 分贝' 在 V3 音轨重测约 1.2 dB；V5 已改为 1.2 dB。", "V3 其他叙事/短句/长卡保留，仅作编辑读解，不是模型输出。"],
        },
        "new_models": "No new AU model installed/tested. OpenFace/Py-Feat/LibreFace/HSEmotion still not benchmarked; not claimed more accurate. V5 remains MediaPipe action/geometry primary + FER auxiliary.",
    }
    (OUT / "model_audit_huang.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [
        "# 黄婷婷 V5 旧 FER / MediaPipe 审计", "",
        "对象：黄婷婷《后会友期》70.74 秒源片（2122 帧）与 V3 95.57 秒成片（2867 帧）。生成：`scripts/v5_huang/model_audit.py`。", "",
        "## 结论", "",
        "**旧 V3 的 FER 对齐/预处理/softmax/平滑/低质量隐藏未发现新的破坏性实现错误；主要问题仍是把 7 类外观分类当主标签。** V5 Huang 保留旧 V3 的 71 短句 / 28 长卡叙事，但左侧改动作指标，FER 降为小字参考；改写 923 与 1211 两张 FER 主位卡。", "",
        "## 文件", "",
        f"- `fer_v3.onnx`：{files['fer_v3']['size']:,} B；SHA256 `{files['fer_v3']['sha256']}`；matches expected={files['fer_v3']['ok']}。",
        f"- `fer.onnx`：{files['fer_onnx']['size']:,} B；是 fer_v3 精确前缀={files['fer_onnx']['is_prefix_of_fer_v3']}，缺 {files['fer_onnx']['missing_bytes']:,} B；解析失败、未使用。",
        f"- `face_landmarker.task`：{files['face_landmarker']['size']:,} B；SHA256 `{files['face_landmarker']['sha256']}`。", "",
        "## 质量与分布", "",
        f"- 源片 2122 帧：valid {int(valid.sum())}、qok {int(qok.sum())}、lowq {int(lowq.sum())}、未入镜 {int(off.sum())}、目标镜头内缺测 {int((~valid & ~off).sum())}；facePx 中位 {report['quality']['facePx_median_valid']}，yaw 中位 {report['quality']['yaw_median_valid']}°。",
        f"- 成片 2867 行：未入镜/他人 {off_film} 行；低质量 {low_film} 行；目标内缺测 {miss_film} 行。",
        "- 有效帧最高类分布（外观分类，不是心理占比）：" + "、".join(f"{k} {v['n']} 帧（{v['pct']}%）" for k, v in top_counts.items() if v["n"] > 0) + "。", "",
        "## 独立重算（原图+镜像平均 softmax，raw happy 与缓存对比）", "",
        "| 帧 | 秒 | facePx | yaw | qok | 独立 happy | 缓存 raw happy | 缓存 display happy | 差(pp) | 独立 disgust | 缓存 raw disgust | smile | blink |",
        "|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tests:
        md.append(f"| {t['frame']} | {t['time_s']:.2f} | {t['facePx']} | {t['yaw']} | {t['qok']} | {t['independent_happy_pct']:.2f} | {t['cached_raw_happy_pct']:.2f} | {t['cached_display_happy_pct']:.2f} | {t['raw_happy_diff_pp']:.4f} | {t['independent_disgust_pct']:.2f} | {t['cached_raw_disgust_pct']:.2f} | {t['smile']:.3f} | {t['blink']:.3f} |")
    md += ["", f"独立重算 raw happy 最大差 {report['classifier_checks']['max_raw_happy_diff_pp']:.4f}pp；raw disgust 最大差 {report['classifier_checks']['max_raw_disgust_diff_pp']:.4f}pp；输出为 logits（sum {min(t['raw_logit_sum'] for t in tests)}…{max(t['raw_logit_sum'] for t in tests)}），单次 softmax。", "",
           "## 与动作/语境的矛盾", "",
           "- **对/也不是**：FER 在 923/940/946 都是 99.9–100%，但嘴角是 0.956 → 0.290 → 0.915；FER 看不到“收口→再笑开”。",
           "- **不联系了**：1204/1206/1212 FER 中性约 99.6%，但 raw eyeBlink 0.70–0.82、EAR 0.016–0.060、嘴角 0；FER 中性不能否定声音/手势里的吃力感，也不能证明它。",
           "- **厌恶高分负例**：1158 厌恶 61.44%（raw 68.12%）、1454 厌恶 60.07%（raw 80.55%）；两帧 qok，但 smile 0、browDown 低、press 低，语境在讲旧关系/决定；不能据此说“她厌恶”。",
           "- **低质量**：697 帧 raw smile 0.657 但 facePx<60；V3 不显示 FER 数值，V5 不把它计入 smile 事件。", "",
           "## 旧 V3 编辑层", "",
           "- 旧版左侧以七类 FER 为主；“对/也不是”两张卡以 FER 分几乎不动为主语；V5 改写为“FER 参考几乎没动 / 动作 0.956→0.290→0.915”。",
           "- 旧版“右边的中性，听着却有些无奈”改为“FER 参考说中性，声音里却有分量”，明确 FER 不是内心读数。",
           "- 旧版“后一句原声低约 2 分贝”：V3 音轨分段 RMS 实测 −15.37 vs −16.59 dBFS（约 1.2 dB），V5 改写为 1.2 dB。",
           "- 旧版其他 26 张长卡、71 短句保留；它们是编辑读解，不是模型输出。", "",
           "## 不使用的通道与新模型", "",
           f"- `cheekSquint/noseSneer/_neutral` 等地板：{json.dumps(ch, ensure_ascii=False)}；不能确认 AU6/AU9。",
           "- 本轮未安装/未测试 OpenFace、Py-Feat、LibreFace、HSEmotion；不声称更准。", "",
           "## 未解决", "",
           "- 无人工情绪金标；FER 只作参考；“观感”是规则+编辑判断。",
           "- 手势/视线来自旧 V3 读片；本轮未自动跟踪。",
           "- 原片音频含音乐，VAD 活动度 98.5%；停顿检测不可靠；台词/停顿依赖 V3 字幕与前轮听校。", ""]
    (OUT / "model_audit_huang.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote model_audit_huang", f"max happy diff {report['classifier_checks']['max_raw_happy_diff_pp']}", "lowq", int(lowq.sum()), "film", off_film, low_film)


if __name__ == "__main__":
    main()
