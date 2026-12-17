# 黄婷婷 V5 验收与运行说明

## 交付

- **成片**：`publish/V5_Huang/黄婷婷_表情细读_V5.mp4` — 2867 帧 / 95.5667 s / 1920×1080 / 30 fps / H.264 High yuv420p / AAC 48k 立体声 / faststart / 32.93 MB。
- **运行目录**：`output/V5_Huang/20261217_0805_huang/`。
- **代码/配置**：`scripts/v5_huang/`、`configs/v5_huang/`；测试 `tests/v5_huang/test_core.py`。
- **文档**：`HUANG_V5.md`（总览）、`model_audit_huang.md/json`、`docs/v5_huang/METHODOLOGY_HUANG.md`、本文件。
- **旧 V3**（95.57 s / 手机版 / 封面 / 文案 / 逐帧表）与旧 V2、旧 Li 数据未改动。

## 运行

```powershell
# 分析（2122 帧基线/时序/双笑拆分/事件/时间线/证据/一致性）
.venv/Scripts/python -m scripts.v5_huang.pipeline analyze

# 独立审计 / 音频（可选；输出已存在时 pipeline 会跳过）
.venv/Scripts/python -m scripts.v5_huang.model_audit
.venv/Scripts/python -m scripts.v5_huang.audio_analysis

# 渲染 2867 帧（约 2–3 分钟）与校验
.venv/Scripts/python -m scripts.v5_huang.pipeline render
.venv/Scripts/python -m scripts.v5_huang.pipeline validate
.venv/Scripts/python -m unittest tests.v5_huang.test_core -v

# 单帧预览
.venv/Scripts/python -m scripts.v5_huang.renderer --preview 41.8 66.1 73.0
```

需要本机旧素材：`output/20261216_094929_42985851554-1-192/{source.mp4,metrics.csv,xyz.bin,meta.json}`、`publish/V3/逐帧表情分布.csv`、`publish/V3/黄婷婷_表情细读_V3.mp4`、`publish/V3/原声字幕.srt`。大素材未进 Git；V5 输出/成片已在仓库。

## 校验结果

- `validation_report.json`：**36/36 通过（0 warn / 0 fail）**
  - 文件存在（raw/派生/审计/证据目录）
  - 一致性 21 项
  - 媒体 15 项：2867 帧、95.5667 s、1920×1080、30fps、H.264/yuv420p、AAC 立体声 48k、音视频等长、完整解码、faststart、文件大小
- `consistency_checks.json`：21/21
- `tests/v5_huang/test_core.py`：8/8
- 模型审计：11 帧独立重算，raw happy/disgust 与缓存差 **0.0000pp**；`fer.onnx` 截断前缀；质量统计与 V3 验收一致（成片 464 行未入镜/他人、418 行低质量、6 行目标内缺测）。

## 关键读数

- 对/也不是：raw smile **0.956 → 0.290 → 0.915**，峰间隔 **23 帧 / 0.767 s**；FER 参考 99.92 → 99.95 → 100（几乎不动）。
- 不联系了：raw eyeBlink **0.70–0.82** 共 **9 帧**（1204–1212），EAR 0.016–0.060，嘴角≈0；FER 参考中性 99.64%（`fer_conflict`）。
- 两次闭眼：921（对）eyeBlink 0.717、EAR 0.041、嘴角 0.950；1204（不联系了）0.793、0.027、0.000。
- FER 负例：1158 厌恶 61.44% / 1454 60.07%，但两帧 smile 0、browDown/press 低、语境是旧关系/决定；不支撑“厌恶”主标签。
- 低质量：697 帧 raw smile 0.657，但 facePx 40.2 / yaw −53.3° / qok=False；不入 smile 事件与主证据。
- 2 dB 修正：V3 音轨分段 RMS −15.37 vs −16.59 dBFS → 约 1.2 dB；卡片已改。

## 已知问题

- 原片音轨含现场音乐，VAD 活动 98.5%，只有 2 个 ≥0.133 s 停顿；停顿检测不可靠；F0 混合说话人。
- 手势/视线来自旧 V3 人工读片，V5 未自动跟踪；`cheekSquint/noseSneer` 为地板值。
- 无 ASR/声纹；对话对齐 46 条来自 V3 字幕，film→source 取首帧近似。
- 95.57 s 叙事仍是 V3 的 71 短句/28 长卡；V5 只替换数据层、改两张 FER 主位卡和数字，不是逐字重写 28 张。其余“凝重/为难/低落/思索”等仍是编辑读解，不是模型输出。
- 未安装/测试新 AU 模型；不声称比 FER 更准。
- V3 卡“两次眨眼峰值隔 0.23 秒”（约 20.03–20.30 s）经 raw blink 峰 602/609 核对为 7 帧=0.233 s，保留。

## 后续

- 若要逐卡重写 28 张 V5 文案：先对每张卡做“动作/声音/语境/替代解释”证据表，再替换；不要只换左栏。
- 若要新 AU/FACS：先处理许可/权重，再做本片人工标注基准；不要拿未测模型做“更准”宣传。
- 若要手机版：可从 1920×1080 成片重编码 Constrained Baseline 720p（本轮未做，旧 V3 手机版仍在）。

