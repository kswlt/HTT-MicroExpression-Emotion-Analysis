# V5 验收与运行说明

## 1. 本轮交付

- **测试成片**：`publish/V5/preview/李艺彤_微表情分析_V5测试版_排版修正.mp4`（619 帧，20.633 s，1920×1080，30fps，H.264 High + AAC 48k 立体声，faststart；动作条起点 x=186，标签列不再被条填充遮挡）
- **运行目录**：`output/V5/20261217_0450_li_core/`
- **代码**：`scripts/v5/`；**配置**：`configs/v5/`；**测试**：`tests/v5/`
- **文档**：`docs/v5/V5_INITIAL_AUDIT.md`、`methodology.md`、`model_audit.md`、`CHANGELOG_V5.md`、`ACCEPTANCE_V5.md`、`requirements-v5.txt`
- **旧项目/旧成片**：保留，未覆盖。

## 2. 启动 / 运行命令（项目根目录）

```powershell
# 仅分析（缺 audio/model audit 时会先运行对应本地模块）
.venv/Scripts/python -m scripts.v5.pipeline analyze

# 重新生成审计、音频（可选；已有缓存则不必重跑）
.venv/Scripts/python scripts/v5/model_audit.py
.venv/Scripts/python scripts/v5/audio_analysis.py

# 一键：分析 → 混音/渲染 → 校验
.venv/Scripts/python -m scripts.v5.pipeline all

# 只重渲染（不重算分析）
.venv/Scripts/python -m scripts.v5.pipeline render

# 只校验
.venv/Scripts/python -m scripts.v5.pipeline validate

# 不变量测试
.venv/Scripts/python -m unittest tests.v5.test_core -v
```

一键 `all` 会重新生成 `events.json` / `timeline.json` / 所有表格/证据，并重渲染测试片；单帧预览可用：

```powershell
.venv/Scripts/python -m scripts.v5.renderer --preview 5.0 9.5 16.5
```

## 3. 主要文件

| 文件 | 内容 |
|---|---|
| `publish/V5/preview/李艺彤_微表情分析_V5测试版_排版修正.mp4` | 测试成片（当前版本） |
| `output/.../raw_metrics.csv` | 旧 MediaPipe 原始逐帧指标（逐字节复制） |
| `output/.../raw_fer_scores.csv` | raw/display 七类 FER（辅助参考） |
| `output/.../face_quality.csv` | valid/lowq/qok/未入镜/缺测与质量原因 |
| `output/.../audio_features.csv` | 2700 行 30fps 音频特征（RMS/谱/F0/VAD） |
| `output/.../baseline.json` | 8 类状态基线（median/MAD/p10/p90/n/回退） |
| `output/.../temporal_features.csv` | 每帧 raw/smooth/z/state/quality |
| `output/.../smile_events.json` | 5 个 smile 事件与结构特征/候选 |
| `output/.../events.json` | 7 个结构化事件（含证据/替代/局限/文案） |
| `output/.../interpretations.json` | 候选观感与证据、FER 冲突、边界 |
| `output/.../event_ranking.json` | 内部剪辑排序（非情绪概率） |
| `output/.../timeline.json` | 619 帧成片映射/块/回放/文案/占位值 |
| `output/.../consistency_checks.json` | 28 项一致性检查 |
| `output/.../validation_report.json` | 44 项综合验收（媒体+一致性） |
| `output/.../model_audit.md/json` | FER/MediaPipe 审计 |
| `output/.../audio_summary.json` / `dialogue_alignment.json` | 音频/停顿/F0/对话对齐 |
| `output/.../keyframes/` `crops/` `comparison/` `curves/` | 可视化证据 |

## 4. 模型校验方式

```powershell
.venv/Scripts/python scripts/v5/model_audit.py
```

- 核对 `fer_v3.onnx` SHA-256 = `4f6130…e1a9`，`face_landmarker.task` SHA-256 = `64184e…c9ff`；`fer.onnx` 是 4.1MB 的不匹配文件，未使用。
- 对 1108/1226/1270/1295/1309/1316/1320/2368 等帧独立做 5 点对齐+镜像平均重算，与旧 raw 缓存差异 <0.1pp；验证模型输出为 logits、单次 softmax、不跨镜头平滑。
- 关键核对：43.633 秒 FER≈99.1%，MediaPipe smile≈0.20；42.33 秒 smile≈0.02 时 FER 已≈99.9%；78.933 秒 smile≈0.85、jaw≈0.12。V5 不把 FER 当主标签。
- `cheekSquint`/`noseSneer` 近乎全 0；`cheek_available=false`，不冒充 AU6/AU9。

## 5. 数据验证方式

```powershell
.venv/Scripts/python -m scripts.v5.pipeline validate
```

会核对：
- 成片 619 帧、20.633 s、1920×1080、30fps、H.264 yuv420p、AAC 立体声、moov 前置、完整解码；
- 时间线连续、块在源帧范围内、事件引用存在、左右分屏帧 1309/2368 的数值与 `metrics.csv` 一致；
- 平滑不跨镜头；回放/对照标记为派生；文案数值来自实测；明显观感不依赖低质量帧；不把“谈没谈过”下结论；
- 必需文件/证据目录、`audio_features.csv` 2700 行；
- 最终实测：`validation_report.json` 44 项全过，`consistency_checks.json` 28 项全过，tests 9 项全过（含动作条/标签列不重叠的排版回归）。

## 6. 当前技术限制

- 单视频、小样本；无人工情绪金标；不宣称 FER 准确率或“真实情绪百分比”。
- MediaPipe `cheekSquint/noseSneer` 近乎 0 → 面颊抬升/AU6/AU9 未确认；眼周 squint 与闭眼混淆；手部仅前轮人工复核。
- 无自动 ASR/说话人分离；台词/说话人来自前轮听校与原字幕，D1–D7 近似；D2 词序并存，D4 声源不确定。
- 43.87 秒切近景后闭眼继续；完整现场时长不可知；30fps 只能到 33.3ms 量级。
- 测试片仅 34–52 s + 78–81 s；未重做完整 4 分钟新片；旧 Li90Plus/Li4 仍为旧算法/旧文案。
- 未安装/测试 OpenFace/Py-Feat/LibreFace/HSEmotion；不编造对比准确率。

## 7. 已知问题

- 没有自动手部跟踪；E04 的手托下巴/摆手为前轮人工复核，未作为自动情绪证据。
- 事件排序把对照 E05/E06 排得高于核心 E03，因为分数偏重幅度/质量/对照；排序只用于内部剪辑，最终测试片仍按叙事把 E03 放中段。若需按重要性重排，改 `thresholds.event_ranking` 即可。
- `E03` 的微笑峰值/压唇尾段跨了 43.87 秒切镜；V5 在事件和文案中保留“切镜前/后”的提醒。
- 源 wav 比 90.000s 短 14.96ms（718 样本），仅末帧补零；对本片 34–52/78–81 分析无影响。

## 8. 后续扩展

- 在独立环境评估真正的 AU/FACS 模型（OpenFace/Py-Feat/LibreFace/HSEmotion），先做授权/许可审查，再用本片人工标注做 precision/recall/F1 与时间误差基准；未经测试不替换主证据。
- 引入自动说话人分离/ASR（需本地模型与授权），替换人工台词时间；保持 VAD/对话对齐层接口。
- 加自动手部/姿态扩展（需验证遮挡/跟踪），把托下巴、摆手从“人工语境”升级为可测量证据。
- 把 `storyboard.json` 事件块和 `analysis.json` 窗口外推到完整 90s / 4 分钟；每段先重算基线、事件与一致性，不沿用本轮固定帧号。
- 可做多视频人物基线迁移，但必须先解决不同节目剪辑/机位/压缩的可比性，不做跨节目直接平均。
