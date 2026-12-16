# V5 启动前审计 / 方案（2026-12-17）

本文件先记录“改之前”的真实状态，随后才进入 V5 实现。它对应任务书“开始修改之前请输出”的 7 项。

## 1. 当前项目实际架构

- `input/li90c.mp4`：李艺彤恋综 90.0 秒分析素材（2700 帧，30 fps）；`input/liNext.mp4` 是续段 150 秒。用户给的 477.7 秒原片在 `Downloads/【李艺彤】恋综观察第一期cut.mp4`，本轮只用已有 90 秒素材的核心窗口，不重新分析完整 4 分钟/477 秒片。
- `output/20261216_142907_li90c/`：MediaPipe 测量结果（`metrics.csv`、`xyz.bin`、`rotation.bin`、`meta.json`），2700 帧；28 个李艺彤 ROI 镜头，2167 帧有有效人脸。
- `output/20261216_150156_liNext/`：续段 4500 帧，用于 Li4。
- `scripts/extract.py` + `scripts/run.py`：本地 MediaPipe Face Landmarker 提取 478 点、52 blendshape、头姿、眼裂比、眉间距/压抬眉、嘴角上提、左右差、压唇、拉伸、下颌、分区光流等。
- `scripts/focus/measure_li.py` / `measure_next.py`：对李艺彤 ROI 做 FER 七分类（5 点对齐、112×112、原图+镜像、同镜头 9 帧高斯），分别写 `publish/Li90Plus/scores.npy` 与 `Li4/scores.npy`。
- `scripts/focus/plus.py` + `li_story.py` + `li90.json`：生成参考成片 `publish/Li90Plus/李艺彤_心动的一周_逐帧分析.mp4`（2728 帧，90.93 秒），左侧“情绪观感 + 七类分布 + 抬眉曲线”，右侧眼嘴局部与曲线，底部长解读，关键段左右并排。
- `scripts/focus/four.py` + `next_story.py` + `next_shots.json`：续接 90 秒之后，生成 `publish/Li4/李艺彤_心动的一周_4分钟逐帧分析.mp4`（4 分钟）；该片与 Li90Plus 是当前认可的视觉参考。
- `scripts/focus/ask.py` 与 `publish/LiAsk/`：对 43.633 秒“喜悦 99.1% vs 嘴角 0.20”的独立复测/解释片；不进入本轮最终发布视频，但为审计提供证据。
- `scripts/focus/kh_cut.py` 等与旧 `publish/卡黄问答`：旧的卡黄对照，不属于本次李艺彤 V5。
- 旧 `scripts/v3/` 与 `publish/V3/`：黄婷婷 V3，保留不动；本轮不引用黄婷婷的视频、故事或读数。

## 2. 当前分析数据流

```text
原片（本机） 
  → FFmpeg 解码 / 30 fps 时间轴
  → 人工按镜头确定李艺彤 ROI（shots.json）
  → MediaPipe Face Landmarker（478 点 + 52 blendshape + 姿态）
  → metrics.csv + xyz.bin + rotation.bin
  → FER：ROI 人脸 5 点对齐 112×112 → 原图/镜像 softmax 平均 → 同镜头 9 帧高斯
  → publish/Li90Plus/scores.npy + 逐帧表情分布.csv
  → plus.py / li_story.py / li90.json 渲染 Li90Plus
  → four.py / next_story.py 续接 Li4
```

## 3. FER 模型实际工作机制

- 文件：`models/fer_v3.onnx`，4,791,892 B；SHA-256 `4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9`；来源 OpenCV Zoo `facial_expression_recognition`（Progressive Teacher，MobileFaceNet 骨干，2022july），7 类顺序 `angry, disgust, fearful, happy, neutral, sad, surprised`，Apache-2.0。`models/fer.onnx` 是 4,101,977 B 的另一个不完整/不匹配文件，未通过 SHA 校验，旧脚本未使用它。
- 输入 112×112，BGR→RGB，`x/127.5−1`（等价 `/255` 后减 0.5 再除 0.5）；五点使用左右眼四点上/下眼睑均值、鼻尖 1、嘴角 61/291，与 OpenCV Zoo 标准 112×112 模板一致。
- 输出 7 维；代码检测“已归一化且非负”则不再 softmax，否则做 softmax；旧脚本另做原图与镜像推理平均；仅在同一镜头、连续有效的 run 内做 9 帧 Gaussian（σ=1.65），不跨镜头；原始分与平滑分同时写入 CSV。
- **现有问题不是“模型文件坏了”**：对齐、通道、类别顺序、平滑范围基本正确。真正的问题是单一 7 类分类被放成主标签，而它在复杂笑、闭眼、侧脸/小脸、口型上有明显域偏差。

## 4. 已发现的技术问题

1. **高喜悦分与低嘴角上提脱节**：原片 43.633 秒（帧 1309）raw 单帧喜悦 99.42%、显示 99.10%，但 MediaPipe `smile` 只有约 0.20；42.33 秒在她还没明显笑时已是 99.9%。LiAsk 的遮挡复测显示只模糊嘴部即可把喜悦分从 99.42% 降到约 0.24%，说明模型高度依赖嘴部外观；而 78.93 秒笑开（smile≈0.85）也被判 100%。两帧“近满分喜悦”并不代表同一种动作结构。
2. **52 通道并非都可用**：`cheekSquintLeft/Right`、`noseSneerLeft/Right`、`_neutral` 是数值地板（max<1e-4），`cheekPuff` 近地板（1.36e-3），`cheek` 指标全程≈0。不能用 MediaPipe 的“面颊抬升”或“鼻翼”当作已验证的 AU6/AU9 证据；V5 只能明确写“不可用/未确认”。（详见 04:55 完整审计）
3. **小脸/侧脸误报**：如 22.4 秒 facePx=46.2、yaw=−37.6° 时显示“厌恶 56.9%”；54.2 秒附近 facePx≈57、yaw≈−50° 显示“厌恶 24–25%”；10.5 秒侧脸显示“惊讶 80%”。这些帧没有资格作为主情绪证据。
4. **过度依赖单帧 FER**：旧版把七类分布放在左侧主要位置，标签却另写“为难/局促”；观众会把“喜悦 99.1%”读成真实心理比例。
5. **分析深度不足**：旧版已有“先闭眼后微笑”等观察，但没有把“眼先闭/嘴角迟发/下颌不动/压唇/笑意回落”做成结构化时序与对照；`cheek` 不可用也没被显式说明。
6. **时间轴/复测已有隐藏风险**：43.87 秒切近景，42.83–43.87 的闭眼只算到切镜前；切镜后近景另有继续闭眼；旧版有时把“31 帧”只作为切镜前时长，V5 必须继续标注“完整持续时间不可知”。
7. **长卡阅读速度偏快**：Li90Plus 的批注节奏较密；V5 测试版改为较短、可暂停的卡片，优先保证每张卡只有一个问题。
8. **缺少人物基线、音频/语境结构、自动一致性检查**：旧版主要靠编辑；没有按人物状态统计的 median/MAD 基线，没有语气/停顿/回答延迟表，没有自动检查“标签-证据”“切镜时长”“错人/低质量”等。

## 5. 准备修改或新增的文件

新增（不动旧文件）：

- `scripts/v5/`：`config.py`、`data.py`、`baseline.py`、`temporal.py`、`smile_analysis.py`、`audio_analysis.py`、`model_audit.py`、`interpretation.py`、`event_ranking.py`、`consistency.py`、`storyboard.py`、`evidence.py`、`audio_mix.py`、`renderer.py`、`validation.py`、`pipeline.py`。
- `configs/v5/`：analysis/models/thresholds/colors/layout/typography/rendering/storyboard JSON（用 JSON 而非 YAML，避免给现有 `.venv` 引入新依赖）。
- `output/V5/20261217_0450_li_core/`：原始/派生数据、证据帧、审计与校验。
- `publish/V5/preview/李艺彤_微表情分析_V5测试版.mp4`。
- `tests/v5/`、`docs/v5/`、`LICENSES/`、`model_audit.md`、`methodology.md`、`CHANGELOG_V5.md`、`ACCEPTANCE_V5.md`。
- `.gitignore`、`requirements-v5.txt`。

保留：`scripts/focus/*`、`publish/Li90Plus`、`publish/Li4`、`publish/Li90`、`publish/LiAsk`、`publish/V3`、旧 `output/`、原始视频；不删除、不覆盖旧成片。

## 6. 预计采用的改进方案

1. **证据优先**：FER 降为 `hybrid` 模式下的小字“FER 参考”，主左侧改为 7 条 0–100 动作指标（嘴角上提、眼周收紧、双唇压紧、闭眼、下颌张开、眉间收缩、左右差异）；动作强度=原始系数×100，明确非情绪概率。支持 `actions` / `fer` / `hybrid` 三模式。
2. **人物基线**：稳定中性、安静听、普通回答、明显笑、轻微笑意、低头、正面、侧脸等状态，用 median/MAD/分位数；记录窗、样本数、回退；自动状态不足 20 帧时回退并标注。
3. **时序与复杂笑容**：同镜头 Savitzky-Golay 平滑；检测 blink/smile/press 事件；计算 onset/apex/offset、时长、10–90% 上升、眼→笑滞后、峰值/回落、压唇前后、下颌、眉部；用规则+证据维度给出“明显笑意/复杂笑意/收住笑意/短暂停顿/带笑自述”等候选，非校准情绪概率。
4. **对照**：43.63 秒（先闭眼、短笑、压唇）与 78.93 秒（睁眼、笑开、下颌张开）并排；E03/E05/E06 均来自实测；回放标记为派生，不当作新事件。
5. **音频与对话**：本地 RMS/F0/VAD/停顿，复用前轮人工听校台词；明确“无自动说话人分离/无 ASR 新转录”；不把他人的话/后期音效算作李艺彤。
6. **一致性检查**：标签-证据、FER 冲突降级、问题前后时序、切镜时长、错人/低质量、左右分屏读数、时间线、跨镜头平滑、回放派生、文案数值、结论边界等；失败→降级/阻止。
7. **测试成片**：约 20.6 秒（619 帧，30fps，1920×1080，H.264/AAC，原声+回放器乐，无 AI 配音），保留 Li90Plus 的左侧观感/数据条/主画面/底部批注/眼嘴/曲线语言，重点在 34–52 秒（问题前笑意、两次闭眼、复杂笑意）与 78–81 秒对照。

## 7. 会保留的现有功能

- 原片、Li90Plus/Li4/Li90/LiAsk/V3 全部成片和数据；
- MediaPipe 478点/52 blendshape 测量链；FER 作为辅助参考；
- 左侧渐变色观感大字、动态条、眼嘴局部、真实曲线、底部解读、时间戳、左右对照、慢放；
- “原片时间”标注与原始声音；白底紫红视觉体系；不用顶部导航/标题。
