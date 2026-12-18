# 卡黄分析 · V5 证据优先读片（李艺彤 / 黄婷婷）

> 仓库名沿用用户给定的 `HTT-MicroExpression-Emotion-Analysis`。目前有两条 V5 交付：**李艺彤 20.63 秒测试片**与**黄婷婷 95.57 秒 V3 短片的 V5 重做**。旧黄婷婷 V1–V3、旧李艺彤 Li90Plus/Li4 成片与脚本均保留，不覆盖、不删除；新的 V5 黄婷婷片按用户要求重做同一 95.57 秒剪辑，旧 V3 仍在 `publish/V3/`。V5 李艺彤分析与成片不含黄婷婷内容。

**在线仓库**：<https://github.com/kswlt/HTT-MicroExpression-Emotion-Analysis>

## 李艺彤 · V5.4 双栏与 HSEmotion 本地模型

默认入口生成 31 秒本地测试片。左栏同时显示两组动态条。紫色为七个动作系数，各自独立。玫红色为七类画面分类得分，四舍五入前合计 100%。图表缺测时留空。对照段左侧定格，右侧以四分之一速播放，百分比、眼嘴特写与曲线同步右侧帧。下方七分类改用 HSEmotion enet_b2_7 本地重新推理。旧版 FER 缓存仅用于同帧对照。无奈、尴尬是结合动作和问答给出的可能读法，不提供心理概率。

安装和验证见 [V5.4 说明](V54.md)。在已备齐模型与素材的工作区执行以下命令。仓库仅同步本次代码与说明。干净克隆还需在本地备齐 configs/v5/analysis.json 指定的 source.mp4、metrics.csv、meta.json、xyz.bin、音轨以及 publish/Li90Plus/逐帧表情分布.csv。素材与缓存须对应同一视频、相同帧序和分析对象。

~~~powershell
.venv/Scripts/python -m scripts.v5.pipeline all
.venv/Scripts/python -m scripts.v5.pipeline validate
.venv/Scripts/python -m scripts.v5.probe54
~~~

audit53 复核旧模型缓存。probe54 检查新模型在不同取景范围下的表现。它检查数据一致性，不能证明模型能判别苦笑。追问时、合眼时和上提前分别取提问起点后、闭眼起点后和嘴角上提起点前的连续六帧压唇中位数。对白时间是人工校对的近似值。

配置见 configs/v5/portrait.json，结果写入 output/V54/li 和 publish/V54。测试涵盖移除动作证据、切镜隔离、参数变化、右侧慢放帧映射、分数汇总及完整解码。算法依据见 [V5.1 验收说明](V51验收说明.md)。这套剪辑和对白仅适用于当前样片。下方旧版本说明保留作存档。

## 黄婷婷 95.57 秒短片 · V5 重做

- **V5 成片**（2867 帧 / 95.5667 秒 / 1920×1080 / 30 fps / H.264 High + AAC 48k 立体声 / 32.9 MB）：[黄婷婷_表情细读_V5.mp4](publish/V5_Huang/黄婷婷_表情细读_V5.mp4)
- **总览**：[HUANG_V5.md](HUANG_V5.md) · **方法**：[docs/v5_huang/METHODOLOGY_HUANG.md](docs/v5_huang/METHODOLOGY_HUANG.md) · **验收**：[docs/v5_huang/ACCEPTANCE_HUANG.md](docs/v5_huang/ACCEPTANCE_HUANG.md)
- **审计/数据**：[model_audit_huang.md](model_audit_huang.md) · [output/V5_Huang/20261217_0805_huang/](output/V5_Huang/20261217_0805_huang/) · [validation_report.json](output/V5_Huang/20261217_0805_huang/validation_report.json)（36/36）· [consistency_checks.json](output/V5_Huang/20261217_0805_huang/consistency_checks.json)（21/21）
- 沿用旧 V3 的同一 2867 帧剪辑、5 段回放、71 短句/28 长卡叙事与已验收原声+器乐混音；**左侧改 7 条动作指标、FER 降为小字参考**。两张 FER 主位卡改写：923 帧“嘴角收了，FER 参考几乎没动”（0.956→0.290→0.915，23 帧/0.77 秒）；1211 帧“FER 参考说中性，声音里却有分量”。旧“后一句低约 2 分贝”按 V3 音轨重测为约 **1.2 dB** 并已改。旧 V3 成片保留未覆盖。

## 先看李艺彤 V5

- **测试成片**（20.63 秒，1920×1080，30 fps，H.264/AAC，无解说、原声+回放轻器乐）：[李艺彤_微表情分析_V5测试版_排版修正.mp4](publish/V5/preview/李艺彤_微表情分析_V5测试版_排版修正.mp4)（动作条与标签列间距已修；旧排版文件因被本机播放器占用，未覆盖）
- **运行数据与证据**：[output/V5/20261217_0450_li_core/](output/V5/20261217_0450_li_core/)
- **启动前审计 / 方案**：[docs/v5/V5_INITIAL_AUDIT.md](docs/v5/V5_INITIAL_AUDIT.md)
- **方法与公式**：[methodology.md](methodology.md)
- **FER / MediaPipe 模型审计**：[model_audit.md](model_audit.md)
- **验收记录**：[ACCEPTANCE_V5.md](ACCEPTANCE_V5.md) · **修改记录**：[CHANGELOG_V5.md](CHANGELOG_V5.md)
- **一致性/媒体校验**：[validation_report.json](output/V5/20261217_0450_li_core/validation_report.json)（44 项全过）· [consistency_checks.json](output/V5/20261217_0450_li_core/consistency_checks.json)（28 项全过）

## V5 的一句话

**FER 只当小字参考，不再当情绪主标签。** 对 43.63 秒附近的短笑，旧模型给出“喜悦 99.1%”，但同一帧嘴角上提只有 0.20、下颌几乎不动、眼睛先闭、双唇随后压紧到 0.45，笑意很快回落；78.93 秒的对照才是嘴角 0.85、下颌 0.12、眼睛睁着的笑开。V5 把“先闭眼→嘴角迟发→压唇→回落”的动作结构、人物基线与语境放在主位，输出“复杂笑意 / 收住笑意”的候选，不输出“开心 99.1%”的伪心理比例。

只覆盖原片 **34–52 秒核心段** 与 **78–81 秒对照段**；没有重新分析完整 477 秒片，也没有做“是否谈过恋爱/说谎/真实情绪”的推断。

## 关键读数（30 fps；强度为模型系数×100，非情绪概率）

| 事件 | 原片时间 | 可见动作 | V5 候选 | 证据边界 |
|---|---|---|---|---|
| E00 问题前 | 34.00–34.23 s | 嘴角峰 0.86，下颌 0.01，眼未闭 | 明显笑意（闭口）/问题前余笑 | 问题 34.80 s 才可闻；不能算作对追问的回答 |
| E01 短闭眼 | 40.80–40.97 s | 闭眼 6 帧≈0.20 s；睁眼后嘴角短扬到 0.22 又落下 | 短暂停顿；自然眨眼是替代解释 | 早于 42.13 s 的“你谈过恋爱吗”；不能推断为难/心虚 |
| E02 长闭眼 | 42.83–43.87 s 切镜前 | 闭眼 31 帧≈1.03 s；切近景后仍闭眼 49 帧 | 长闭眼/追问句尾的停顿 | 问句约 42.13–42.93 s，闭眼与句尾重叠约 0.10 s；完整现场时长不可知 |
| E03 复杂笑意 | 43.53–45.13 s，压唇尾段到 45.47 s | 眼睛先闭，0.70 s 后嘴角明显上扬；峰值 0.57；下颌约 0.00；双唇压紧随后到 0.45；嘴角尾段 0.04 | **复杂笑意 / 收住笑意**（略局促、克制） | FER 99.10% 与动作冲突，已标 `fer_conflict`；面颊/AU6 不可确认；不推断心理原因 |
| E04 自述 | 47.97–50.63 s | 说“面露难色”时嘴角短扬 0.36、下颌 0.17；说“不想总是提”时抬手 | 带笑自述 / 表情收敛 / 解释性手势 | 手部为前轮人工复核，未自动跟踪；不是对“谈没谈过”的直接回答 |
| E05 对照笑开 | 78.63–80.37 s | 10%→90% 上升 0.20 s；嘴角峰 0.83；眼仍睁；下颌 0.12；press 0.03 | 明显笑意 / 笑开 | 现场声音混杂，不能归为李艺彤个人；不等于真实快乐百分比 |
| E06 同帧对照 | 1309 vs 2368 定格 | 闭眼 0.60 vs 0.19；嘴角 0.20 vs 0.85；压唇 0.18 vs 0.03；下颌 0.00 vs 0.12 | 同是上扬，起点不同 | 回放/定格为派生，不是新发生事件；不比较谁“更真心” |

> 约 34.8 s 的提问“这个‘小白’到底有多么小白”、约 42.13–42.93 s 的“你谈过恋爱吗”来自前轮人工听校/原字幕，并经本地音频能量/音高边界细化；无 ASR、无声纹/自动说话人分离，词界为 approximate。D4“这个能问吗”的说话人不确定，未当李艺彤动作。

## 旧模型审计结论（详见 [model_audit.md](model_audit.md)）

- **不是模型文件坏了，也不是对齐/通道/softmax/平滑写错**：`fer_v3.onnx`（4,791,892 B，SHA-256 `4f6130…e1a9`）是 OpenCV Zoo FER/Progressive Teacher（MobileFaceNet），112×112、5 点对齐、RGB、`/127.5−1`、镜像平均、单次 softmax、同镜头平滑；独立重算与旧缓存差异 <0.1pp。
- 它是 7 类整脸**外观分类**：42.33 s 尚未明显笑（smile≈0.02）时已给喜悦 99.9%；43.633 s raw 99.42% / 显示 99.10%，而 smile≈0.20；78.933 s 笑开（smile≈0.85）也近 100%。两帧模型几乎同分，动作结构却不同。
- 旧 LiAsk 遮挡复测：1309 帧模糊眼周仍 98.17%，**只模糊嘴部降至 0.24%**；嘴部外观高度影响 FER。遮挡也会改变图像，不能精确归因到某块肌肉。
- `models/fer.onnx` 是 `fer_v3.onnx` 的前 4,101,977 字节（缺末尾 689,915 字节），解析失败；旧脚本有 size/hash 门禁，未使用，V5 也不使用/不提交。
- MediaPipe 的 `cheekSquintLeft/Right`、`noseSneerLeft/Right`、`_neutral` 是数值地板（max<1e-4；`cheekPuff` 1.36e-3 近地板），`cheek` 指标全程≈0，**不能当 AU6/AU9 或面颊抬升证据**；手部动作未自动跟踪。
- 没有安装/实测 OpenFace、Py-Feat、LibreFace、HSEmotion；不编造谁更准。后续需独立环境+授权核验+本片人工标注基准。本文所有“候选”是规则+编辑判断，不是校准情绪分类器。

## V5 改了什么

- **左侧主面板**：旧“七类 FER 分布” → **7 条动作指标**（嘴角上提、眼周收紧、双唇压紧、闭眼、下颌张开、眉间收缩、左右差异），0–100=系数×100；FER 降为小字 top-2 参考。保留 `hybrid`（默认）/`actions`/`fer` 三种模式。
- **人物专属基线**：quiet_listen 271、ordinary_answer 337、stable_neutral 223、big_laugh 50、slight_smile 99、head_down 24、frontal 158、profile 308 帧；median/MAD/p10/p90/n，无回退；`baseline.json`。
- **时序与复杂笑容**：同镜头 Savitzky-Golay（9,2）；blink/smile/press 事件；onset/apex/offset、10–90% 上升、眼→笑滞后、压唇尾段、下颌、FER 冲突、切镜/跨镜标记；`smile_events.json`、`events.json`。
- **音频/对话**：本地 RMS/F0/VAD/停顿与对话对齐（无 ASR/声纹）；D3 细化到 42.13–42.93 s；E02 与句尾重叠 0.10 s 的细节已写入事件/局限。
- **多证据融合与一致性**：候选观感 + 支持点 + 替代解释 + 局限；12 类一致性检查 + 媒体校验；`interpretations.json`、`validation_report.json`。
- **测试成片**：20.63 s（619 帧）；E00 问题前笑、E01 短闭眼、E02 长闭眼、E03 1/2 速复杂笑意、E04 带笑自述/摆手、E05 笑开对照、E06 同帧并排、片尾回到原话。保留 Li90Plus 白底紫红、渐变大字观感、动作条、眼嘴局部、真实曲线、底部批注、左右对照；无顶部标题/导航。
- **文案**：`configs/v5/storyboard.json` 模板 + 事件实测占位符；渲染函数不写文案；`copy_origin` 明确是“编辑复核 + 实测值填充”，不伪装成自动模型输出。

## 输出清单（[output/V5/20261217_0450_li_core/](output/V5/20261217_0450_li_core/)）

| 类别 | 文件 |
|---|---|
| 原始数据 | `raw_metrics.csv`（旧 MediaPipe 指标逐字节复制）、`raw_fer_scores.csv`（raw+display 七类）、`face_quality.csv`（valid/off_camera/lowq/qok）、`audio_features.csv`（2700 行×30fps） |
| 派生数据 | `baseline.json`、`temporal_features.csv`、`smile_events.json`、`events.json`、`interpretations.json`、`event_ranking.json`、`timeline.json` |
| 音频/审计 | `audio_summary.json`、`dialogue_alignment.json`、`model_audit.md`、`model_audit.json` |
| 验证 | `consistency_checks.json`、`validation_report.json` |
| 证据帧 | `keyframes/`（30 张五阶段全帧：前/起/峰/末/后）、`crops/`（18 张脸/眼/嘴）、`comparison/E03_1309_vs_E05_2368.jpg`、`curves/core_34_52.png`、`curves/contrast_78_81.png` |

## 本地运行

环境：Windows、Python 3.11、项目 `.venv`、FFmpeg/FFprobe；依赖见 [requirements-v5.txt](requirements-v5.txt) / `requirements.lock`。**V5 没有新增第三方包**（numpy/scipy/OpenCV/Pillow/matplotlib/MediaPipe 均为已有）。

```powershell
# 仅分析（缺 audio_features/model_audit 时会先运行对应本地模块）
.venv/Scripts/python -m scripts.v5.pipeline analyze --legacy

# 一键：分析 → 混音/渲染 → 校验
.venv/Scripts/python -m scripts.v5.pipeline all --legacy

# 只重渲染 / 只校验 / 单测
.venv/Scripts/python -m scripts.v5.pipeline render --legacy
.venv/Scripts/python -m scripts.v5.pipeline validate --legacy
.venv/Scripts/python -m unittest tests.v5.test_core -v
```

`pipeline` 默认读取 `configs/v5/`（JSON，避免给现有环境加 YAML 依赖）。`rendering.action_mode` 可设 `hybrid`/`actions`/`fer`；`storyboard.json` 控制块、慢放、节拍与文案；`thresholds.json` 控制事件阈值/评分权重。

运行前需在本机准备（**未随 Git 上传**）：原始/90 秒素材 `input/li90c.mp4`、`output/20261216_142907_li90c/{source.mp4,metrics.csv,xyz.bin,rotation.bin,meta.json}`、`tmp/liVoice.wav`。仓库已含派生结果与测试片，可直接阅读/播放；要重跑测量/重渲染，请按 `docs/v5/V5_INITIAL_AUDIT.md` 与旧 `scripts/run.py` 流程放回原始素材。`tmp/` 下中间视频可随时重建。

## 未上传到 Git 的内容

出于 GitHub 100MB 单文件限制、节目原片版权/肖像与隐私，以及避免仓库过大：

- 原始 477 秒下载片、`input/*.mp4`、所有 `output/*/source.mp4`、`xyz.bin`、`rotation.bin`、`tmp/`、`handoff/`、`.venv/`；
- 旧 `publish/Li90Plus`（约 54MB）、`Li4`（约 145MB）、`Li90`、`LiAsk`、`V2/V3` 成片等旧视频；**它们仍完整保留在本机工作区，没有删除或覆盖**。
- 仓库保留全部旧脚本、V5 代码/配置/测试/文档、模型、V5 核心数据/证据与 V5 测试成片（约 8.6MB）。

## 旧版（本地保留，未进入 V5 测试片）

- 李艺彤旧参考：`publish/Li90Plus/李艺彤_心动的一周_逐帧分析.mp4`（90.93 s）、`publish/Li4/李艺彤_心动的一周_4分钟逐帧分析.mp4`（约 4 分钟）、`publish/LiAsk/`（喜悦 99.1% 独立复测）。旧版左侧以七类 FER 为主，V5 正是针对这一点做了证据层级重构。
- 黄婷婷旧版：V1/V2/V3（含 V3 手机兼容版）与 `publish/V3/`、`publish/V3_手机兼容版/` 等完整保留在本机；旧脚本 `scripts/focus/`、`scripts/v3/`、`scripts/second_cut/` 也保留。**V5 不包含黄婷婷视频/读数/故事，也不把两地旧素材混在一起。**
- 旧版里的“情绪观感”是编辑解读；旧 FER 七类分布只应读作表情外观分类，不是情绪概率。V5 对此做了更严格的边界说明。

## 使用边界与许可

- 这是表达/动作复核与读片工具，不是心理测量、测谎、身份识别或私人关系判断；不推断真实情绪/恋爱经历/性取向等。所有“观感”候选都需结合完整语境，且有替代解释。
- 视频中的原话、原字幕、原声属于节目/平台；本仓库仅用于本地研究/复核，不鼓励二次传播原片。模型来源/许可见 [LICENSES/README.md](LICENSES/README.md)（OpenCV Zoo FER、MediaPipe Face Landmarker，Apache-2.0；`fer.onnx` 不匹配且未使用）。
- 分析全部在本机完成：MediaPipe/FER 本地推理，音频用 numpy/scipy，无外部大模型 API，未把视频/原帧/音轨/分析数据上传到第三方。GitHub 只收到上面列出的代码、结果与 V5 测试片。

---

*旧 README 的 V3 操作说明（本地复核服务、黄婷婷 V3 入口、旧目录格式）归档在 [docs/v5/LEGACY_README_V3.md](docs/v5/LEGACY_README_V3.md)；V5 不依赖它们。旧 `start.ps1`/`scripts/serve.py` 仍可用于本机旧数据页面，但与本 V5 测试片无关。*
