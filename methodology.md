# V5 方法说明

对象：李艺彤，恋综观察第一期 cut 的 90 秒分析素材（`input/li90c.mp4`，30 fps，2700 帧）。

本轮只做 **34–52 秒核心测试段** 与 **78–81 秒明显笑意对照段**；没有重新分析 4 分钟/477 秒完整视频，也没有覆盖旧成片。

## 1. 证据层级与边界

- **可见动作/几何**：MediaPipe Face Landmarker（478 点 + 52 blendshape + 姿态矩阵）在目标 ROI 上的逐帧结果；数值是模型系数或几何代理，不是 FACS 强度。
- **七类表情外观**：OpenCV Zoo FER 是辅助参考，放在 `hybrid` 模式左侧小字；不参与主标签的规则决策。
- **人物基线**：本片 7 名/8 类状态窗口的 median/MAD 与分位数；全部来自真实有效帧，样本不足自动回退并标记。
- **时序**：同镜头平滑后的事件检测；原始值与平滑值都保留，不跨镜头、不把缺测填 0、不把回放当新事件。
- **音频/对话**：local RMS/F0/VAD + 前轮人工听校/原字幕；**没有 ASR、没有声纹/自动说话人分离**；词级时间均为 approximate。
- **观感候选**：规则+证据维度+编辑文案；不是校准后的情绪分类概率，不能推断真实感情经历、说谎或内心百分比。

## 2. 数据与时间

- 源数据：`output/20261216_142907_li90c/{metrics.csv,xyz.bin,meta.json}`；90 秒、30 fps、2700 帧。`frame/time` 从 0 起，`time=frame/30`；`time` 为源素材时间，不是发布成片时间。
- 本轮输出成片 619 帧 = 20.6333 秒（见 `timeline.json`）。成片内每个 live/slow 块记录 `source=[a,e,r]` 与输出帧映射；慢放只是重复源帧，`repeat=2` 时同一源动作出现两次，不是两次独立动作。
- 34–52 秒的镜头：1028–1107 远景/未测量；1204–1253 shot 10；1253–1315 shot 11 分屏（李艺彤在左）；1316–1364 shot 12 近景；1365–1438 shot 13 广角（脸小）；1439–1547 shot 14 近景。78–81 秒：2340–2347 过渡/前镜，2348–2460 shot 24。
- 原始 `metrics.csv` 逐字节复制为 `raw_metrics.csv`；`raw_fer_scores.csv` 同时保留 raw 与 display；`face_quality.csv` 每帧标明 off-camera/missing/low-confidence/ok。

## 3. 旧 FER 审计（详见 `model_audit.md`）

- `models/fer_v3.onnx` 4,791,892 B，SHA-256 `4f6130…e1a9`，OpenCV Zoo FER / Progressive Teacher（MobileFaceNet），7 类 `angry, disgust, fearful, happy, neutral, sad, surprised`，Apache-2.0。
- 5 点对齐、RGB、`/127.5−1`、镜像平均、同镜头 9 帧 Gaussian 均正确；模型输出 logits（sum 0.1–0.6），单次 softmax；未发现重复 softmax/跨镜头平滑/错人。
- `models/fer.onnx` 4,101,977 B、SHA 不同，旧脚本未使用。
- 43.633 秒（1309）：独立镜像平均喜悦约 99.36%，缓存 raw 99.42%、display 99.10%；同一帧 smile≈0.20。42.33 秒尚未明显笑（smile≈0.02）时 FER 已 99.9%。LiAsk 既有模糊复测：模糊眼周仍 98.17%，模糊嘴部降至 0.24%。
- 结论：不是“模型文件坏了”，而是 **整脸 7 类分类不适合直接当情绪主标签**；V5 将其降为参考，并把动作结构作为主证据。

## 4. 人物专属基线

实现：`baseline.py`。对每个状态取每项指标的 median、MAD、scale、p10/p90、样本数；scale = max(1.4826×MAD, 指标下限)（如 smile 0.015、press 0.015、jaw 0.015、yaw 2.0、facePx 2.0 等）。不插值，不跨状态合并。

| 状态 | 定义（帧，左闭右开） | n |
|---|---|---:|
| quiet_listen | [1108,1168], [1720,1780], [1979,2061], [2220,2268], [2440,2461] | 271 |
| ordinary_answer | [650,718], [786,846], [1548,1603], [2461,2615] | 337 |
| stable_neutral | 自动：smile≤.10、blink≤.25、|yaw|≤25°、facePx≥60，排除事件窗；再排除 1200–1400、2340–2430 | 223 |
| big_laugh | [2356,2406] | 50 |
| slight_smile | 自动：.15≤smile≤.45、facePx≥60、|yaw|≤35°，排除事件窗 | 99 |
| head_down | [1316,1340]（本身属于事件，仅作状态参照） | 24 |
| frontal | 自动：|yaw|≤15°、facePx≥60，排除事件窗 | 158 |
| profile | 自动：|yaw|≥30°、facePx≥60，排除事件窗 | 308 |

关键基线（stable_neutral，median [p10–p90]）：smile 0.005 [0.000–0.056]；blink 0.054 [0.009–0.143]；press 0.076 [0.018–0.157]；jaw 0.015 [0.001–0.124]；squint 0.330 [0.209–0.540]；browUp 0.278 [0.137–0.461]；browDown 0.0035 [0.0007–0.0146]；ear 0.366 [0.286–0.416]；facePx 139 [84–146]。

注意：`quiet_listen` 含部分小脸/远景（如 1108–1168 facePx≈45），仅用于动作中位数；不能把基线当高置信心理基线。`big_laugh` 只作为可见动作参照，不等于真实快乐。

## 5. 动作指标

主左侧（`hybrid`/`actions` 模式）显示 7 条 **0–100 动作强度 = 模型系数×100**：

| 显示项 | 数据源 | 说明 |
|---|---|---|
| 嘴角上提 | `smile=(mouthSmileLeft+mouthSmileRight)/2` | 0–1 系数×100；不是 FACS AU12 强度 |
| 眼周收紧 | `squint=(eyeSquintLeft+eyeSquintRight)/2` | 闭眼时会同步升高；不能单独当“真笑” |
| 双唇压紧 | `press=(mouthPressLeft+mouthPressRight)/2` | 与 smile 幅度分开看 |
| 闭眼 | `blink=(eyeBlinkLeft+eyeBlinkRight)/2` | 需与 `ear`、低头角度交叉 |
| 下颌张开 | `jaw=(jawOpen)` | 说话/笑开都影响；结合时序 |
| 眉间收缩 | `browDown=(browDownLeft+browDownRight)/2` | 低幅、受说话影响 |
| 左右差异 | `abs(asym)` | 0–100，仅表示嘴角左右差异，不判轻蔑 |
| 抬眉曲线 | `browUp` 原始 | 左侧小曲线，近 60 帧同镜头；非情绪 |

`cheekSquintLeft/Right`、`noseSneerLeft/Right`、`_neutral` 都是数值地板（max<1e-4；`cheekPuff` max 1.36e-3 也近地板），`cheek` 指标全程≈0，**不能当 AU6/AU9 或面颊抬升证据**；`cheek_available=false`。手托下巴、摆手没有自动跟踪，只作为前轮人工复核的语境，明确标注 `prior_human_review_not_automated`。

`hybrid` 模式在“动作指标”下方用 25px 小字显示 top-2 FER 分类（如“喜悦 99.0% · 悲伤 0.6%”），并有“FER 参考 · 七类外观分类 / 仅作参考，不作为主标签”。`fer` 模式可单独显示七类分布；`actions` 模式隐藏 FER。三模式由 `configs/v5/rendering.json` 的 `action_mode` 控制。

## 6. 质量门控

- `valid`：MediaPipe 检出；`off_camera`：shot=-1；`lowq`：valid 且（facePx<60 或 |yaw|>40°）；`qok=valid & ~lowq`。
- 低质量帧：隐藏动作/FER 数值（显示“—”），状态“慎读·小脸/侧脸”；不把上一帧数值当当前值（同镜头历史曲线可保留，但当前值/点隐藏；跨镜头不画）。
- 未检出/未入镜：不参与动作事件与基线峰值；`face_quality.csv` 留空而非 0。测试成片 intro 远景 34.27–35.27 秒无测量，左侧显示“画面较小·仅语境”，不显示数值。
- 质量不是情绪置信度校准；门控只是工程保护。

## 7. 时序算法

- 平滑：`scipy.signal.savgol_filter(window=9, polyorder=2, mode="interp")`，只在 `shot×valid` 连续 run 内；run 长度 <9 时保留 raw；所有平滑/raw 分开保存到 `temporal_features.csv`。
- 采样：30 fps ≈33.3 ms/帧；不宣称小于采样间隔的动作精度。短动作（6 帧）用事件与原始曲线呈现，不强制平滑成慢趋势。
- **blink 事件**：平滑 blink ≥0.35 连续 ≥3 帧；按 shot 切分；`B01` 1224–1229（6 帧 0.20 s），`B02` 1285–1315（31 帧 1.033 s，切镜前），`B03` 1316–1364（49 帧，近景继续闭眼），B07 2400–2414（笑后回落）。B04–B06 是说话中的普通眨眼，不列为长闭眼事件。`cut_limited` 在到达镜头边界/结尾时置真。
- **smile 事件**：平滑 smile ≥0.08 连续 ≥4 帧、峰值 ≥0.18；同镜头相邻事件可跨切镜无间隙合并（`cut_bridged=true`，仅对 E03）；`S01` 1020–1027（34.00–34.20 问题前，峰值 0.861），`S02` 1230–1248（短闭眼后，峰值 0.219），`S03` 1306–1354（43.53–45.13，峰值 0.572，跨 shot 11/12），`S05` 1462–1471（面露难色处，0.357），`S07` 2359–2411（78.63–80.37，峰值 0.830）。
- **press 事件**：平滑 press ≥0.25 连续 ≥3 帧；`P01` 1336–1364（44.53–45.47，峰值 0.448），与 E03 的笑意回落相接。
- 事件阶段：onset=首帧、apex=平滑峰、offset=末帧；`10%→90%` 上升时间 = 从首次 ≤10% 峰到首次 ≥90% 峰的帧差/30。`eye_to_smile_lag = smile_onset − prior_blink_onset`（E03=0.70 s）。

## 8. 复杂笑容分析

`smile_analysis.py` 对每个 smile 事件计算：峰值、10–90% 上升、时长、是否跨镜/切镜、眼闭是否早于嘴动、apex 时 blink/ear、press_before/at_apex/tail_peak、jaw_at_apex、browDown、asym、squint、FER 峰值与冲突、基线 z。规则（非概率）：

| 条件 | 候选/子型 |
|---|---|
| smile_peak≥0.65 且 apex 眼未闭、jaw≥0.06、press≤0.09 | 明显笑意（笑开） |
| smile_peak≥0.65 且 apex 眼未闭、jaw<0.06、press≤0.09 | 明显笑意（闭口） |
| smile_peak 0.30–0.65、apex 眼闭、press_at_apex≥0.10 或 press_tail≥0.20 | 复杂笑意；若 press_tail≥press_at_apex+0.10 或尾段≤0.10 → 收住笑意 |
| smile_peak≥0.25 其他 | 轻微笑意（证据有限） |
| 其他 | 表情过渡/证据不足 |

E03：峰值 0.572（连续 1.63 s 内、跨镜）、眼先闭 0.70 s、下颌 apex≈0.001、press 0.081→0.147→尾段 0.455、smile 尾段 0.043；FER 在 1309 为 99.10% 但动作结构是“短、慢、压低、收得快”，候选 **复杂笑意/收住笑意**。E05：峰值 0.830、10–90% 上升 0.20 s、apex 眼未闭（blink 0.19、ear 0.252）、jaw 0.125、press 0.028、FER≈100%，候选 **明显笑意/笑开**。E00 为 **明显笑意（闭口）**：峰值 0.86、jaw 0.009、press 0.069、眼未闭，且发生在问题之前。

`support` 维度（0–1 透明权重，不是概率）：smile_amplitude、eye_closure_before、lip_press、jaw_open、eye_closed_at_apex。候选的替代解释/局限逐事件写入 `events.json` / `interpretations.json`。

## 9. 音频与对话对齐

实现：`scripts/v5/audio_analysis.py`（numpy/scipy，无新依赖）。详见 `audio_summary.json` / `dialogue_alignment.json`。

- 48 kHz→每帧 1600 样本；RMS dBFS（PCM16 满量程）、归一化能量、3 帧中值平滑 + 自适应阈值 VAD、短时谱质心/谱平坦度/过零率；自相关+YIN 校验的 F0（70–400 Hz，仅 voiced）。
- 核心 34–52 s：VAD 活动 429/540 帧（79.4%），12 个活动段、10 个停顿段（含窗口边缘/切点边界）；完整边界停顿 5 个 0.200–0.533 s，合计 1.799 s，中位 0.333 s。RMS 全帧中位 −26.99 dBFS、活动帧 −24.38 dBFS。F0 142/429 活动帧 voiced（33.1%），中位 236.95 Hz（120.12–398.16），混合说话人，不是李艺彤个人音高基线。
- 对照 78–81 s：活动 75/90 帧（83.3%），3 段；80.33–80.83 有 0.50 s 静音；RMS 中位 −16.97 dBFS；F0 17 帧，中位 248.03 Hz。该窗含现场笑声/配乐/音效，不能归为李艺彤。
- 切点：core 1028/1108/1204/1254/1316/1365/1439；contrast 2348；所有段/停顿按切点拆分；45.133–45.733 的 0.60 s 安静被 1365 拆为 0.367+0.233，不合并成一次“现场沉默”。
- 对话：D1 34.80–37.57（靳梦佳问“小白到底有多么小白”；34.27 已切提问者，34.80 可闻）；D2 40.37–42.03（李艺彤“就是……嗯……”；旧稿词序并存，见 JSON）；D3 42.13–42.93（“你谈过恋爱吗”，句首/句尾词界近似；第二次闭眼 42.833 落在问句最后约 0.10 s）；D4 45.73–47.97（“这个能问吗”原字幕标给常雷，声纹未确认）；D5 48.10–49.40（“面露难色”）；D6 49.57–50.93（“不想总是提这个事情”）；D7 51.47–52.0（只作上下文，不填词）。
- 音频验证：`tmp/liVoice.wav` 与 `source.mp4` 解码均值零偏移同相，corr=0.99999999；wav 89.985 s 比 90.000 s 短 718 样本，仅末帧补零。VAD/代码没有自动笑声分类；`laughter_candidates=[]`（2.5–9 Hz 包络探针无法可靠区分笑声与正常音节/配乐）。
- 重要：**D3 音频细化把问句放到 42.13–42.93 s**；E02 长闭眼从 42.833 s 开始，与句尾重叠约 0.10 s，因此 V5 写法是“追问句尾，眼睛慢慢合上”，不是“问完才闭眼”。E01 短闭眼 40.8–40.97 s 则早于 D3，不能算对“你谈过恋爱吗”的回答。

## 10. 多证据融合、候选与排名

- 事件结构：`event_id, source_start/peak/end, speaker, dialogue, context, observations, measurements, baseline_comparison, temporal_sequence, interpretations, alternative_explanations, limitations, evidence_quality, headline, caption, visual_focus, render_mode`（`events.json`）。
- 观感候选来自动作结构规则+语境；`interpretations.json` 保留所有支持点/替代解释/局限，`copy_origin="editorial_review; measured placeholders filled from events.json"`，不把人工文案伪装成自动识别。
- 事件重要性（`event_ranking.json`）：0.24×amplitude + 0.14×duration + 0.20×multi_region + 0.16×timing + 0.14×contrast + 0.12×evidence_quality；**只用于剪辑排序，不是情绪概率**。本轮排序：E05 0.969、E06 0.836、E03 0.802、E00 0.756、E02 0.743、E04 0.606、E01 0.595；测试成片保留全部 7 个事件（E06 为派生对照）。

## 11. 一致性检查

`consistency.py` 在出片前运行，`validation.py` 再合并媒体检查；`validation_report.json` 是最终结果。检查包括：

1. 明显笑意必须有足够嘴角幅度；复杂笑意必须有眼先闭、压唇、峰值未满幅；带笑自述必须有短时轻微笑意。
2. FER 高喜悦且主标签非明显笑意时，必须保留 `fer_conflict` 并降为参考，不得当主标签。
3. 问题前笑意/短闭眼早于相应问题；第二次长闭眼在 D3 开始之后；与句尾重叠时必须说明（`timing:E02_question_tail`）。
4. 切镜截断的闭眼必须写“切镜前 31 帧/完整时长不可知”，不得宣称现场总时长。
5. 事件窗口必须有可用人脸，低质量占比高时降级。
6. 左右分屏指标必须对应各自精确帧（1309/2368）。
7. 时间线块必须落在源帧范围；成片 20–40 秒。
8. 平滑不得跨镜头（逐切点重算首帧校验）。
9. 回放/对照/片尾必须标为派生，不是新发生事件；E06 `derived_from` 必须为 E03/E05。
10. 文案数值必须与 events 测量一致（占位符由 `storyboard.py` 填入），不得出现旧“99.1% 为主结论”或“喜悦”作为成片主标签。
11. 明显观感不能主要依赖低质量帧。
12. E04 必须保留“这段不是对‘谈没谈过’的直接回答”的边界。

最终：`consistency_checks` 28 项全过；`validation_report` 44 项全过（0 warn / 0 fail）。

## 12. 测试成片与渲染

- 619 帧 / 20.63 s，1920×1080，30 fps，H.264 High + AAC 48k 立体声，faststart，`publish/V5/preview/李艺彤_微表情分析_V5测试版_排版修正.mp4`。
- 块：intro（E00+Q1，1020–1058）、E01（1204–1253）、E02（1253–1305）、E03a（1305–1335 2×慢放）、E03b（1335–1365）、E04（1439–1548）、E05（2356–2412）、compare（1309 vs 2368 定格 4.5 s）、end（1519 定格 3 s）。
- 音频：live 块用原声；慢放/对照/片尾用轻量器乐（本地合成，无 AI 语音/旁白）；每块 6 ms 淡入淡出；`tmp/v5_mix.wav` 与时间线等长（619×1600 样本）。
- 视觉：沿用 Li90Plus 的左侧渐变大字+动态条+眼嘴局部+真实曲线+底部解读+左右对照；左侧主数据改为动作指标，FER 小字参考；底部文案由 `configs/v5/storyboard.json` 模板+实测占位符渲染，渲染函数不写文案。
- 无顶部标题/导航；无模型调试/错误讲解/卡黄故事；没有出现黄婷婷的视频/读数。

## 13. 已知限制

- 单视频、单人物、小样本；无人工情绪金标；不做旧 FER 准确率宣称。候选观感是规则+编辑，未训练复杂情绪分类器，不输出“苦笑 70%”等伪概率。
- 无自动 FACS/AU 模型；MediaPipe 的 cheekSquint 不可用；眼周/面颊同步只能部分回答；手部动作仅前轮人工复核。
- 无 ASR/自动说话人分离；D1–D7 词界为近似；D4 声源不确定；D2 词序有并存版本；D6“但是”仅见旧稿/原字幕，音频未确认；成片文案避开“但是”。
- 43.87 秒切近景后闭眼继续，但完整现场时长不可知；30 fps 限制小于 33 ms 的精确时序；慢放只是回放，不能当作新发生动作。
- 测试片只覆盖 34–52 s 与 78–81 s；未重新分析 0–34 s、52–78 s、81–90 s 以外或完整 477 s 视频；未渲染完整 4 分钟新成片。
- 本轮没有新装 OpenFace/Py-Feat/LibreFace/HSEmotion，也没有编造它们的准确率；后续需要独立环境+人工标注评估。
