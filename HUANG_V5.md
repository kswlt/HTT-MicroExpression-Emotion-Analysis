# 黄婷婷 95.57 秒短片 · V5 重做

日期：2026-12-17。对象：黄婷婷《后会友期》访谈节选；旧 V3 成片 `publish/V3/黄婷婷_表情细读_V3.mp4` **完整保留，未覆盖**。本轮按用户选择，用 V5 证据优先方法重做同一条 **2867 帧 / 95.57 秒**短片。

## 先看

- **V5 成片**：[黄婷婷_表情细读_V5.mp4](publish/V5_Huang/黄婷婷_表情细读_V5.mp4)（2867 帧 / 95.5667 s / 1920×1080 / 30 fps / H.264 High + AAC 48k 立体声 / faststart / 32.9 MB）
- **运行数据**：[output/V5_Huang/20261217_0805_huang/](output/V5_Huang/20261217_0805_huang/)
- **模型审计**：[model_audit_huang.md](model_audit_huang.md)（[JSON](model_audit_huang.json)）
- **方法**：[docs/v5_huang/METHODOLOGY_HUANG.md](docs/v5_huang/METHODOLOGY_HUANG.md) · **验收**：[docs/v5_huang/ACCEPTANCE_HUANG.md](docs/v5_huang/ACCEPTANCE_HUANG.md)
- **校验**：[validation_report.json](output/V5_Huang/20261217_0805_huang/validation_report.json)（36/36 通过）· [consistency_checks.json](output/V5_Huang/20261217_0805_huang/consistency_checks.json)（21/21 通过）· tests 8/8 通过

## 与旧 V3 的关系

- **时间线完全沿用 V3**：同一 10 个 cut、5 段回放（4×/4×/2×/4×/2×）、2867 帧、95.5667 s；71 个短句节点、28 张长卡保持 V3 的已经验收叙事。
- **音轨沿用 V3 已验收混音**：原声 + 慢放器乐；没有重制音轨，也没有 AI 配音；V5 重画的是数据层、证据层与两张 FER 主位卡片。
- **旧 V3、旧 V2、旧 Li 数据均未改动**；新内容放在 `publish/V5_Huang/`、`output/V5_Huang/`、`scripts/v5_huang/`、`configs/v5_huang/`、`docs/v5_huang/`。

## 改了什么（V5）

1. **左侧主面板**：旧 V3 的七类 FER 分布 → **7 条动作指标**（嘴角上提、眼周收紧、双唇压紧、闭眼、下颌张开、眉间收缩、左右差异），0–100=系数×100；FER 降为小字 top-2 参考（hybrid 默认；也支持 actions/fer 模式）。
2. **两张 FER 主位卡改写**：
   - 923 帧：“嘴角收了，喜悦分没动” → **“嘴角收了，FER 参考几乎没动”**；写清 **0.956 → 0.290 → 0.915**、23 帧（0.77 秒）；FER 参考几乎不动。
   - 1211 帧：“右边的‘中性’，听着却有些无奈” → **“FER 参考说中性，声音里却有分量”**；动作上她近乎闭眼、嘴角平，声音/手势才听出分量。
3. **修正一个旧数字**：V3 文案“后一句原声低约 2 分贝”在 V3 音轨分段 RMS 重测为 **−15.37 vs −16.59 dBFS，约 1.2 dB**；V5 改文案为 1.2 dB，并写进 `H07`。
4. **V5 结构化证据**：10 个事件 `H01–H10`（`events.json` / `interpretations.json`），包含实测、支持点、替代解释、局限、FER 冲突与派生关系；`event_ranking.json` 仅作内部排序，不是情绪概率。
5. **V5 数据/校验**：人物基线 7 状态、逐帧 raw/平滑、双峰拆分、9 帧 raw 闭眼、FER 负例、低质量门控、成片时间线、证据帧/对照图/曲线、一致性 21 项与媒体 36 项。
6. **不把 FER 当主证据**：V5 成片左侧主数据是动作；FER 只作小字参考。旧 V3 的七类 FER 主面板不再作为 V5 呈现方式。

## 关键实测

| 事件 | 原片时间 | 实测 | V5 读法 |
|---|---|---|---|
| H01 “对” | 30.53–31.30 s；峰 30.77 s | 嘴角峰 **0.956**（raw）；eyeBlink 峰 0.73；下颌 0.055；press 0.132；FER 参考喜悦 99.92% | **明显笑意（笑到闭眼）/接住玩笑的“对”**；下巴/笑与低头同现；不能证明“真开心”或“答应去第二季” |
| H02 “也不是” | 31.33–31.90 s；峰 31.53 s | 嘴角峰 **0.915**；trough 0.290（31.33 s）；下颌 0.223；press 0.040；FER 100% | **明显笑意（笑开）/抬头说“也不是”**；与 H01 形成“收口→再笑开” |
| H03 双笑对照 | 923 / 940 / 946 帧 | 0.956 → 0.290 → 0.915；峰间隔 **23 帧（0.767 s）**；FER 99.92→99.95→100 | **两次笑开，中间收口**；FER 看不到这个谷；“对/也不是”不是同一口气 |
| H04 “不联系了”长闭眼 | 40.13–40.40 s（1204–1212） | 9 帧 raw eyeBlink **0.700–0.821**；EAR 0.016–0.060；嘴角≈0；FER 参考中性 99.64% | **长闭眼（紧绷）**；声音/手势/语境才支撑“吃力”，FER 中性不能否定；已标 `fer_conflict` |
| H05 两次闭眼对照 | 921 vs 1204 帧 | 921：eyeBlink 0.717、EAR 0.041、嘴角 0.950；1204：0.793、0.027、0.000；FER 99.81% vs 99.64% | **同样闭眼，嘴角不同**；闭眼本身不是情绪 |
| H06 “我有了，好像” | 32.0–34.5 s；约 32.93–33.40 | 源片音频活动 ≈0.47 s 间隙；b06（998–1002）5 帧轻闭眼；嘴角≈0；FER 以中性为主 | **停顿/找词**；主要在声音/语境，不在脸；“好像”是留余地，不等于撒谎 |
| H07 两遍“算了吧” | 49.47–51.40 s | V3 音轨 RMS 第一遍 −15.37、第二遍 −16.59 dBFS（≈−1.2 dB）；嘴角 0–0.01、browUp 0.39；无强动作 | **重复/收尾**；旧“2 分贝”已改 1.2 dB；脸上不足以独立判“低落” |
| H08 “别人那儿” | 60.4–62.9 s；b12 1832–1837 | b12 6 帧 eyeBlink 峰 0.565；嘴角≈0；FER 中性为主；V3 人工读“视线落下” | **垂眼/思索**；只有眨眼是自动动作，视线/手势未自动跟踪 |
| H09 FER 厌恶高分负例 | 1158 / 1454 帧（38.60 / 48.47 s） | FER 厌恶 61.44% / 60.07%；smile 0；browDown 0.064 / 0.007；press 0.013 / 0.005；两帧 qok | **FER 参考与动作/语境不一致**；不能说她“厌恶”；旧 V3 用“凝重/纠结”也比“厌恶 60%”克制 |
| H10 “纸笔笑” | 695–703 帧；峰 697 | raw smile 0.657，但 facePx **40.2**、yaw −53.3°、**qok=False** | **低质量帧，只作语境，不作主证据**；V3 旧版也不显示该帧 FER 数值 |

## 数据/证据

- 表格：`raw_metrics.csv`（旧 2122 帧逐字节复制）、`raw_fer_scores.csv`、`face_quality.csv`、`audio_features.csv`（2122 行×30fps）、`baseline.json`、`temporal_features.csv`、`smile_events.json`、`events.json`、`interpretations.json`、`event_ranking.json`、`timeline.json`。
- 音频/对话：`audio_summary.json`、`dialogue_alignment.json`（46 条 SRT，成片/源片双时间映射；approximate）。
- 审计：`model_audit_huang.md/json`（11 帧独立 FER 重算，raw happy/disgust 与缓存差 0.0000pp；`fer.onnx` 截断前缀；质量/低质量/素材分布）。
- 证据：`keyframes/` 43 张（H03 三角、H05 双闭眼、H09 双负例等）、`crops/` 27 张脸/眼/嘴、`comparison/H03_dui_yeshi_smiles.jpg`、`comparison/H05_dui_vs_bulianxi_closes.jpg`、`curves/` 3 张。
- 基线（7 状态，无回退）：quiet_listen 59、ordinary_answer 591、stable_neutral 297、big_laugh 35、head_down 22、frontal 197、profile 430 帧。
- **FER 审计发现**：源片 2122 帧中 valid 1527、qok 1195、lowq 332、未入镜 589；成片 2867 行中 464 行未入镜/他人、418 行低质量、6 行目标内缺测；与 V3 验收记录一致。
- **FER 分布**：有效帧最高类 中性 1341（87.8%）、喜悦 110（7.2%）、惊讶 51（3.3%）、厌恶 25（1.6%）——只是外观分类，不是心理占比。

## 边界

- 本轮**没有安装/测试**新的 AU/情绪模型；仍是现有 MediaPipe 动作/几何 + OpenCV Zoo FER 参考 + 编辑候选；不声称更准，不输出心理百分比。
- 无 ASR/声纹/自动说话人分离；台词、说话人来自 V3 原字幕/前轮听校；46 条 SRT 是成片时间线，源片映射取首个出现帧；词级 approximate。
- 原片音轨含现场音乐，VAD 活动度约 98.5%，全片只检出 2 个 ≥0.133 s 的停顿；**停顿检测不可靠**；“约半秒”只用源音频活动窗近似，不能当精确静音时长。
- 手势/视线来自旧 V3 读片；V5 未自动跟踪；`cheekSquint/noseSneer` 为数值地板，不能确认 AU6/AU9。
- `H04` 9 帧按 raw eyeBlink≥0.69；平滑到 1213 仍略高。`H01` raw 峰 0.956；平滑峰在 921 为 1.0（过冲）——报告与卡片统一用 raw 峰 0.956。
- 95.57 s 成片仍是 V3 叙事；V5 只重做数据层/两张 FER 主位卡/数字修正，不等于重新写了 28 张卡的每一句。保留的 26 张卡是编辑读解，不是模型输出。
- 旧 V3 成片、V2 视频与本机旧文件未删除/未覆盖。

## 运行

```powershell
.venv/Scripts/python -m scripts.v5_huang.pipeline analyze
.venv/Scripts/python -m scripts.v5_huang.pipeline render
.venv/Scripts/python -m scripts.v5_huang.pipeline validate
.venv/Scripts/python -m unittest tests.v5_huang.test_core -v
```

依赖同 V5：现有 `.venv`（numpy/scipy/OpenCV/Pillow/matplotlib），无新包。源片/旧测量/旧 V3 混音需要在本机（未进 Git 的大素材）；仓库已含 V5 结果与成片，可直接看。
