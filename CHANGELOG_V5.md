# V5 修改记录

日期：2026-12-17。范围：李艺彤 90 秒素材的 34–52 秒核心段与 78–81 秒对照段。旧项目/旧成片保留，不覆盖。

## 新增

- `scripts/v5/`：`config.py`、`data.py`、`baseline.py`、`temporal.py`、`smile_analysis.py`、`audio_analysis.py`、`audio_mix.py`、`model_audit.py`、`interpretation.py`、`event_ranking.py`、`consistency.py`、`storyboard.py`、`evidence.py`、`renderer.py`、`validation.py`、`pipeline.py`。
- `configs/v5/`：`analysis.json`、`models.json`、`thresholds.json`、`colors.json`、`layout.json`、`typography.json`、`rendering.json`、`storyboard.json`。
- `tests/v5/test_core.py`（9 项不变量，含动作条与标签列不重叠的排版回归）。
- `output/V5/20261217_0450_li_core/`：
  - 原始/派生：`raw_metrics.csv`、`raw_fer_scores.csv`、`face_quality.csv`、`audio_features.csv`、`baseline.json`、`temporal_features.csv`、`smile_events.json`、`events.json`、`interpretations.json`、`event_ranking.json`、`timeline.json`、`consistency_checks.json`、`validation_report.json`；
  - 审计/音频：`model_audit.md`、`model_audit.json`、`audio_summary.json`、`dialogue_alignment.json`；
  - 视觉证据：`keyframes/`（30 张五阶段全帧证据）、`crops/`（18 张脸/眼/嘴）、`comparison/E03_1309_vs_E05_2368.jpg`、`curves/core_34_52.png`、`curves/contrast_78_81.png`。
- `publish/V5/preview/李艺彤_微表情分析_V5测试版_排版修正.mp4`（619 帧、20.63 秒、1920×1080、H.264/AAC、faststart；旧排版文件在本机被播放器占用，未覆盖）。
- `docs/v5/V5_INITIAL_AUDIT.md`、`methodology.md`、`model_audit.md`、`CHANGELOG_V5.md`、`ACCEPTANCE_V5.md`、`requirements-v5.txt`。
- `LICENSES/`（OpenCV Zoo Apache-2.0 文本与模型来源说明）。
- `.gitignore`（不提交大体积原片/旧成片/venv/tmp；V5 测试片与证据保留）。

## 修改的旧逻辑（仅 V5 新代码内）

- 左侧主数据：旧版“七类 FER 分布主位” → V5 `hybrid` 模式“7 条动作指标主位 + FER 小字参考”；仍支持 `fer`/`actions` 三模式。
- 复杂笑容判定：旧版靠编辑观察“先闭眼后微笑” → V5 结构化时序（眼→笑滞后、10–90% 上升、峰值、press 前/峰值/尾段、jaw、FER 冲突、跨镜/切镜），并输出候选+证据+替代解释+局限。
- 质量门控：V5 将 facePx<60 或 |yaw|>40° 作为“慎读”，隐藏数值；切镜/未入镜不沿用前值。
- 音频：新增 RMS/F0/VAD/停顿与对话对齐，D3 细化到 42.13–42.93 s；第二次闭眼 42.833 s 与句尾重叠约 0.10 s，不再写“问完才闭眼”。
- 成片结构：新增约 20.6 秒测试片，含 E00 问题前笑、E01 短闭眼、E02 切镜前长闭眼、E03 慢放复杂笑意、E04 带笑自述/摆手、E05 笑开对照、E06 定格对照、片尾回到原话；全部使用新测量值。
- 文案：从 `storyboard.json` 模板 + events 实测占位符生成；渲染函数不写文案；观感词为编辑候选，不伪装成自动分类概率。
- 排版修复：动作条起点从 x=160 右移到 x=186（条宽 124），避免 4 字标签（嘴角上提/眼周收紧/双唇压紧/眉间收缩/左右差异）被条填充遮住；新增 `test_action_bars_do_not_overlap_labels` 回归检查，重渲染并重新校验。

## 保留 / 未修改

- `scripts/focus/`、`scripts/v3/`、`scripts/second_cut/` 等旧脚本保留；旧 `publish/Li90Plus`、`Li4`、`Li90`、`LiAsk`、`V2`、`V3`、`卡黄问答` 均未覆盖。
- 原始 `input/`、`output/20261216_*`、下载原片、PDF 未修改。
- 旧 FER 缓存 `publish/Li90Plus/scores.npy` 与逐帧 CSV 未改；V5 仅读取。

## 未完成 / 实验性

- 未安装或实测 OpenFace/Py-Feat/LibreFace/HSEmotion；不声称其准确率；本轮以 MediaPipe 动作/几何为主、FER 辅助。
- 无自动 FACS/AU 识别；`cheekSquint/noseSneer` 近乎 0，AU6/AU9 未确认；手托下巴/摆手未自动跟踪。
- 无 ASR/自动说话人分离；D1–D7 为前轮听校/原字幕 + 音频活动边界细化，词级 approximate；D4 说话人不确定；D2 词序并存；D6“但是”未被音频确认（成片文案未使用“但是”）。
- 测试片只覆盖 34–52 s + 78–81 s；未重做完整 4 分钟新成片；未重做 0–34 s、52–78 s 的诊断。
- 事件重要性评分/候选观感是规则+编辑决策，未做人工标注训练与统计校准；`importance_score` 不是情绪概率。
- GitHub 方面：大体积原片/旧成片因 GitHub 单文件限制、版权与体积原因不进入 Git；保留在本机，README 已说明。测试片与 V5 核心数据/证据进入 Git。
