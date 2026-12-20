# 黄婷婷 V3.5 姿态质量门控与验证

## 数据范围和来源

本轮使用已确认原始节目，源 SHA-256 `82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`，片段为原片 12:50.00–14:38.68（帧 19,250–21,966，2,717 帧，25 fps）。新分析数据在 `outputs/huang_v35e/`；运行清单记录脸、宏表情、光流、同框人物、音频来自可校验的既有上游，姿态因质量门控代码改变而重新计算，Stage1–3 在新目录运行。旧版没有被覆写。

## 观测质量复核

- 2,717 帧均有目标轨 `target_focus` 的 face 记录，其中 2,704 帧脸检测和质量门通过，13 帧以 `large_profile` 为原因标无效；另有 2 帧因手部投影屏蔽，未进入 Stage1 有效观测。因此 Stage1 有效观测为 2,702/2,717。记录完整不等于检测有效覆盖 100%。
- 每个脸记录含 52 个 MediaPipe Blendshape 通道，但没有 FACS AU 字段、AU 权重或 AU 推理。准确表述是“本版本没有 AU 通道”，不是“AU 有全片有效覆盖”。Blendshape 不作为 AU 使用。
- 姿态网络每 5 帧采样，2,717 帧内 544 个 pose 样本；有手部关键点的身体样本为 42，双侧合计 44 个检测（左 28、右 16，可能同帧双手），Stage1 可计算手速的帧为 31。低密度采样不支持帧级手部速度结论。
- 全部 2,717 个观测的人物 ID 均为 `target_focus`。这验证当前专项数据键保持一致；没有人工身份标签，不能据此估计跨镜头身份准确率。

## 姿态缺陷与改动前后

在源时间 13:24.60–13:33.40（每秒 5 次的姿态轨道）出现 33 个左肘投影角低于 20°的样本，最小 0.23°。13:24.60–13:25.60 画面中可见左手抬至本人耳侧/头发；此时旧姿态数值却连续报 0–12°。由于单机位 2D 投影或关键点塌缩都可能导致极端角度，不能判定真实关节角。

新增 V3 专用 `gate_pose_quality()`：低于 20°的二维肘角置为 null，并写入侧别质量原因；不修改腕部轨迹、脸部有效标记、声音状态或其他姿态量，也不把缺测填为零。门槛是保守的观测质量门，不声称这是精确的人体解剖界限。

可复现对照见 [姿态门控 benchmark](../outputs/huang_v35e/pose_gate_benchmark.json)：左肘有效角 313→280（33 个低角样本转为缺测），右肘 299→299；脸部有效帧 2,702→2,702，手速帧 31→31；人物 ID、说话状态和所有 184 个事件的 ID、边界及角色均保持一致。事件数量没有下降，也不代表动作识别准确率提高。

![旧版与门控版相同时间的画面](huang_v35_posegate_comparison.jpg)

![Stage4 在 13:25 的真实数据渲染帧](huang_v35_stage4_frame_1325.jpg)

门控后 UI 在样例 13:25.00 展示“左不可用 / 右 167°”，同框抬手动作和原事件区间仍保留；原画面、两位同框人物及转录语境仍完整，没有用 0°替代缺测。面板数值是二维姿态模型估计，不证明三维关节角。

## Stage2 事件分布与抬手片段

Stage2 的 184 条原子事件中，47 条 `candidate`、111 条 `context`、26 条 `confounded`。按指标计数：blink 79（全部 context）、flow 18（16 confounded、2 context）、jaw 15（全部 context）、yaw 14、pitch 12、speech_pause 12、smile 7、browUp 7、roll 6、browDown 4、press 3、left_proximity 3、arm_span_ratio 2、torso_lean_deg 1、hand_speed 1。上述为事件产出分布，不是准确率或人工真值统计。

在原片约 13:24.6–13:33.4 可见的两次左手到耳侧/头发动作附近，Stage2 保留 left_proximity 原子事件约 0.8 秒和 0.2 秒、一个 0.8 秒 hand_speed 候选及两个 arm_span_ratio 候选；系统没有产出“整理头发”语义分类，且 proximity 只代表二维接近本人脸部投影。这个片段说明当前身体/手部轨可提示运动，但动作语义和真实接触均未识别。更多手部/腕部事件及人员归属仍需有人工时码标注的正负片段验收。

## 语音状态与转录边界

- faster-whisper 本地尝试记录显示 `device=cuda`、返回码 0；ASR 产生 39 段带时间戳中文转录，Silero VAD 产生 13 个全局语音区间。转录均标为 `review=pending`，说话人均 unknown。
- Stage1 的 2,717 帧语音轨中，2,534 帧处于全局 VAD 活动；2,482 帧的目标说话状态仍为 unknown，52 帧仅为 `possible_av_sync` 口型/音量相关性复核线索，183 帧无全局语音。所有 speaker 字段 2,717 帧均是 unknown。
- 混合音轨有多人轮流发言，VAD 的全局语音不能归属黄婷婷；`possible_av_sync` 也不是说话人识别。本轮没有人工核听，没有声纹归属，也没有声称转录文本正确。要验证 ASR 字错、目标人物说话误判或停顿真值，仍需要人工核听/标注。

本地 video-understanding 工具要求将本机路径上传后再处理；为遵守离线分析约束，本轮没有把包含可识别人物的素材传出本机。音轨同步通过 FFmpeg 对齐工具验证不等于人工亲耳听审。

## 可重复检查和边界

```bash
.venv/bin/python scripts/benchmark_huang_pose_gate.py outputs/huang_v34c outputs/huang_v35e outputs/huang_v35e/pose_gate_benchmark.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine
node --test tests/behavior_engine/compare_page.test.cjs
```

本报告的准确率/召回率、AU 识别质量、ASR 字错率、语音停顿正确率、人物身份准确率仍标为未验证，因为没有独立人工逐帧真值。现阶段只验证特定异常值门控、源数据一致性、事件边界不回归、导出媒体解码和原声时间对齐。全片新版导出与媒体检查见 [V3.5 暖白全片交付](HUANG_V35_DELIVERY.md)。
