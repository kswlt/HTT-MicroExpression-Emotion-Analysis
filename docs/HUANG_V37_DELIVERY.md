# 黄婷婷专项 V3.7 复核与交付

## 本轮范围

V3.7 在既有四阶段流水线上修复一个可复现的数据门控错误，并对原片 12:50–14:38.68 全段重新运行。源片 SHA-256 为 `82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`。V3.5、V3.6 与旧成片均保留；新数据写入 `outputs/huang_v37`，新视频写入 `publish/Huang_V37_WarmWhite`。

## 确认的问题与改动

`body/hands.jsonl` 中 `proximity="overlap"` 表示手部关键点与人脸框在二维图像上的投影重叠，不是人脸遮挡判定。V3.6 的 `features.py` 把该条件当作面部无效门控：原片 13:24.60、13:25.40 两帧的人脸质量分别为 0.8165、0.7100，Face 观测本身通过质量门控，但特征、动作系数和姿态角仍被清空。

V3.7 只用面部检测自身的实测/质量状态决定面部有效性；手脸二维投影作为 `hand_face_2d_projection` 单独保留，渲染明确显示“手部投影待核”，不声称遮挡或接触。出现这种投影时，相关面部/局部运动事件会作为受干扰候选复核。姿态与手部值继续遵循各自采样有效性门控。

![V36/V37 面部质量门控对照](huang_v37_face_gate_before_after.jpg)

该修复未更改人脸检测器、姿态、手部、HSEmotion、光流或音频轨道：V36/V37 的这些上游轨道逐行一致；ASR 输出均为 39 条转录和 13 个语音区间。V37 有效面部特征由 2702/2717 帧增至 2704/2717（99.45%→99.52%）；缺少动作系数帧从 15 降至 13。恢复的是两帧已通过面部质量门控的实测观察，没有复制、插值或填零。

## V36/V37 事件对照

原片 13:24 附近被 V36 的无效帧切开的头部运动候选，在 V37 连续实测帧下合并：yaw 从 3 段变为 1 段（804.28–805.76），pitch 从 2 段变为 1 段（804.84–806.00）。该局部事件数减少来自相邻区间连续化，不是删阈值或手工改事件。全段原子事件由 184 降至 181；角色分布从 context/candidate/confounded 的 111/47/26 变为 111/44/26。其余逐行差异及输入轨道核对见 [语义回放对比](../outputs/huang_v37/replay_comparison.json)。这只是算法回归对照，不是精度提升证明。

## 新视频

- [18 秒横屏样片 13:20–13:38](../publish/Huang_V37_WarmWhite/short_landscape_1320_1338.mp4)
- [18 秒竖屏样片 13:20–13:38](../publish/Huang_V37_WarmWhite/short_portrait_1320_1338.mp4)
- [横屏完整片段 12:50–片尾](../publish/Huang_V37_WarmWhite/full_landscape_1250_tail.mp4)
- [竖屏完整片段 12:50–片尾](../publish/Huang_V37_WarmWhite/full_portrait_1250_tail.mp4)

样片人工抽帧检查：横屏 13:24.60、竖屏 13:25.40。保留全宽三人原画面与原片时码；面部 Blendshape 映射系数明确标记为非 AU/非情绪概率；身体/手部栏显示实际采样时刻或不可用；二维投影仅称“靠近本人脸部投影”，注明不能证明接触。转录标“自动识别、待人工核字”，说话人未知。

全长文件均为 H.264/AAC、25 fps、108.68 秒，横屏 1920×1080、竖屏 1080×1920。全片 FFmpeg 解码通过。原声与源片在起始、中间、结尾三个 3 秒窗口的相关系数分别约为 0.999988、0.999990、0.999986，零延迟。详细 SHA、大小、同步结果见 [完整视频验证 JSON](../outputs/huang_v37/verification/full.json)；样片见 [样片验证 JSON](../outputs/huang_v37/verification/samples.json)。

## 测试与资源

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine/test_v3.py`：20 项通过。
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest --import-mode=importlib -q tests/behavior_engine tests/v6`：79 项通过。
- 全仓库测试尝试：79 项通过、17 项旧 V5 测试因历史 `output/.../metrics.csv` 数据缺失而无法 setup；初次默认收集另遇同名 `test_core.py` 模块冲突。未改测试预期，也未生成缺失数据来绕过。
- V3.7 全段流水线墙钟 4:12.97，峰值 RSS 1,753,596 KiB，无 swap；渲染横屏 5:00.70/1,857,800 KiB，竖屏 4:39.71/1,950,184 KiB，无 swap。完整日志见 `outputs/huang_v37/full_run.time.log` 与 `outputs/huang_v37/perf/`。GPU 峰值显存未做全阶段采样，不声称已通过 8GB 显存验收。

## 未完成的人工验证

没有人工真值标注，不能报告 AU/动作/人物身份准确率。当前环境没有 LibreFace/OpenFace 的可用 AU 权重；MediaPipe Blendshape 不是 FACS AU。宏表情仍是未经校准的外观分类输出，不能用作内心情绪。39 条 ASR 和 13 个语音区间已随流水线生成，但还未逐句人工听核；说话人保持 unknown。多人混合画面无法可靠将全局语音归属到黄婷婷。样片及全片视频完成技术解码/同步检查，没有逐帧人工审片，也没有实机手机验收。请继续使用 `HUANG_MANUAL_REVIEW_TEMPLATE.csv` 补人工正负例及身份标注，再评估准确率和留出片段泛化。
