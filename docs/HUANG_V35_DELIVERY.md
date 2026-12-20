# 黄婷婷专项 V3.5 暖白交付

## 范围

原片时码 12:50.00–14:38.68，源 SHA-256 `82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`。本版沿用 V3.4 的可校验脸、宏表情、光流、同框人物和音频缓存，仅重算姿态质量门控及下游 Stage1–3；姿态轨道由每 5 帧采样的 MediaPipe pose 产生。完整数据目录 `outputs/huang_v35e/`，原版及 V3.4 均保留。

## 新成片和入口

- 短横屏语境 12:50–13:08：`publish/Huang_V35_PoseGate/short_landscape_1250_1308.mp4`
- 短竖屏语境 12:50–13:08：`publish/Huang_V35_PoseGate/short_portrait_1250_1308.mp4`
- 重点横屏动作 13:20–13:38：`publish/Huang_V35_PoseGate/short_landscape_1320_1338.mp4`
- 重点竖屏动作 13:20–13:38：`publish/Huang_V35_PoseGate/short_portrait_1320_1338.mp4`
- 全范围横屏：`publish/Huang_V35_PoseGate/full_landscape_1250_tail.mp4`
- 全范围竖屏：`publish/Huang_V35_PoseGate/full_portrait_1250_tail.mp4`
- V2/V3.5 同源时码对照：`publish/Huang_V35_PoseGate/compare.html`
- 短片验证：`publish/Huang_V35_PoseGate/verification_samples.json`
- 全片验证：`publish/Huang_V35_PoseGate/verification.json`

全片验证清单 `verification.json` 显示横屏 29,105,738 字节、1920×1080；竖屏 23,599,888 字节、1080×1920。均为 H.264/AAC、25 fps、108.68 秒，SHA-256 分别为 `2c0876916aef6aab6c5441f1c103ee6113ee2e2f20aea83436db66ad6a0ae5c5` 和 `0a0794af4568a8955a9735f3e004b214fa7ff82f933843c75b3d51f9c61cb68e`。短片全解码、全片两视频完整 FFmpeg 解码均通过。

横竖全片各在源片 770.00、824.00、874.68 秒（输出 0、54、104.68 秒）抽样，最佳偏移均为 0 秒，归一化相关系数范围 `0.9999857–0.9999895`。短片另抽查源片 770/779/786 秒和 800/809/816 秒，也全部 0 秒偏移。结果由 [短片验证](../publish/Huang_V35_PoseGate/verification_samples.json) 与 [全片验证](../publish/Huang_V35_PoseGate/verification.json) 记录。

项目原生 Stage4 全范围视频另存于 `outputs/huang_v35e/stage4/V3.mp4`，未覆盖暖白导出或历史成片。文件为 H.264/AAC、1920×1080、25 fps、108.68 秒，43,855,841 字节，SHA-256 `a40e7a73f7a8cad4a2bb021a94cdae754bda41760b46c04198c5b067b5efb98f`。完整解码通过；源片 770/824/874.68 秒对输出 0/54/104.68 秒抽样，偏移均为 0 秒，相关系数 `0.9999857–0.9999895`。详情见 [Stage4 验证](../outputs/huang_v35e/stage4_validation.json)，代表帧见 [源片 13:25](huang_v35_stage4_video_1325.jpg)。此原生 Stage4 采用项目既有 UI 样式；上文横竖暖白视频是独立的用户展示导出。

四支短片文件分别为 3,978,379、3,265,322、6,857,647、5,497,366 字节（按上述顺序），均小于 7 MB。

横屏 CPU 渲染 5:04.30、峰值 RSS 1,852,728 KB、无 swap；竖屏 4:44.70、峰值 RSS 1,947,128 KB、无 swap。时间日志见 `outputs/huang_v35e/warmwhite_landscape.time.log` 和 `warmwhite_portrait.time.log`。编码使用 libx264 CPU；V3.5 这次没有加载视觉 GPU 模型。当前机器 RTX 4060 Laptop 8 GiB；全片渲染后 `nvidia-smi` 报告约 23 MiB used，但这不能替代视觉分析阶段峰值显存采样。

补充进行了 5.48 秒本地 ASR CUDA 探针（原片 828.50 秒附近）。本机 faster-whisper 1.2.1 / CTranslate2 4.8.1、large-v3-turbo，模型加载加推理 4.312 秒；100ms 采样的设备总显存由 23 MiB 升至 2,287 MiB，随后回到 23 MiB。完整采样和机器转录保存在 `outputs/huang_v35e/perf/asr_probe.json` 与 `asr_probe_nvidia_smi.csv`。这只是短探针，不是全片 ASR 峰值上界；监控为设备级而非按进程归属。该裁切探针与全片上下文转录在断句/省略词上有差异，所有文本仍待人工听审。当前主 `.venv` 的 ONNX Runtime 可用 provider 仅为 Azure/CPU，宏表情适配器显式指定 `CPUExecutionProvider`；本轮视觉模型阶段无 GPU 推理峰值数据。

之后又对完整 108.68 秒片段以 CUDA 重放 ASR 到独立诊断文件，没有覆盖 Stage 数据。重放 7.178 秒产出 39 段 ASR 和 13 个 VAD 区间，与当前转录的文本、起止时间完全一致；100ms 设备级显存采样峰值 2,351 MiB，基线 23 MiB。原始 JSONL、显存采样 CSV 和摘要见 `outputs/huang_v35e/perf/full_asr_replay.jsonl`、`full_asr_nvidia_smi.csv`、`full_asr_replay_summary.json`。这是复现性与资源记录，不是 WER/人工真值验收；短探针与全段分段差异也说明局部裁切上下文会改变 ASR 输出。

姿态重算本身用时 39.985 秒；缓存核验、姿态、Stage1–3 命令共 52.85 秒，最大 RSS 576,024 KB，无 swap。脸/宏表情/光流/同框人物/音频来自已校验上游，没有重新加载这些模型或重跑 ASR。

原生完整 Stage4 渲染耗时 51.76 秒，峰值 RSS 997,860 KB，无 swap；计时数据见 `outputs/huang_v35e/stage4.time.log`。以上显存描述仅覆盖该轮已记录的渲染后 GPU 状态，未记录视觉模型推理期间的显存峰值。

V2/V3.5 对照页在本机浏览器实际打开。点击 13:24.60 后 V3.5 定位到片内 00:34.60，V2 定位到节目时码 13:24.60；窄屏下两视频纵向排列，同一三人场景可见。21 个本地视频、报告及数据链接均 HEAD 检查成功。桌面大窗口并排布局未实测。

## V3.5 的可复用改动

左肘二维夹角小于 20°的值现在会显示不可用并记录 `*_elbow_implausible_2d_angle`，不填零。该门控降低姿态投影/关键点塌缩导致的伪精确值；不能区分真实侧向投影和模型关键点错误，故没有解释为真实三维角度。短片和主 Stage4 单帧均抽查 13:25.00；数据从左侧 1.26°旧值变为缺测，右侧 167°保留，手速、抬手事件和画面继续展示。[改动前后数据与回归报告](HUANG_V35_POSEGATE_REVIEW.md) · [Stage4 代表帧](huang_v35_stage4_frame_1325.jpg) · [暖白样片对照帧](huang_v35_posegate_comparison.jpg)。

对照 benchmark 验证 33 个左肘极端二维角置为缺测，右肘值不变；人脸有效帧、手速帧、身份字段和 184 条事件的边界/角色保持不变。没有人工逐帧标注，不能称作精度提升。当前没有 FACS AU 计算或权重；ASR 39 段、13 个 Silero VAD 全局语音区间仍待人工核听，说话人 unknown。52 个 `possible_av_sync` 只是唇动与音量相关性的复核线索，不是人物级说话判断。

另运行 [目标人物音画同步审计](../outputs/huang_v35e/av_sync_audit.json)：有效脸帧 2,702，其中 2,519 帧（93.2%）全局 VAD 活跃，静音对照仅 183 帧。原有 52 个 `possible_av_sync` 帧集中在 4 个短时段；52 帧中有 50 帧的零时移秩相关高于 ±0.5/1 秒时移对照。帧相邻且高度相关，不能当作独立样本；该结果只支持时间同步线索具有一定特异性，不证明目标人物发声。线索出现在源片 812.00–812.04、830.76–832.08、833.16–833.88 秒。13:50.76–13:53.88 与 ASR “呃，女，一定要强调女子，OK，没问题”片段重叠，但该段仍 pending 且 speaker=unknown；这里只引用机器转录文本，未作听觉核验。审计脚本 `scripts/audit_huang_av_sync.py` 对齐两数据源并比较时移对照，新增两个单元测试。

人工查看原片 13:48.60–13:53.80 连续 5fps 帧：[三人原片帧表](huang_1350_av_sync_5fps.jpg)。可见右侧人物持续有口型变化；目标人物也在约 13:51.52 低头时露出笑容、口部张开。仅凭该视觉和全局混合音轨不能区分发声者、笑声反应或重叠发言；speaker 继续保持 unknown。该时段是相关性线索的冲突/歧义例，不作为确认说话人的证据。

同一 13:50–13:54 区间的非目标脸上下文每 0.2 秒采样：21 帧中有 12 帧至少检出一张其他脸，只有 3 帧同时检出两张；九帧没有其他脸记录。逐帧输出仅按 x 坐标排序，没有跨帧 peer ID。可由 `scripts/audit_huang_peer_context.py outputs/huang_v35e/peers/context.jsonl 830 834 outputs/huang_v35e/peer_coverage_1350.json` 重算。此稀疏覆盖也不足以做连续三人说话人比较。

## 检查和复现

```bash
.venv/bin/python -m behavior_engine v3 '<source.mp4>' outputs/huang_v36 --windows '<windows.json>' --macro-model '../Kahuang-V54/models/enet_b2_7.onnx' --asr-python '~/luyin/.venv/bin/python' --asr-model '~/luyin/models/large-v3-turbo' --encoder libx264
.venv/bin/python scripts/benchmark_huang_pose_gate.py outputs/huang_v34c outputs/huang_v35e outputs/huang_v35e/pose_gate_benchmark.json
.venv/bin/python scripts/audit_huang_av_sync.py outputs/huang_v35e/stage1/features.jsonl outputs/huang_v35e/audio/frames.jsonl outputs/huang_v35e/av_sync_audit.json
.venv/bin/python scripts/audit_huang_peer_context.py outputs/huang_v35e/peers/context.jsonl 830 834 outputs/huang_v35e/peer_coverage_1350.json
.venv/bin/python scripts/verify_warmwhite_delivery.py '<source.mp4>' publish/Huang_V35_PoseGate --profile v35_samples --output publish/Huang_V35_PoseGate/verification_samples.json
.venv/bin/python scripts/verify_warmwhite_delivery.py '<source.mp4>' publish/Huang_V35_PoseGate --profile v35_full --output publish/Huang_V35_PoseGate/verification.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine
node --test tests/behavior_engine/compare_page.test.cjs
```

V3 入口新增 `--macro-model`，也可用 `KAHUANG_MACRO_MODEL` 指定本地 HSEmotion ONNX 权重；相对路径从仓库根目录解析。此前模块硬编码读取相邻 `Kahuang-V54/models/enet_b2_7.onnx`，现由入口参数传入并纳入权重 SHA 清单。当前样例权重仍在相邻仓库，未复制进本项目；新检出环境需显式提供权重，缺失时会报出可操作错误。外部 faster-whisper Python 环境和 large-v3-turbo 模型路径也通过已有 CLI 参数传入。本项只改善可配置性，没有更换权重或声称提升表情/AU准确率。

经核验的全片/短片音频偏移、视频解码、编码和运行性能须以对应 JSON/计时日志为准。无 AU 真值、无 ASR 人工听审、无全片人工行为真值，因此 AU 质量、词错率、人物级说话准确率、行为准确率与召回率都未验证。离线视频理解工具会上传本机视频到远端，本轮未使用；没有声音人工核听。
