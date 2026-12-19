# Behavior Engine V2.0 · 阶段一工程审计与架构说明

> 审计日期：2026-12-19　范围：`Kahuang-source/`（Git 仓库，当前主线）。`Kahuang-V54/` 仅作为本地模型/素材副本与运行产物参考，不直接修改。

## 1. 现有系统盘点

### 1.1 代码与产物分布

| 模块 | 路径 | 当前职责 | 状态 |
|---|---|---|---|
| 旧单目标提取 | `scripts/extract.py` | MediaPipe Face Landmarker 478 点、52 blendshape、头部姿态、光流、局部动作指标；输出 `metrics.csv` / `xyz.bin` / `rotation.bin` / `meta.json` | 稳定，V2 复用的算法核心 |
| 旧复核与发布 | `scripts/run.py`、`scripts/build.py`、`scripts/report.py`、`scripts/media.py`、`scripts/serve.py`、`viewer/` | 外部 shots 文件驱动的单人物测量、人工 review 渲染、旧版 HTML 查看 | 稳定但强绑定旧工作流 |
| V5 李艺彤 | `scripts/v5/`、`configs/v5/`、`tests/v5/` | 人物基线、同镜头 Savitzky-Golay 平滑、眨眼/微笑/压唇事件、音频能量 VAD、HSEmotion B2 推理、证据/曲线/成片渲染 | 已验证，测试存在 |
| V5 黄婷婷 | `scripts/v5_huang/`、`configs/v5_huang/`、`tests/v5_huang/` | 第二套 V5 证据流程与成片复现 | 已验证，测试存在 |
| V6 四阶段 | `stage1_cv_extract.py`、`stage2_spot_and_pack.py`、`stage3_astra_reason.py`、`stage4_build_report.py`、`scripts/v6/`、`configs/pipeline.yaml`、`tests/v6/` | 自动切镜、质量门控、按 shot 平静帧基线、`raw/delta/vel/smooth`、说话掩码、HSEmotion 宏表情、OAO 尖峰、3 秒合并、5–10 秒证据包、Astra 标准/Batch、Markdown 报告 | 本次新增；单测 + 合成视频 stage2–4 跑通；真实视频 stage1 未实跑（环境缺 mediapipe） |
| 模型 | `models/face_landmarker.task`、`models/fer_v3.onnx`；HSEmotion B2 在 `../Kahuang-V54/models/enet_b2_7.onnx` | 本地模型 | 存在；当前 Linux Python 缺 `mediapipe` / `onnxruntime` |
| 旧输出 | `output/V5/...`、`output/V5_Huang/...`、`publish/...` | 历史分析与成片产物 | 只读保留，不覆盖 |

### 1.2 现有四阶段数据流（V6）

```text
视频文件
  │
  ▼  stage1_cv_extract.py
自动切镜 / MediaPipe 478+52 / 质量门控 / HSEmotion B2 / 音轨 VAD 或张嘴度回退
  ├─ outputs/<video>/stage1/frame_metrics.csv   （宽表：raw_* / delta_* / vel_* / smooth_* / macro_* / speech_mask）
  ├─ outputs/<video>/stage1/baseline.json       （按 shot_id 的平静帧中位数）
  ├─ outputs/<video>/stage1/shots.json
  └─ outputs/<video>/stage1/manifest.json       （源哈希/配置哈希/模型哈希 -> 缓存命中）
  │
  ▼  stage2_spot_and_pack.py
未平滑 delta/vel 的 Onset→Apex→Offset 尖峰 / 说话权重 / mismatch_flag / 3s 合并 / 2.5s 扩窗
  ├─ outputs/<video>/events/clip_XXX.mp4
  ├─ outputs/<video>/events/oao_strip_XXX.jpg
  ├─ outputs/<video>/events/event_XXX.json
  └─ outputs/<video>/events/events_index.json
  │
  ▼  stage3_astra_reason.py
固定 Prompt + JSON Schema / 标准或 Batch API / token 与 video_read_call 审计
  └─ outputs/<video>/astra_results/result_XXX.json (+ requests/batch 文件)
  │
  ▼  stage4_build_report.py
聚合 / 折叠假阳性
  └─ outputs/<video>/report.md
```

### 1.3 已确认实现的能力

- **真实时间轴**：V6 目前使用 `time_sec = frame_index / fps` 的 CFR 假设；`ffprobe` 读取元数据，但尚未保存逐帧 PTS，也未处理 VFR。
- **切镜**：V6 有自动直方图+像素差切镜，输出 shot 列表并重置光流/跟踪状态；旧 `extract.py` 依赖外部 shots 文件。
- **单目标面部动作**：478 点、52 blendshape、头部姿态、面部光流、表情动作代理系数；质量门控（缺脸/侧脸/模糊/小脸）。
- **人物追踪/多人物**：**缺失**。V6 默认单人脸；没有 YOLO/ByteTrack 的 person_id/track_id/bbox 序列，也没有跨镜头身份策略。
- **局部光流**：旧 `extract.py` 只有对齐后的 Farnebäck 整脸/眉/眼/嘴区域光流；**没有 DIS/TV-L1 全量扫描，也没有 RAFT-Small 复核**。
- **人体姿态/手势**：**缺失**（无姿态关键点、肢体动作、手部接触、手势）。
- **音频/对话**：V6 有能量 VAD 与张嘴度回退生成全局 `speech_mask`；**没有 ASR、说话人分离、person_speech_mask、F0/语速/openSMILE/Parselmouth**；`speech_mask` 只是全局音轨活动。
- **宏表情**：HSEmotion B2 七类概率已接入，但被限定为窗口 `macro_context_hsemotion`，没有误用为微表情标签。
- **事件与证据**：V6 有基于固定阈值的完整 OAO 尖峰、3 秒间隔合并、`mismatch_flag`、L0（OAO 图）+ L1（5–10 秒原声 clip）+ 少量元数据；**没有 AtomicEvent/EventCluster 两级协议、没有缺边/截断/多峰候选、没有时序图谱、没有 L2/L3 多尺度证据**。
- **推理**：V6 仅支持云端 GPT-6.3 Astra 标准/Batch API（带 `--dry-run`）；**没有本地规则引擎、本地 LLM/VLM 适配器、Codex 文件桥接和 ModelRouter**。这违反 V2“云端大模型不得成为系统正常运行必要条件”的原则，V2 将改为规则引擎默认、云端配置强制关闭。
- **报告**：V6 输出单一 `report.md`，有折叠假阳性；**没有 `report.html`、`timeline.json`、`observations.json`、`assessments.json`、`rejected_events.json`、人工标注界面**。
- **工程化**：V6 有 YAML 配置、stage1 缓存、逐阶段落盘、单元测试；**缺少统一断点续跑/缓存框架（已在新 V2 core 开始实现）、统一数据版本、Stage 错误隔离、消融实验、benchmark**。

### 1.4 可复用模块清单

| 可复用资产 | 复用方式 | 目标阶段 |
|---|---|---|
| `scripts/extract.py` 的 MediaPipe 指标计算 | 保留算法，抽出稳定适配器，增加 PTS、质量/遮挡/模糊字段 | Stage1 face |
| `scripts/v5/temporal.py` 的 Savitzky-Golay/同镜头 run 逻辑 | 作为 `smooth_*` 可视化轨参考，不能用于检测 | Stage1 feature tracks |
| `scripts/v5/audio_analysis.py` 的能量 VAD 逻辑 | 升级为 Silero VAD 优先，保留能量 VAD 作 CPU/无模型回退 | Stage1 audio |
| `scripts/v6/hsemotion.py` + `../Kahuang-V54/models/enet_b2_7.onnx` | 保留为窗口级宏表情辅助 | Stage1 macro_expression |
| `scripts/v6/events.py` 的 OAO 形态检测/速度差分思路 | 扩展为支持不完整/截断/多峰候选与统一 Trigger 接口 | Stage2 triggers |
| `scripts/v6/feature` 的 quality_gate/baseline 思路 | 升级为五类多层鲁棒基线（Person/Shot/Rolling/Speech/Non-speech） | Stage2 baseline |
| `scripts/v6/media.py` 的 ffprobe/切镜/裁剪/OAO 拼接 | 抽离通用媒体工具，切换真实 PTS 时间轴 | Stage1 video / Stage2 evidence |
| `scripts/v6/report.py` 的 Markdown 报告结构 | 扩展 HTML/JSON 输出与状态体系 | Stage4 |
| `scripts/v6` + Astra 四阶段脚本 | 保留兼容入口；V2 新引擎不依赖 Astra，可将其作为可选外部导入器 | 兼容层/迁移 |

## 2. 主要问题与重构必要性

1. **数据协议不统一**：V5 用 `events.json`/`temporal_features.csv`，V6 用 `frame_metrics.csv` + 简化 `event_xxx.json`，字段、时间轴和状态语义不一致；没有 schema 版本和来源引用标准。
2. **时间轴不符合 V2 要求**：V6 使用 `frame/fps`，对 VFR 视频会产生漂移；所有事件、证据和音频对齐必须改为真实 PTS 秒。
3. **检测逻辑硬编码**：阈值和合并策略在单一 `events.py` 中，Trigger 不可插拔，固定 3s 合并会破坏原始事件边界。
4. **证据层次不完整**：没有 L2/L3 语境、共享证据引用协议、上下文包和来源系统。
5. **推理强耦合云端**：V2 需要独立的规则/本地模型/Codex 文件桥，全部可关闭；路由基于可验证质量而非模型自报置信度。
6. **多模态空白**：缺少人物追踪、姿态/手势、ASR/声门/声学特征、person 级说话状态及多人物交互。
7. **资源管理空白**：没有 ModelManager，8GB 显存下多个模型可能同时驻留；没有显存降级和峰值记录。
8. **测试/评估空白**：仅有功能单测；没有 benchmark 指标、消融开关和抽样漏检流程。

## 3. V2 目标架构

```text
behavior_engine/
├── configs/default.yaml              # 已实现：V2 全量配置默认值
├── core/
│   ├── schemas/                      # 已实现（阶段二）：统一数据协议 v2.0
│   ├── interfaces/                   # 已实现：Trigger / Reasoner / Perceiver
│   ├── registry.py                   # 已实现：组件注册表
│   ├── pipeline.py                   # 已实现：上下文/阶段执行/错误隔离
│   ├── cache_manager.py              # 已实现：指纹、manifest、断点续跑
│   ├── config.py / io.py / logging.py# 已实现：配置/持久化/JSONL 日志
├── adapters/legacy_v6.py             # 已实现：旧 V6 产物 -> V2 协议桥
├── stage1/
│   ├── video/ (PTS/切镜/质量)         # 下一阶段：真实 PTS 时间轴与媒体探测
│   ├── tracking/ (YOLO+ByteTrack)    # 下一阶段
│   ├── face/ (MediaPipe + 可选 OpenFace)
│   ├── optical_flow/ (DIS 主扫描 + RAFT-Small 复核)
│   ├── pose/ (RTMPose-S / MediaPipe Pose)
│   ├── hands/ (MediaPipe Hands)
│   └── audio/ (Silero VAD / faster-whisper / 可选 pyannote / TalkNet / openSMILE / Parselmouth)
├── stage2/
│   ├── baseline/                     # 五类多层基线
│   ├── triggers/                     # 独立 Trigger 实现
│   ├── clustering/                   # AtomicEvent -> EventCluster（保留边界）
│   ├── event_graph/                  # TemporalEventGraph
│   └── evidence/                     # L0-L3 共享引用证据包
├── stage3/
│   ├── rule_engine/                  # Level 0 默认规则引擎
│   ├── context/                      # 语境检索
│   ├── reasoners/                    # Level 1/2 本地模型适配器
│   ├── validators/                   # Codex 结果校验
│   ├── router.py                     # 基于证据质量/覆盖率/一致性的路由
│   └── codex_bridge/                 # review_queue 文件接口
├── stage4/
│   ├── reports/ (MD/HTML)
│   ├── timeline/ (timeline/observations/assessments/rejected)
│   └── visualization/                # 播放器/曲线/叠加/标注
├── models/                           # 本地模型登记（不盲目提交大模型）
└── tests/benchmarks/scripts
```

**原则**：`behavior_engine` 是系统主体；所有推理模块实现同一 `Reasoner` 接口；`cloud_api_enabled` 强制为 `false`（`core/config.py: ensure_cloud_disabled` 会拒绝启用），规则引擎在零模型/零 API 条件下必须输出基础报告。

## 4. 当前已落地的 V2 阶段一/二代码

- `behavior_engine/core/schemas/`：`TimeRange`/`BBox`/`EvidenceRef`/`DataVersion`、`VideoMeta`/`Shot`/`PersonTrack`/`FaceObservation`/`FlowObservation`/`PoseObservation`/`HandObservation`/`AudioFrameFeature`/`TranscriptSegment`/`MacroExpression`、`AtomicEvent`/`EventCluster`/`TemporalEventGraph`、`EvidencePack`/`ContextBundle`、`Observation`/`Assessment`/`CounterEvidence`/`EvidenceQuality`/`ReasonerInput`/`ReasonerOutput`/`ReviewStatus`、`StageManifest`。
- `behavior_engine/core/interfaces/`：`Perceiver`、`Trigger`、`Reasoner` 抽象接口。
- `behavior_engine/core/config.py`、`registry.py`、`cache_manager.py`、`pipeline.py`、`io.py`、`logging.py`。
- `behavior_engine/adapters/legacy_v6.py`：将现有 `outputs/<video>/stage1 + events` 无损转换到 V2 协议，并保留原子事件边界与时间依据；旧 Astra 结果标注为 cloud-optional，不作 V2 依赖。
- `behavior_engine/cli.py`：`validate-config`、`import-v6` 最小可运行闭环。
- `tests/behavior_engine/test_core.py`：12 项协议/缓存/配置/适配器测试。

## 5. 现有功能保护策略

1. 不改动 `scripts/extract.py`、`scripts/v5/**`、`scripts/v5_huang/**`、`scripts/v6/**` 的现有行为；V2 以新增 `behavior_engine/` 并行演进。
2. 旧脚本继续作为回归基准；V6 `outputs/<video>/` 结构保持兼容，V2 产物放入 `outputs/<video>/v2/`，不覆盖旧数据。
3. V6 的 Astra 脚本保留但默认不在 V2 流程中调用；V2 配置默认 `cloud_api_enabled: false`，缺失全部模型/API 时仍可完成协议导入与规则基础报告（后续阶段接入）。
4. 每次 V2 迁移改造必须同时运行 `tests/v6`、`tests/behavior_engine` 以及旧 V5 测试（若环境依赖可用）。
