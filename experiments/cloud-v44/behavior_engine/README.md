# Behavior Engine V2.0

独立、可离线、可插拔推理的多模态行为分析引擎。当前已实现 **四阶段完整闭环、统一数据协议、规则引擎默认推理、本地模型适配接口、Codex 文件复核桥、Markdown/HTML 报告、8GB 显存 ModelManager、基准指标与消融配置**。

## 核心原则

- `behavior_engine` 是主体；大模型只是可插拔 `Reasoner`。
- 默认配置 `cloud_api_enabled: false`，`core/config.py: ensure_cloud_disabled` 强制拒绝启用付费云 API 作为必需路径。
- 无任何模型/外部分析器时，Stage1 可用 OpenCV Haar + DIS 光流 + ffmpeg 能量 VAD 回退，Stage3 规则引擎照常生成基础报告。
- 旧 `scripts/v5`、`scripts/v6`、`scripts/extract.py` 保持不变；V2 产物写到 `outputs/<video>/v2/`，不覆盖旧结果。
- 时间轴使用真实 PTS 秒；缺失值显式 `null` 不填 0；MediaPipe Blendshape 不冒充 FACS AU。
- 所有推理输出区分：直接观察事实 / 算法候选事件 / 语境解释 / 反证与其他解释 / 当前无法确定信息。

## 四阶段实现

### Stage1 多模态感知 (`behavior_engine/stage1/`)

- `video/probe.py`: ffprobe 真实逐帧 PTS、time_base、VFR 检测、分辨率、音轨、旋转；Stage1 输出全局视频质量摘要（亮度/模糊/暗帧/模糊帧比例）。
- `video/shots.py`: PTS 自动切镜 + 手动 shots 覆盖。
- `tracking/tracker.py`: YOLO+ByteTrack 适配（本地权重存在时）；OpenCV HOG + IoU 追踪回退；跨镜头保守保留独立 `person_id`。
- `face/mediapipe_backend.py`: MediaPipe 478 点/52 blendshape/头姿（安装时）；支持 `max_faces` 多人脸自动检测与跨帧 IoU 追踪；`opencv_haar` 回退；质量门控（缺脸/大侧脸/模糊/小脸）、遮挡标记、landmarks 落盘；显式 `blendshapes_are_facs=false`。
- `face/openface_adapter.py`: 可选 OpenFace FACS AU 通道（读取本地 CSV 或本地 `FeatureExtraction` 二进制），独立存储为 `facs_au`/`raw_au_*`，不混入 MediaPipe blendshape。
- `optical_flow/local_flow.py`: 128×128 对齐人脸裁切 + 平移刚性头动补偿，DIS 全量扫描（可配 TV-L1；Farneback 回退），12 个局部区域（眉/眉间/眼睑/鼻/脸颊/嘴角/唇/下巴）幅度、方向、速度、对称性、有效性；RAFT-Small 本地权重加载与候选帧对 `refine_bgr` 复核（未配置权重时显式记录不可用，不自动下载、不伪造证据）。
- `pose/pose_backend.py`: RTMPose（rtmlib 本地 ONNX 存在时）+ MediaPipe Pose 回退；躯干前倾、肩部抬升代理、头部转动代理、手臂展开/收拢、手部到躯干距离、折臂提示、关节角。
- `hands/hands_backend.py`: MediaPipe Hands；手部关键点、运动速度、是否接触面部。
- `audio/perceiver.py` + `audio/active_speaker.py`: ffmpeg 解码；Silero VAD（安装且配置本地模型时）或能量 VAD 回退；RMS、Parselmouth F0（安装时，失败回退自相关 F0）、speech_prob；全局 `speech_mask_global` 与 person 级 `person_speech_mask` 严格区分，后者仅在嘴部动作与语音活动存在充分时间相关且多人物无歧义时由启发式赋值（confidence 与 selected_person_id 落盘），否则保持 `unknown`/`null`；faster-whisper 本地模型存在时可选转录；openSMILE eGeMAPS 可选 Functionals 摘要；pyannote 本地模型可选 diarization（没有可靠人脸-声纹映射时 person 级仍保持 unknown）。
- `macro/hsemotion_b2.py`: HSEmotion B2 仅输出窗口级宏表情概率 `role=macro_context_only`；`pose/hands/macro_expression` 支持 `frame_stride` 抽帧推理以适应长视频（原视频帧与 PTS 时间轴不改变）。
- `features/store.py`: 持久化 `raw_*` / `detect_*`（轻去噪）/ `smooth_*`（可视化）三轨；优先 Parquet，无 pyarrow 自动 JSONL 并记录原因；显式 null。

### Stage2 事件引擎 (`behavior_engine/stage2/`)

- `baseline/multilevel.py`: Person / Shot / Rolling / Speech / Non-speech 鲁棒基线（median/MAD/p10/p90，reliability=min(1,n/min_samples)，样本不足不强行可信）；按特征家族过滤质量（face/flow/pose/audio），Rolling 基线基于真实 PTS 分箱滚动中位数并输出摘要统计。
- `triggers/channels.py`: 9 个统一 `Trigger`：FaceMotion、OpticalFlow、HeadMotion、BodyPose、Gesture、AudioChange、SpeechPause、Dialogue、Interaction；单通道可独立产生事件。
- 微表情候选支持完整/不完整 OAO、多峰、遮挡截断、说话期间局部动作；按幅度、速度、持续时间、质量排序 (`candidate_score`)。
- `clustering/clusterer.py`: AtomicEvent / EventCluster 两级结构；证据+时序关系聚类，保留原子事件边界；不依赖固定 3 秒合并；计算 HSEmotion 宏微反差 `mismatch_flag`。
- `event_graph/builder.py`: `TemporalEventGraph`；BEFORE/AFTER/OVERLAP/CO_OCCUR/SAME_PERSON/DEVIATION_FROM_BASELINE/RESPONSE_CANDIDATE；每条边带时间/证据依据；无因果断言。
- `evidence/pack_builder.py`: L0（原始关键帧/局部特写/光流热力图/特征表/原子事件）L1（5–10s 原声 clip + 姿态/手部）L2（20–60s 对话/相关事件）L3（全局转录/人物/视频元数据）；全部使用共享文件引用。

### Stage3 可插拔推理 (`behavior_engine/stage3/`)

- `rule_engine/engine.py`: Level 0 默认规则引擎：质量门控、遮挡截断、切镜伪影、头部运动干扰、说话口型干扰、眨眼识别、多通道一致性、基线可靠性/偏差、时序关系描述、宏微反差辅助。
- `context/retriever.py`: 从转录/事件构造 `ContextBundle`。
- `reasoners/local_llm.py`: 本地文本推理适配（llama.cpp / Ollama / localhost OpenAI-compatible，默认关闭）。
- `reasoners/local_vlm.py`: 本地视觉复核适配（localhost 服务，仅 L0 关键帧，先描述可见动作，默认关闭）。
- `router.py`: 基于观测质量、证据覆盖率、检测器一致性、可验证冲突路由；不依赖模型自报置信度；规则充分事件只走规则，冲突/不确定导出 Codex。
- `codex_bridge/queue.py` + `validators/result_validator.py`: `review_queue/{pending,completed,rejected,schemas,REVIEW_GUIDE.md,AGENTS.md}`；导出任务含 task_id/event_id/证据引用/关键帧/局部视频/对话上下文/本地结果/冲突/Schema；导入时校验 Schema、task_id、event_id、证据引用、数据版本、完整性；非法结果进入 `rejected/`。
- 所有模型关闭仍正常输出规则基础报告。

### Stage4 报告 (`behavior_engine/stage4/`)

- `timeline/builder.py`: `timeline.json`、`observations.json`、`assessments.json`、`rejected_events.json`。
- `reports/markdown.py`: 五层信息分区 + 时间戳索引 + 状态/复核状态/证据质量。
- `reports/html.py`: 独立 HTML（无 CDN）：视频播放与时间戳跳转、多人物轨道、面部/光流/音频曲线、姿态叠加、对话同步、事件簇/原子事件展开、本地 vs 外部复核对比、证据质量、localStorage 人工标注与 JSON 导出。

### 工程与资源 (`behavior_engine/core/`)

- 统一数据协议 v2.0、YAML 配置、组件注册表、缓存/断点续跑 manifest、JSONL 日志、显式缺失持久化。
- `model_manager.py`: 8GB 显存约束下 GPU 串行加载/按需卸载/CPU 回退/峰值显存与运行审计；支持 `run_batched` 自适应批大小（OOM 自动降批/CPU 回退）；GPU 加载 OOM 时按 `fp16 -> int8 -> int4` 精度降级再回退 CPU。
- Stage1 逐模态推理错误隔离：单模态异常计数/样例写入 manifest 与日志，不导致整条流水线中断。
- Stage2 证据光流热力图优先使用已配置本地权重的 RAFT-Small 复核，否则回退 DIS。
- `benchmarks/`: 检测召回/精确率/每分钟假阳性/OAO 时间误差、追踪/说话人/关联/证据引用/无依据推断/耗时/显存/Codex 队列指标；7 档消融配置；未触发窗口抽样（negative sampling）；`scripts/run_ablation.py` 可按消融档位逐级运行并保存摘要。

## 快速验证

```bash
# 配置与云 API 保护
python -m behavior_engine.cli validate-config

# 全流程（默认无云 API；可选模型缺失自动回退并记录审计）
python -m behavior_engine.cli run path/to/video.mp4 --output-root outputs

# 单阶段
python -m behavior_engine.cli stage 1 path/to/video.mp4 --output-root outputs
python -m behavior_engine.cli stage 2 path/to/video.mp4 --output-root outputs
python -m behavior_engine.cli stage 3 path/to/video.mp4 --output-root outputs
python -m behavior_engine.cli stage 4 path/to/video.mp4 --output-root outputs

# 手动把任意事件簇导出到 Codex 待复核队列
python -m behavior_engine.cli export-review path/to/video.mp4 cluster_0001 --output-root outputs

# Codex 复核文件导入后重新运行 stage3 即可合并结果
python -m behavior_engine.cli import-review path/to/video.mp4 --output-root outputs
python -m behavior_engine.cli stage 3 path/to/video.mp4 --output-root outputs

# 旧 V6 产物导入 V2 协议
python -m behavior_engine.cli import-v6 <video_name> --legacy-dir outputs/<video_name>

# 测试/基准
python -m unittest discover -s tests/behavior_engine -p 'test_*.py' -v
python -m unittest tests.v6.test_pipeline_v6 -q
python scripts/run_benchmark.py --ablation
python scripts/run_benchmark.py --pred pred.json --gt gt.json
python scripts/run_ablation.py path/to/video.mp4 --output-root outputs --levels face_only,face_optical_flow
# 宽景/多人物视频：按 ROI 连续识别指定人物（裁剪放大 + 上一帧再捕获）
python scripts/run_target_focus.py path/to/video.mp4 --config configs/target_left.yaml --output-root outputs
# 目标人物的肢体姿态与手部/手势连续特征
python scripts/run_target_body.py path/to/video.mp4 --config configs/target_left.yaml --output-root outputs
# 从 V2 结果渲染 1920x1080 带分析 UI 的视频（原声保留；自动优先使用 target_focus.jsonl / target_body.jsonl）
python scripts/render_v2_ui.py --video-name "<video_stem>" --output-root outputs --out publish/<dir>/analysis_ui.mp4
```

目标人物配置示例（`configs/target_left.yaml`）：

```yaml
target:
  enabled: true
  roi_norm: [0.08, 0.10, 0.44, 0.85]  # 宽景左侧人物区域
  upscale: 1.6
  min_detection_confidence: 0.15
  min_presence_confidence: 0.20
  macro_stride: 5
  compute_flow: true
  label: "黄婷婷（左侧）"
```

V2 输出目录：

```text
outputs/<video>/v2/
├── stage1/  stage2/  stage3/  stage4/
├── review_queue/{pending,completed,rejected,schemas,REVIEW_GUIDE.md,AGENTS.md}
├── logs/*.log.jsonl
└── model_manager_audit.json
```

文档：

- `docs/v2/01_AUDIT_AND_ARCHITECTURE.md`
- `docs/v2/02_DATA_PROTOCOL.md`
- `docs/v2/03_MIGRATION_PLAN.md`
