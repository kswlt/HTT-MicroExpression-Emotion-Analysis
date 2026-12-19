# Behavior Engine V2.0 · 文件级改造计划、依赖、风险与验收任务

## 1. 文件级修改/新增计划

### 已完成（本轮）
| 文件 | 动作 | 说明 |
|---|---|---|
| `configs/pipeline.yaml`、`scripts/v6/**`、`stage1_cv_extract.py`~`stage4_build_report.py`、`tests/v6/**`、`requirements-v6.txt` | 新增 | 保留现有四阶段兼容流水线（已提交） |
| `behavior_engine/__init__.py`、`core/config.py` | 新增 | V2 包入口、YAML 配置与 `cloud_api_enabled` 强制保护 |
| `behavior_engine/core/schemas/{common,perception,events,evidence,reasoning,manifest}.py` | 新增 | Schema v2.0 统一数据协议 |
| `behavior_engine/core/interfaces/{perceiver,trigger,reasoner}.py`、`registry.py`、`pipeline.py`、`cache_manager.py`、`io.py`、`logging.py` | 新增 | 可插拔接口、注册表、断点续跑、缓存、显式缺失持久化、JSONL 日志 |
| `behavior_engine/adapters/legacy_v6.py`、`behavior_engine/cli.py`、`__main__.py` | 新增 | 旧 V6 产物 -> V2 协议导入；最小可运行 CLI |
| `behavior_engine/configs/default.yaml` | 新增 | V2 默认配置，所有模型默认关闭/云 API 强制 false |
| `tests/behavior_engine/test_core.py` | 新增 | 12 项协议/缓存/配置/适配器测试 |
| `behavior_engine/README.md` | 新增 | V2 快速入口 |
| `pyproject.toml` | 新增 | 包元数据与可选依赖声明 |

### 下一阶段（Stage1 感知）
| 文件 | 动作 | 内容 |
|---|---|---|
| `behavior_engine/stage1/video/probe.py` | 新增 | ffprobe/PyAV 读取真实逐帧 PTS、time_base、VFR 检测、音轨、旋转、分辨率、质量指标 |
| `behavior_engine/stage1/video/shots.py` | 新增 | 基于 PTS 的自动切镜（复用 `scripts/v6/media.py` 思路），shot 列表落盘 |
| `behavior_engine/stage1/tracking/tracker.py` | 新增 | YOLO 轻量 person 检测 + ByteTrack 适配；输出 `PersonTrack` 与帧级 bbox/track_confidence；跨镜头保守策略 |
| `behavior_engine/stage1/face/mediapipe_backend.py` | 新增 | 复用 `scripts/extract.py` 指标核心；按 person bbox 裁切；输出 FaceObservation + 质量/遮挡/模糊；可选 OpenFace adapter |
| `behavior_engine/stage1/optical_flow/dis_flow.py`、`raft_refine.py` | 新增 | 人脸对齐+刚性头动补偿后的 12 区域 DIS 全量扫描；RAFT-Small 疑难候选复核 |
| `behavior_engine/stage1/pose/rtmpose_backend.py`、`mediapipe_pose_backend.py` | 新增 | 人体骨骼、关节角、前倾/后仰、肩抬、头肩相对运动 |
| `behavior_engine/stage1/hands/mediapipe_hands_backend.py` | 新增 | 手部关键点、接触面部判断、手部运动速度 |
| `behavior_engine/stage1/audio/{vad_whisper.py,acoustics.py,speaker_match.py}` | 新增 | Silero VAD、faster-whisper 转录、可选 pyannote/TalkNet、openSMILE eGeMAPS、Parselmouth F0；person_speech_mask（不确定输出 unknown） |
| `behavior_engine/stage1/macro/hsemotion_b2.py` | 新增 | 移植 `scripts/v6/hsemotion.py`，窗口级宏表情 |
| `behavior_engine/stage1/features/store.py` | 新增 | raw/detect/smooth 三轨写入 Parquet（无 pyarrow 时 JSONL 显式降级） |
| `behavior_engine/stage1/runner.py` | 新增 | 阶段编排、manifest、缓存与错误隔离 |
| `behavior_engine/core/model_manager.py` | 新增 | GPU 串行加载、按需卸载、FP16/INT8/INT4、CPU 回退、峰值显存审计 |

### 下一阶段（Stage2 事件与证据）
| 文件 | 动作 | 内容 |
|---|---|---|
| `stage2/baseline/person.py`、`shot.py`、`rolling.py`、`speech.py` | 新增 | 五类基线，考虑 person/shot/pose/quality/speech，样本不足降可信度 |
| `stage2/triggers/face_motion.py`、`optical_flow.py`、`head_motion.py`、`body_pose.py`、`gesture.py`、`audio_change.py`、`speech_pause.py`、`dialogue.py`、`interaction.py` | 新增 | 统一实现 `Trigger`；单通道可独立产事件 |
| `stage2/triggers/face_motion.py`（改造） | 扩展 | 保留 OAO，但支持不完整/多峰/遮挡截断/说话期局部动作；按持续时间/局部运动/峰值/速度/质量/光流一致性排序 |
| `stage2/clustering/clusterer.py` | 新增 | 证据+时序图聚类，废除固定 3 秒直接合并；保留原子边界 |
| `stage2/event_graph/builder.py` | 新增 | 边生成与时间依据，禁止因果自动判定 |
| `stage2/evidence/pack_builder.py` | 新增 | L0–L3 共享引用证据包、L2 20–60s 语境、L3 全局转录/话题/人物/历史 |

### 下一阶段（Stage3/4 推理与报告）
| 文件 | 动作 | 内容 |
|---|---|---|
| `stage3/rule_engine/{quality_gate,artifact_checks,consistency,baseline_checks,time_relations}.py` | 新增 | Level 0 默认规则引擎，不依赖大模型 |
| `stage3/context/retriever.py` | 新增 | 前后语境/说话人/话题/历史事件检索，组装 ContextBundle |
| `stage3/reasoners/{local_llm.py,local_vlm.py}` | 新增 | llama.cpp/Ollama 等本地后端；VLM 仅复核疑难，先独立描述再验证 |
| `stage3/router.py` | 新增 | 基于观测质量/覆盖率/检测器一致性/可验证冲突的路由；不依赖模型自报置信度 |
| `stage3/validators/result_validator.py`、`stage3/codex_bridge/{exporter,importer,queue.py}` | 新增 | review_queue 标准目录、任务 Schema、completed 导入校验（Schema/task_id/event_id/证据引用/数据版本/完整性） |
| `stage4/reports/{markdown.py,html.py}`、`stage4/timeline/{timeline.py,observations.py,assessments.py,rejected.py}`、`stage4/visualization/app.js` | 新增 | report.md/html、timeline.json、observations/assessments/rejected、多轨时间轴/曲线/叠加/人工标注 |
| `behavior_engine/benchmarks/{metrics.py,ablation.py}`、`tests/behavior_engine/**` | 新增 | 召回/精确率/每分钟假阳性/OAO 误差/追踪/说话人匹配/关联/证据引用/无依据推断/耗时/显存；消融矩阵 |
| `scripts/audit_legacy.py`、`scripts/run_benchmark.py` | 新增 | 兼容审计与评估入口 |
| 现有 `scripts/v5/**`、`scripts/v6/**`、`scripts/extract.py` | **保持不改**（仅按需增加只读适配/测试） | 保证旧功能不因重构失效 |

## 2. 新增依赖及必要性

| 依赖 | 必要性 | 说明 / 边界 |
|---|---|---|
| `PyYAML` | 已有配置系统需要 | v6 已在用；`requirements-v6.txt` 已列 |
| `numpy`, `scipy`, `opencv-contrib-python` | 已有 | 基础数值/光流/图像；不再新增重复依赖 |
| `pyarrow` | Stage1 Parquet 特征表（推荐） | 缺失时 `write_feature_table` 自动降级 JSONL 并记录原因，不阻塞最小闭环 |
| `networkx` | 可选 | 时序图可视化/分析；核心协议已用轻量 dataclass 图，不强制依赖 |
| `onnxruntime` | HSEmotion B2 / 可选 ONNX 模型 | 当前环境未装；CPU/GPU provider 按可用性；缺失时该模态可禁用并记录 |
| `mediapipe` | 现有面部/手势/姿态 | 旧 `requirements.txt` 已列；当前 Linux 环境未装 |
| `ultralytics` + ByteTrack（ultralytics 内置/或独立） | 人物检测与追踪 | 轻量 YOLO（如 YOLO11n/YOLOv8n）优先 CPU/GPU 可切；不强制下载大模型 |
| `faster-whisper` | ASR（CTranslate2，显存/CPU 友好） | 默认本地离线；模型尺寸可配（tiny/base/small） |
| `torch` / `onnxruntime-gpu` | 若用 RTMPose/RAFT/本地 LLM/VLM/Silero | 受 8GB 约束，必须经 ModelManager 串行管理，按需安装 |
| `silero-vad`（或 ONNX 版） | VAD 优先项 | 可用现有能量 VAD 回退，不阻塞 |
| `pyannote.audio`（可选） | 说话人分离 | 可选依赖，需用户自备模型/授权；不可用则 speaker=unknown |
| `TalkNet` / 活跃说话人模块（可选） | 画面人物-语音匹配 | 模型权重不随仓库上传；缺失时 person_speech_mask=unknown |
| `openSMILE`（Python 包/二进制） | eGeMAPS 声学特征 | 本地开源；缺失时仅保留 RMS/F0 等基础声学 |
| `praat-parselmouth` | F0 / 声学细节 | 本地开源；可降级到自相关 F0（已有） |
| `llama-cpp-python` / Ollama 客户端（可选） | 本地 LLM/VLM 推理 | 默认 `local_llm_enabled=false`、`local_vlm_enabled=false`；无模型/无后端时规则引擎照常输出 |
| `jsonschema` | Codex 结果与 Schema 校验 | 当前环境已有；若无则内置最小校验回退 |

**明确不新增/不依赖**：任何付费云 API SDK 作为必需路径（OpenAI/Astra 等仅保留在旧 v6 可选兼容脚本中）；不提交大模型权重（`.onnx/.pt/.gguf` 超限/版权/体积原因，模型路径配置化）。

## 3. 8GB 显存与性能风险

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| 多模型同时驻留（ASR/VLM/pose/flow） | 8GB 显存 OOM | `ModelManager` 全部 GPU 模型串行、阶段边界卸载、`vram_budget_gb=8` 监控、自动 CPU 回退 |
| Qwen-VL/7B 级 VLM 显存 | 8GB 勉强，加载/推理慢 | 仅对规则无法判定的疑难事件；默认关闭；限制关键帧数（≤8）和分辨率；优先 INT4/FP16；不进入默认闭环 |
| faster-whisper 模型过大 | 显存/耗时高 | 默认 `small`/`base` 走 CPU 或按需 GPU；批大小自适应；缓存转录结果按源哈希+配置指纹 |
| RAFT-Small 全量扫描 | 速度慢、显存高 | 仅对 DIS 初筛候选做局部片段复核，不扫全片 |
| 多人视频特征维度爆炸 | 逐帧全量存储过大 | Parquet 列式+按 shot/person 分块；关键帧/热力图按证据引用共享，不复制原视频；降采样仅用于可视化轨 `smooth_*` |
| VFR/长视频 | 时间轴漂移/内存占用 | 强制真实 PTS、流式读写，不一次性载入全片；manifest 支持断点续跑 |
| MediaPipe/RTMPose CPU 速度 | 单小时视频耗时长 | 可配 frame_stride 仅用于粗扫，微表情候选区间再回到原帧率；禁止插帧伪造证据 |
| 模型下载/许可 | 离线环境不可用 | 模型默认关闭/路径可配/状态显式记录 `missing_model`；核心规则与协议导入不依赖模型下载 |
| 旧 V6 与新 V2 产物冲突 | 覆盖/误用旧结果 | V2 写 `outputs/<video>/v2/` 或 Stage 子目录；保留旧 `stage1/events/astra_results`；适配器只读 |

## 4. 增量验收任务（建议按序实施）

### Phase 0（本轮完成）
- [x] 工程审计与架构文档、统一协议 Schema v2.0、接口/注册表/缓存/manifest/配置/显式缺失持久化。
- [x] 旧 V6 产物 -> V2 协议适配器与最小 CLI。
- [x] 12 项 V2 单测 + 保持 V6 8 项单测通过。
- 验收：`python -m unittest discover -s tests/behavior_engine` 全过；`python -m behavior_engine.cli import-v6 <video_name> --legacy-dir <dir>` 成功生成 5 类协议文件。

### Phase 1：真实时间轴与媒体基础
- [ ] `probe.py` 记录逐帧 PTS/time_base/VFR/旋转/音轨；`FrameTime[]` 落盘。
- [ ] 切镜按 PTS 边界；视频质量报告；旧 V6 适配器支持读取 V2 stage1。
- 验收：CFR 与人工 VFR 样例的 PTS 误差 ≤1ms；切镜时间以 PTS 输出；旧测试不回归。

### Phase 2：多人物追踪与面部 PTS 化
- [ ] YOLO 轻量 + ByteTrack 输出 `PersonTrack`；跨镜头不确定保持独立。
- [ ] MediaPipe face 按 person 裁切，输出 `FaceObservation`（质量/遮挡/模糊），真实 PTS；保留旧 `extract.py` 回归校验。
- 验收：多人样例 track_id 连续性/切换可复核；旧 V6 `frame_metrics` 兼容读取；单测+1 段合成视频端到端。

### Phase 3：光流/姿态/手部/音频多模态
- [ ] DIS 局部光流（12 区域、刚性补偿）+ RAFT-Small 候选复核接口。
- [ ] RTMPose/MediaPipe Pose、Hands、自我接触/手势基础动作。
- [ ] Silero VAD（回退能量 VAD）、faster-whisper 转录、person_speech_mask（不确定 unknown）、F0/RMS/语速/openSMILE/Parselmouth 可配置。
- 验收：各模态 `enabled=false` 时可独立跳过；缺失模型显式记录；`raw/detect/smooth` 三轨落盘（Parquet/JSONL fallback）。

### Phase 4：事件引擎与图谱
- [ ] 五类基线（Person/Shot/Rolling/Speech/Non-speech）；独立 `Trigger` 至少 9 种；`AtomicEvent` 支持不完整/多峰/遮挡截断。
- [ ] `EventCluster` 不丢原子边界；`TemporalEventGraph` 边有依据、无因果断言；L0–L3 共享引用证据包。
- 验收：合成多通道数据召回/精度基准达标；固定 3s 合并不再作为唯一聚类依据；协议 Schema 校验全过。

### Phase 5：独立推理层与 Codex 文件桥
- [ ] 规则引擎 Level 0 默认输出 Observation/Assessment/CounterEvidence/EvidenceQuality/ReviewStatus。
- [ ] 本地 LLM/VLM 适配器（llama.cpp/Ollama 兼容）可开关；ModelRouter 基于质量/覆盖/一致性/冲突路由。
- [ ] `review_queue/{pending,completed,rejected,schemas,REVIEW_GUIDE.md,AGENTS.md}` 导出/导入校验；Codex 仅文件交互，无 API Key/网页模拟。
- 验收：全模型关闭仍输出完整基础报告；Codex JSON 校验失败进入 rejected；Codex 不可覆盖 Stage1 原始数据。

### Phase 6：报告与评估
- [ ] `report.md/html`、`timeline.json`、`observations.json`、`assessments.json`、`rejected_events.json`；HTML 时间轴/视频/曲线/光流/姿态/对话/事件展开/人工标注。
- [ ] benchmark 指标与消融实验开关；抽样未触发片段评估漏检。
- 验收：报告明确五层信息分区与五种事件状态；无无依据心理概率；消融矩阵结果可复现。

## 4.1 本轮实现状态（Phase 0–6 可运行闭环）

| 阶段 | 状态 | 说明 |
|---|---|---|
| Phase 0 审计/协议 | 已完成 | `docs/v2/01-03`、`behavior_engine/core/schemas`、接口/缓存/日志/配置/旧 V6 适配器 |
| Phase 1 真实时间轴 | 已完成 | `stage1/video/probe.py` ffprobe 逐帧 PTS/time_base/VFR；`shots.py` PTS 切镜 |
| Phase 2 追踪与面部 | 已完成（可选模型适配） | YOLO+ByteTrack 适配 + HOG/IoU 回退；MediaPipe 面部 + Haar 回退；质量/遮挡/模糊/landmarks；当前环境缺 mediapipe 时自动回退并记录 |
| Phase 3 多模态 | 已完成（可选模型适配） | DIS 局部光流(12区/刚性补偿)+RAFT接口；RTMPose/MediaPipe Pose、Hands；能量 VAD+可选 faster-whisper；HSEmotion B2 可选；缺失模型不阻塞且审计记录 |
| Phase 4 事件引擎 | 已完成 | 五类基线函数；9 个独立 Trigger；不完整/多峰/截断候选与 candidate_score；EventCluster 保留原子边界；TemporalEventGraph；L0-L3 证据包 |
| Phase 5 推理层 | 已完成 | 规则引擎默认；本地 LLM/VLM 适配（默认关闭）；ModelRouter；Codex 文件桥导出/校验/导入；全模型关闭可出报告 |
| Phase 6 报告与评估 | 已完成 | Markdown/HTML 时间轴、timeline/observations/assessments/rejected、人工标注、benchmark 指标与 7 档消融配置 |

**未随仓库提供（需本地配置模型路径/权重）**：MediaPipe、YOLO/ByteTrack、RAFT-Small、RTMPose、Silero VAD、faster-whisper、pyannote/TalkNet、openSMILE/Parselmouth、本地 LLM/VLM 权重。所有缺失项均通过配置开关控制并写入 manifest 审计，不影响协议、回退路径、规则推理和基础报告。

**补充已接入的可选/增强项**：Stage1 全局视频质量摘要与逐模态推理错误隔离；Pose 可观察特征（肩抬、头转、手臂展开/收拢、手到躯干距离、折臂提示）；OpenFace FACS AU 独立通道（CSV/本地二进制，与 MediaPipe blendshape 分离）；光流 TV-L1 选项与 RAFT-Small 本地权重 `refine_bgr` 候选复核（Stage2 证据光流热力图优先 RAFT，回退 DIS）；音频 Parselmouth F0、Silero VAD（本地模型）、openSMILE eGeMAPS 摘要、pyannote 本地 diarization（person 级映射保持 unknown）、保守的嘴部动作-语音活动相关性 person_speech_mask 启发式（不可靠时保持 unknown）；Rolling Baseline 持久化摘要与按特征家族质量过滤；`ModelManager.run_batched` 自适应批大小/OOM 降级/CPU 回退；本地 LLM/VLM localhost HTTP 适配测试；negative-window 抽样与 `scripts/run_ablation.py` 消融执行器。

## 5. 当前过渡期运行方式

```bash
# V2 全流程（真实 PTS / 规则引擎默认 / 无云 API）
python -m behavior_engine.cli run <video> --output-root outputs
python -m behavior_engine.cli stage 2 <video> --output-root outputs
python -m behavior_engine.cli import-review <video> --output-root outputs
python -m behavior_engine.cli stage 3 <video> --output-root outputs

# V6 兼容流水线（现有功能不失效）
python stage1_cv_extract.py <video>
python stage2_spot_and_pack.py <video>
python stage3_astra_reason.py <video> --dry-run
python stage4_build_report.py <video>

# V2 协议配置与旧产物导入（无需任何云 API/模型下载）
python -m behavior_engine.cli validate-config
python -m behavior_engine.cli import-v6 <video_name> --legacy-dir outputs/<video_name>
python -m unittest discover -s tests/behavior_engine -p 'test_*.py' -v
python -m unittest tests.v6.test_pipeline_v6 -q
python scripts/run_benchmark.py --ablation
```
