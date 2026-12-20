# Behavior Engine V2.0 · 统一数据协议（Schema v2.0）

代码位置：`behavior_engine/core/schemas/`，版本常量 `SCHEMA_VERSION = "2.0"`。所有协议对象提供 `validate()`、`to_dict()`、`from_dict()`，JSON 输出使用严格模式（NaN/Inf 转 `null`，不零填充）。

## 1. 时间与数据版本

- **统一时间轴**：所有时间字段均采用源视频起点为 0 的真实 PTS **秒**（浮点），字段后缀 `_sec`；保留 `frame_index` 仅作追溯，不参与时间换算。VFR 视频以逐帧 PTS 为准。
- **区间语义**：`TimeRange(start_sec, end_sec)`，`end_sec >= start_sec`；帧区间左闭右开，证据时间区间同样按左闭右开解释。
- **DataVersion**：`schema_version`、`pipeline_version`、`created_at`、`source_sha256`、`config_sha256`、`model_versions`、`git_commit`、`metadata`。所有 Stage manifest 与持久化协议附带该版本。
- **来源引用**：`EvidenceRef(ref_id, kind, uri, time_range, checksum, metadata)` 只引用共享文件（视频/图片/特征表/JSON），禁止在证据包中复制大段媒体。

## 2. Stage1 感知协议（`perception.py`）

| 对象 | 关键字段 | 语义约束 |
|---|---|---|
| `FrameTime` | `frame_index`, `pts_sec`, `time_base` | 真实 PTS；`frame_index >= 0` |
| `VideoMeta` | 源哈希、分辨率、`fps_nominal`、`time_base`、`duration_sec`、`frame_count`、音轨信息、`rotation`、`is_vfr`、`frames[]` | 保留原始视频，不插帧 |
| `Shot` | `shot_id`, `time_range`, `start_frame`, `end_frame`, `cut_score`, `source` | 自动/手动镜头来源可追溯 |
| `PersonTrack` | `person_id`, `track_id`, `shot_id`, `bbox`, `tracking_confidence`, `cross_shot_linked`, `identity_link_confidence`, `time_range` | 跨镜头身份不确定时 `cross_shot_linked=false`，不强制合并 |
| `FaceObservation` | `frame_index`, `pts_sec`, `person_id`, `shot_id`, `valid`, `quality_score`, `occluded`, `blur_laplacian`, `yaw/pitch/roll`, `landmarks_ref`, `blendshapes`, `quality_reasons`, `blendshapes_are_facs=false` | 禁止把 MediaPipe blendshape 标记为 FACS AU；缺测用 `null` |
| `FlowObservation` | `frame_index`, `pts_sec`, `person_id`, `method` ∈ `dis/tv_l1/raft_small`, `rigid_compensated`, `regions{region:{magnitude,direction_deg,speed,symmetry,validity}}`, `validity_score` | 先人脸对齐+刚性头动补偿，再算非刚性局部运动；目标 12 个区域 |
| `PoseObservation` | `frame_index`, `pts_sec`, `person_id`, `shot_id`, `keypoints`, `joint_angles`, `torso_lean_deg`, `shoulder_raise`, `head_turn_deg`, `quality_score` | 只描述可观察姿态，不映射心理结论 |
| `HandObservation` | `frame_index`, `pts_sec`, `person_id`, `shot_id`, `handedness`, `landmarks`, `bbox`, `touching_face`, `motion_speed`, `quality_score` | 手部接触面部为可观察事件 |
| `AudioFrameFeature` | `pts_sec`, `frame_end_sec`, `rms_db`, `f0_hz`, `speech_prob`, `speech_mask_global`, `voice_activity_source` | 全局音轨活动，不等于 person 级说话状态 |
| `TranscriptSegment` | `segment_id`, `start_sec`, `end_sec`, `text`, `speaker_id`(无法确定=`unknown`), `words`, `confidence`, `backend`, `person_speech_assignments` | 严格区分全局 speech_mask 与 person_speech_mask；无法可靠匹配时输出 `unknown` |
| `MacroExpression` | `pts_sec`, `person_id`, `probabilities`, `top1`, `top1_prob`, `model_id`, `role="macro_context_only"`, `window` | 七类概率和约等于 1；禁止作为微表情标签 |

### 特征分轨与持久化

- `raw_*`：不可修改的原始特征；`detect_*`：检测专用轻量去噪轨；`smooth_*`：仅可视化轨。
- `core/io.py: write_feature_table` 优先 Parquet（需 `pyarrow`），否则显式降级 JSONL 并在 metadata 记录 `jsonl_fallback`；缺失值统一写 `null`，绝不默认填 0。

## 3. Stage2 事件协议（`events.py`）

### AtomicEvent（原子事件）
必填：`event_id, person_id, shot_id, modality, event_type, onset_sec, detector_id`。
可选：`apex_sec, offset_sec, onset_frame/apex_frame/offset_frame, complete_shape, multi_peak, truncated_by_occlusion, speaking_during_event, feature_refs[], quality_score, evidence_refs[], features{}, metadata`。
约束：`person_id` 未解析时显式写 `"unknown"`；允许不完整短时动作（`complete_shape=false`、`apex/offset` 可为空）；`offset_sec >= apex_sec >= onset_sec`。

`Modality` 枚举：`face_motion, optical_flow, head_motion, body_pose, gesture, audio, speech, dialogue, interaction, macro_expression`。

### EventCluster（事件簇）
字段：`cluster_id, atomic_event_ids[], time_range, person_ids[], shot_ids[], summary, score, mismatch_flag, evidence_pack_id`。
约束：只组织时间相关原子事件，**不得修改或丢失原子事件的 onset/apex/offset 边界**；原子事件 ID 唯一。

### TemporalEventGraph
- `GraphNode(node_id, node_type, ref_id, start_sec, end_sec, label, metadata)`：节点可表示面部动作、人体动作、声学变化、对话轮次、问答、话题、交互事件、事件簇。
- `GraphEdge(edge_id, source_node_id, target_node_id, relation, evidence_refs[], time_justification, metadata)`。
- `EdgeRelation`：`BEFORE / AFTER / OVERLAP / CO_OCCUR / SAME_PERSON / DEVIATION_FROM_BASELINE / RESPONSE_CANDIDATE`。
- 强约束：每条边必须有 `time_justification` 或 `evidence_refs`；图验证端点存在；**禁止因果断言**（`RESPONSE_CANDIDATE` 也只是待验证候选）。

## 4. 证据协议（`evidence.py`）

- `EvidencePack(pack_id, cluster_id, l0_micro[], l1_behavior[], l2_context[], l3_global[], context_bundle_id, shared_refs_only=true)`：
  - L0 微观：原始帧、局部特写、光流图、动作系数及精确时间戳。
  - L1 行为：5–10 秒原声视频、人体姿态/手部动作引用。
  - L2 交互语境：前后 20–60 秒对话、说话人、相关事件。
  - L3 全局语境：完整转录、话题索引、人物信息、历史事件引用。
  - 同一 `ref_id` 不允许重复；`shared_refs_only` 必须为 true。
- `ContextBundle`：`bundle_id, time_range, transcript_segment_ids[], speaker_ids[], related_event_ids[], topic_index[], person_info{}, dialogue_windows[]`。

## 5. Stage3 推理协议（`reasoning.py`）

- `ReasonerInput(cluster, atomic_events[], evidence_pack, context_bundle, temporal_graph, data_version)`。
- `ReasonerOutput(cluster_id, reasoner_id, observations[], assessments[], counter_evidence[], evidence_quality, review_status, schema_version, metadata)`：
  - `Observation(text, evidence_refs[], timestamps_sec[])`
  - `Assessment(label, explanation, status, evidence_refs[], alternative_explanations[], confidence?, metadata)`
  - `CounterEvidence(description, evidence_refs[], alternative_explanation)`
  - `EvidenceQuality(score, coverage{}, missing_modalities[], warnings[])`
  - `ReviewStatus`: `pending / rule_reviewed / local_llm_reviewed / local_vlm_reviewed / codex_pending / codex_reviewed / rejected`
- 事件状态（`EventStatus`）：`confirmed / probable / uncertain / artifact / rejected`。
- 输出协议要求明确区分：直接观察事实、算法候选、语境解释、反证/其他解释、无法确定信息；禁止输出撒谎概率/真实心理状态概率/人格判断。

## 6. 持久化布局约定

```text
outputs/<video_name>/
├── stage1/                      # V2 Stage1: manifest.json, frame_features.parquet|jsonl, video_meta.json, ...
├── stage2/                      # atomic_events.jsonl, event_clusters.jsonl, evidence_packs.jsonl, temporal_event_graph.json
├── stage3/                      # observations.jsonl, assessments.jsonl, rejected_events.jsonl, review_queue/
├── stage4/                      # report.md, report.html, timeline.json
├── review_queue/                # pending/completed/rejected/schemas/REVIEW_GUIDE.md/AGENTS.md
└── v2/protocol/                 # 旧 V6 导入产物（当前已可生成）
```

## 7. 当前协议兼容性

- 旧 V6 `event_xxx.json` 可通过 `behavior_engine.adapters.legacy_v6.import_v6_outputs()` 转换为 V2：
  - `triggered_peaks` 每个尖峰 -> 一个 `AtomicEvent`（`person_id="unknown"`，`detector_id="legacy_v6.delta_vel_oao.v1"`）；
  - 旧事件 -> `EventCluster`（保留 `spike_time_range_sec` 与每个原子事件边界）；
  - 旧 `clip`/`oao_strip`/`frame_metrics.csv`/manifest -> L0/L1/L2/L3 `EvidenceRef`；
  - 旧事件尖峰关系 -> `TemporalEventGraph`（仅时间/共现边，不推断因果）；
  - 旧 Astra 结果只作为历史可选结果，不进入 V2 必需推理链。
- 转换产物写入 `outputs/<video>/v2/protocol/`，不覆盖旧 V6 文件。
