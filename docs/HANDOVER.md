# KH 行为分析：本机 8GB GPU 交接

## 从哪开始

**继续开发本机 V3.7，不从云端历史版本覆盖。** 本机起点 `8a9a234` 的原节目流程、配置、暖白渲染和原有测试全部保留。云端 V4.4 快照及尚未通过验收的模型适配器在 [独立实验目录](../experiments/cloud-v44/)；暖白历史复现版本与模拟草图在 [cloud-warmwhite](../experiments/cloud-warmwhite/)；它们的素材时钟不能与原节目混用。

- Stage 1：脸与人跟踪、MediaPipe 几何、局部光流、HSEmotion 外观、肢体和音频；`behavior_engine/v3/{face,body,macro,motion,peers,audio,features}.py`。
- Stage 2：带人物、时间和质量信息的候选事件与聚类；`behavior_engine/v3/events.py`。
- Stage 3：可观察证据、上下文及不确定性；`behavior_engine/v3/review.py`。不能把语音归属与心理含义当已证实事实。
- Stage 4：分析输出与渲染；`behavior_engine/v3/render.py` 为流水线渲染，`scripts/render_review_samples.py` 是本机暖白横竖成片入口，`scripts/verify_warmwhite_delivery.py` 是解码与源片时间/音频核验入口。

阶段清单包含输入哈希、父阶段、代码、版本与输出哈希。保留旧 `outputs/` 和 `publish/`；更换模型、窗口或代码后用新路径，不复用旧结果冒充新运行。

## 已做与未做

- 本机 V3.7 从真实原节目 12:50–14:38.68 得到 2717 帧。手脸二维投影与面部有效分离后，恢复两帧通过面部质量门控的观测（2702→2704）；二维重叠不等于触碰或遮挡。四支真实暖白样片/全段均做了技术解码和时间同步检查；旧版本未覆盖。
- **专业 AU**：本机默认仍用 MediaPipe 几何/Blendshape，不是 FACS AU，也不填无效帧。云端 LibreFace 实跑有侧脸断档，偏航门控而不是总跟踪丢脸；需要本机同视角、同人物、相同质控的人工标注与跨姿态验证。
- **动态表情**：HSEmotion 为静态外观对照。S2D、DFER-CLIP 有真实前向，但口语与冻结对照出现高惊讶分数、静默样本覆盖不足；S4D 的取得物不是经验证的完整分类器。不在发布 UI 把这些分数当真或用模拟值补齐。
- **肢体与语音**：有真实姿态、手部、光流及 ASR/VAD；手势事件仍依赖可观察的时序规则，快遮挡、重叠、多人物归属和细粒度识别没有验收。混合音轨可能没人可可靠归属，保留 `unknown`，不从字幕反推人物。
- **综合推理**：已有对话、动作与画面证据关联，复杂解释仍需人工或 Codex 核验。轻量 Qwen 实验有选项顺序偏差；大模型适配器保留，正式模型没有完成本机 8GB 质量和峰值验证。禁止用行为断言吃醋、说谎或隐蔽意图。

详见 [V3.7 实验报告](HUANG_V37_DELIVERY.md)、[云端证据、失败原因和资产索引](HANDOVER_CLOUD_V44.md)、[本次交接复验](HANDOVER_VERIFICATION.md)和[本机模型索引](MODEL_INDEX.md)。

## 本机启动与验证

具备 Python 3.11、FFmpeg/ffprobe（libx264、AAC）、Noto Sans CJK 与正常的 NVIDIA 驱动；不需要系统级改动。现有 RTX 4060 Laptop 8188 MiB 已检测到，但视觉环境实际是 CPU ONNX。云端 CPU 能验证输入、接口和数据时间轴，不能替代目标 GPU 上的长段内存、精度和吞吐验收。ASR 使用独立 Python；首次有网安装，准备好权重后离线运行。

```bash
bash scripts/setup_local_gpu.sh
.venv/bin/python -m pip install -r requirements-v3-test.txt
.venv/bin/python scripts/check_local_gpu.py
.venv/bin/python scripts/bootstrap_v3_models.py --check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest --import-mode=importlib -q tests/behavior_engine tests/v6

# 新电脑需要准备独立 ASR 环境；已有离线 ASR 可直接复用它的 Python 和权重目录
python3.11 -m venv .venv-asr
.venv-asr/bin/python -m pip install -r requirements-v3-asr.txt
.venv-asr/bin/python scripts/fetch_v3_asr_model.py models/large-v3-turbo

export KAHUANG_ASR_PYTHON="$PWD/.venv-asr/bin/python"
export KAHUANG_ASR_MODEL="$PWD/models/large-v3-turbo"
SOURCE='/绝对路径/御三家原节目.mp4'
sha256sum "$SOURCE"  # 与下述原节目摘要对比
bash scripts/run_huang_v3.sh "$SOURCE" outputs/handover-smoke configs/handover/huang_1320_smoke.json
bash scripts/run_huang_v3.sh "$SOURCE" outputs/handover-full configs/handover/huang_1250_to_end.json
.venv/bin/python scripts/render_review_samples.py "$SOURCE" outputs/handover-full publish/Handover/full_landscape_1250_tail.mp4 --orientation landscape --start 770 --end 878.68
.venv/bin/python scripts/render_review_samples.py "$SOURCE" outputs/handover-full publish/Handover/full_portrait_1250_tail.mp4 --orientation portrait --start 770 --end 878.68
.venv/bin/python scripts/verify_warmwhite_delivery.py "$SOURCE" publish/Handover --profile v37_full --output outputs/handover-full/full-verification.json
```

视觉启动的三个公开权重均有固定字节数与 SHA-256，已真实下载验证。Whisper CT2 的主二进制已匹配公开来源；新下载快照的配置/tokenizer 与原环境不保证一致，先跑 smoke。云端专业 AU、LLM/VLM 等模型通过 [V4.4 的下载配置和部署命令](HANDOVER_CLOUD_V44.md)单独管理。避免与本机默认流程的虚拟环境混用。

## UI 与实验顺序

暖白背景、杂志式排版、低饱和紫/青蓝及暖橙，禁止深底或堆圆角卡片。竖版顶部原片全宽、无标题；横版按独立比例为人物和局部证据留位。综合观察不复述字幕，动态表情/AU、肢体、语音、眼嘴手证据和连续波形均须有数据来源；未验证的通道保持明确不可用，不伪造指标。生产/编辑复核/模拟草图不得混用。

后续顺序：① 冻结真实原片基线与人工正负例，先验证专业 AU 断档和说话/眨眼误报；② 用独立留出样本验收动态表情、手势和多人物归属；③ 再做 8GB 的分阶段 GPU、ASR 与可选推理实验，记录实际峰值和耗时；④ 复核后再渲染正式横竖版。

测试原片 SHA-256：`82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`，108.68 秒重点段不是云端 95.57 秒剪辑。现有原片保留本机，暖白双样片与基准另存私有 ZIP；不把原片、权重或推理缓存推到 GitHub。[资产摘要与获取说明](HANDOVER_CLOUD_V44.md#大文件分离与校验)。
