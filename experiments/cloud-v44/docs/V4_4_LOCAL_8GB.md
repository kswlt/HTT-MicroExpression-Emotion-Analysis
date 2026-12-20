# V4.4 云端开发 / 8GB 本机部署

**状态：** 云端 CPU 用来验证代码、来源与时间轴，不给正式模型定上限。正式 Qwen3/Qwen2.5‑VL 的本机 CUDA 前向、峰值显存、对目标片段的推理质量仍需验证。0.5B 量化模型的排序与结构化接口连通性测试不是 Qwen3 质量结论。

## 快速开始（Linux / WSL2）

安装 FFmpeg（需有 libx264、AAC 与 ffprobe）、Python 3.12、中文字体、适合 CUDA 12.8 的 NVIDIA 驱动。CUDA llama-server 可使用匹配的官方二进制，通过 `--llama-server /path/to/llama-server` 传入。若不传入，安装脚本会用已安装的 Git、CMake、CUDA Toolkit/nvcc 尝试构建固定 llama.cpp b13504，不擅自安装显卡驱动或系统包。先用短有声片段，不从完整视频开始。

```bash
# 外网阶段：检查并下载固定版本的模型。默认 4B LLM 配 3B VLM。
./scripts/deploy44.sh all "./黄婷婷短片.mp4" "./runs/huang-01" --profile local-8gb

# 已安装后，分别做设备检测、短片 GPU 推理自检、仅离线成片。
./scripts/deploy44.sh doctor --profile local-8gb
./scripts/deploy44.sh smoke "./黄婷婷短片.mp4" "./runs/gpu-smoke" --profile local-8gb
./scripts/deploy44.sh run "./黄婷婷短片.mp4" "./runs/huang-02" --profile local-8gb

# 显式选择更大的候选配置，绝不是自动降级到 0.5B：
./scripts/deploy44.sh all "./黄婷婷短片.mp4" "./runs/huang-large" --profile local-8gb-large
```

可把 `all` 拆成 `setup`、`download`、`run`，共享同一 `--profile`、`--model-dir` 和需要的 `--llama-server`。`download` 仅下载公开且固定摘要的资产，失败或摘要不符就停，不替换已有不明模型。运行需要新的输出目录；不会覆盖既有成片。GPU 设备用 `--gpu-index N`，序列运行器会把子进程限制到已检测的物理 UUID。输入时间以该文件的原生播放 PTS 为准。`--start`、`--end` 可限输出与 AU 始末；单次全量几何扫描仍要解码输入，首次验收用物理短片更划算。

## 模型与取舍

| 配置 | 文本综合推理 | 视觉复核 | GPU 预设 |
|---|---|---|---|
| `cloud-cpu` | 预设不加载 LLM，0.5B 协议测试为另外的显式命令 | 不加载 | CPU AU + Whisper tiny；云端验收 |
| `local-8gb` | [Qwen3-4B 官方 GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF)，Q4_K_M，权重 2.50 GB | [Qwen2.5-VL-3B llama.cpp GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF)，Q4_K_M + 配套 Q8_0 投影器，总文件约 2.77 GB | 两者分别运行，4K/3K 上下文；>=5,000 MiB 当前空闲预检查；待本机实测 |
| `local-8gb-large` | [Qwen3-8B 官方 GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF)，Q4_K_M，权重 5.03 GB | [Qwen2.5-VL-7B llama.cpp GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF)，Q4_K_M + 配套 Q8_0 投影器，总文件约 5.54 GB | 保守部分 GPU 层、3K 上下文，VL 投影器留 CPU；>=6,000 MiB 当前空闲预检查；待本机实测 |

表中 GB 是**文件大小，并非显存峰值**。预检查通过不等于 8GB 负载稳定；保留日志验证实际放到 GPU 的层数、单阶段耗时和画面质量。预检查或模型阶段不通过时明确停止，不把 CPU 结果当 GPU 结果，不静默切小模型。大配置还需要足够主存和磁盘；4B/3B 组合更适合先验收。固定来源、精确文件及 SHA‑256 见 `configs/deploy44/models.json`；VL 转换文件来自 llama.cpp 维护者，和 Qwen 官方 AWQ 的加载方式不同，不混用。专业 AU 和实验动态模型发布或商业使用前须核对各自权重条款。

## 串行流程与产物

CPU 几何/脸手 → 全画面姿态与时序肢体候选 → LibreFace AU → 可选 DFER‑CLIP GPU 对照 → 独立 Whisper ASR → 结构化证据及局部光流 → VLM 关键帧复核 → LLM 语境/证据关联 → 两版渲染。模型阶段为不同进程；VLM 的带密钥 loopback 服务确认停止后才进 LLM，整个本机生产任务持有串行锁。模型查询只走本机，不依赖付费 API。VAD 与混合音轨电平无说话人归属；不把 VLM 无人归属候选跨接到脸或身体轨上。

`run-status.json` 保存各阶段开始/结束显存快照与耗时；快照不是峰值。`preflight.json` 保存主机/软件检测。`vlm-review.jsonl` 只提出原始关键帧上的可见候选或弃权；`llm-review.jsonl` 是引用结构化证据、带限定范围转录和时间的待复核建议；没有可验证人物归属、关系或独立真值时不能报回应、言论矛盾或心理状态。当前这些建议**不自动成为成片事实**。要提升为自动发布判断，需要先在本机用标注短片做盲核。

`audio/`、`fresh-au/`、`evidence/`、`reasoning.jsonl` 各有可回查数据及来源；`render/` 含 B 站横版与抖音竖版文件。运行 `scripts/qa/audit_v44_excerpt.py` 验证原声、帧数、尺寸、时间戳、可解码性。无独立验证的动态表情不出百分比。

### 动态表情本机复测（不上线）

```bash
./scripts/deploy44.sh download --profile local-8gb --with-dfer-trial
./scripts/deploy44.sh run "./黄婷婷短片.mp4" "./runs/dfer-01" --profile local-8gb \
   --dfer-upstream ./.local44/DFER-CLIP --dfer-window 0.1 1.17
```

DFER-CLIP 使用锁定的原作者仓库和 fold‑1 ，输出独立 `dfer-trial.json`。Google Drive 如拦截下载，可从原作者来源手工下载并放到报告指定的模型路径，核验摘要后再跑。源素材不足时可拒绝推理而不是补脸帧。要接入视频动态栏只能提供独立目标域验证通过、源视频和行文件摘要可查的 `--approved-expression` 与 `--expression-validation-report`，实验分数文件本身不符合此合同。S2D 另见 `docs/V4_4_DYNAMIC_EXPRESSION.md` 的原版权重和 CPU 对照路径。

### 云端验收

`cloud-cpu` 可跑专业测量并渲染、验证源 PTS 与音轨，不载入生产 LLM/VLM。用于本地 CUDA 的驱动、CTranslate2、投影器和完整模型实际效果，均不能靠云端结果推定。这个版本验证了实际 CPU 工程链路和模型接口；下一步用上面的 `smoke` 在目标机取得显存/模型日志、观察准确度和输出质量。
