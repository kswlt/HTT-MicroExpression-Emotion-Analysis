# V3 HSEmotion CUDA 实验记录

本实验在独立本地分支 `experiment/ort-cuda-20261220` 上进行，基线是已验证并推送的交接提交 `07cf754d6a0bdc3263ebb8b8e45aa3a79c78e7c4`。实验不改交接分支、`main` 或系统驱动，也不覆盖 V3.7 数据和成片。它只为 HSEmotion ONNX 增加可选 CUDA provider；MediaPipe 脸/姿态/手部、DIS 光流和同框人物仍走 CPU。

## 为什么此前先用 CPU

当时主 `.venv` 只有 ONNX Runtime CPU provider，机器虽然有 RTX 4060 Laptop 8 GiB，但尚未验证 CUDA/cuDNN 兼容。ONNX Runtime GPU wheel 需要匹配的 CUDA/cuDNN 动态库；仅安装 CUDA Toolkit 不会自动改变代码使用的 provider。现在确认主机驱动 595.99.02 报告 CUDA 13.2；依照 ONNX Runtime 官方安装矩阵，V1.32 CUDA 13 wheel 需要 CUDA 13、cuDNN 9，因此只在本实验 `.venv` 安装 `onnxruntime-gpu[cuda,cudnn]==1.32.0`，没有安装/改动系统 CUDA Toolkit、cuDNN 或驱动。[ONNX Runtime CUDA EP requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [Python installation](https://onnxruntime.ai/docs/install/)

## 实际验证

- `scripts/setup_local_gpu.sh` 在实验 worktree 创建了独立 Python 3.11 环境。安装的 CUDA/cuDNN runtime libraries 位于 `.venv` 的 NVIDIA Python packages。`scripts/check_local_gpu.py --require-cuda` 报告 provider 为 TensorRT/CUDA/CPU，GPU 为 RTX 4060 Laptop、8188 MiB。
- MediaPipe Face Landmarker 与 HSEmotion `enet_b2_7.onnx` 权重 SHA 与 Model Index 匹配；HSE 权重 SHA 为 `7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f`。
- `scripts/compare_hsemotion_providers.py` 使用源片 SHA `82fc46e…72da8e`、V3.7 真正跟踪的人脸与关键点，跨 12:50–14:38.68 均匀抽 32 帧，比较相同裁剪、相同权重的 CPU 和 CUDA 推理。CPU 为 2.368 秒，CUDA 为 0.395 秒；平均概率绝对差 `0.0001031`、最大差 `0.0007937`；CUDA 输出全有限，概率和误差最大 `1.2e-7`。探针报告在实验 worktree 的忽略目录 `outputs/ort_cuda_probe.json`。
- 用户实际运行入口 `scripts/run_huang_v3.sh` 使用 `KAHUANG_ORT_PROVIDER=cuda` 在 50 帧/2 秒真实片段完成 face、pose/hand、HSE、motion、peer、audio、stage1–4。宏阶段 `runtime.json` 记录 requested provider=`cuda`，actual providers=`CUDAExecutionProvider, CPUExecutionProvider`；ASR CUDA 尝试返回 code 0。全阶段耗时 21.84 秒，无 swap，峰值 RSS 约 1.67 GiB。
- 该烟测期间每 100ms 采样一次整卡显存：基线 13 MiB、最大 2382 MiB。它包含其他设备进程的用量，不是本进程精确显存。全片 V3.7 CUDA 峰值尚未测。
- 暖白 `scripts/render_review_samples.py` 从 V3.7 缓存真实导出 2 秒横屏/竖屏：1920×1080 与 1080×1920、H.264/AAC，完整解码通过；与源片 804 秒音轨零偏移，相关系数 `0.9999873`。样片位于临时目录 `/tmp/kahuang_handover_smoke_cuda/warmwhite/`。
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest --import-mode=importlib -q tests/behavior_engine tests/v6`：85 项通过。全套测试环境避免自动导入机器级 ROS pytest 插件；它依赖当前环境未安装的 `lark`。

## 当前代码行为

`behavior_engine/v3/runner.py` 新增 `--ort-provider auto|cpu|cuda`。默认 `auto` 优先 CUDA 并保留 CPU 回退；显式 `cuda` 在 provider 缺失或初始化失败时明确报错。`stage1/macro/hsemotion_b2.py` 会在创建会话前预加载虚拟环境 CUDA/cuDNN 动态库。`macro/runtime.json` 和 manifest 记录请求及实际 provider，避免把 CPU 回退误报为 GPU 推理。`run_huang_v3.sh` 支持 `KAHUANG_ENABLE_ORT_GPU=1` 初始化 GPU runtime 环境和 `KAHUANG_ORT_PROVIDER=cuda` 选择。

## 结论和边界

CUDA 路径已在真实 HSEmotion 裁剪和短片 V3 用户入口上工作，推理输出与 CPU 接近，并明显快于该 CPU 探针。此前没有安装的原因是缺少兼容验证；现在不需要装系统 CUDA Toolkit，隔离 Python runtime 即可。此次没有重跑完整 108.68 秒 V3.7/V3.8、没有重做完整 UI，仅完成 32 帧配对数值探针与 2 秒流水线/显示入口烟测。未验证真实动作分类准确率，HSEmotion 输出仍是未校准外观分类，不能解释为真实情绪。Face/pose/hand/flow/peer 仍是 CPU 路径；因此不能把 6 倍 HSE 探针速度外推成整条分析流水线加速。

复现：

```bash
KAHUANG_ENABLE_ORT_GPU=1 scripts/setup_local_gpu.sh
.venv/bin/python scripts/check_local_gpu.py --require-cuda
.venv/bin/python scripts/compare_hsemotion_providers.py "$KAHUANG_SOURCE" "$KAHUANG_V37_ROOT" --samples 32 --output outputs/ort_cuda_probe.json
KAHUANG_ORT_PROVIDER=cuda scripts/run_huang_v3.sh "$KAHUANG_SOURCE" outputs/huang_cuda_test "$KAHUANG_WINDOWS"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest --import-mode=importlib -q tests/behavior_engine tests/v6
```
