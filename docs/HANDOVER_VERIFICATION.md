# 交接分支实测验收

在目标笔记本（RTX 4060 Laptop / 8188 MiB）执行：

- 根目录定向回归：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --import-mode=importlib -p no:cacheprovider -q tests/behavior_engine tests/v6`，**82 项通过**。不把历史 V5 缺数据用例算进去。
- 云端归档从 `experiments/cloud-v44` 单独复验：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --import-mode=importlib -p no:cacheprovider -q tests/behavior_engine tests/v4`，**129 项通过**（含横竖屏编码和原声）。本机 FFmpeg 4.4 不识别原端参数，已修复兼容性并避免失败后编码进程挂住。
- 实际运行了 `scripts/bootstrap_v3_models.py --models-dir <空目录>` 和随后的 `--check`，三个视觉权重均通过大小和摘要校验；ASR 对本机已有 1.62 GB 模型的主二进制通过摘要比较。ASR 新下载的配套文件仍需新跑验证，不能声称与旧 tokenizer 字节一致。
- `scripts/check_local_gpu.py` 实际检测到 NVIDIA GPU，现有视觉 Python 环境的 ONNX Runtime 只有 Azure/CPU provider。GPU 被识别不代表视觉模型已跑 CUDA；云端生产 8GB 全链路 GPU 验收仍待做。
- `scripts/run_huang_v3.sh` 用正式原节目 [20000, 20050) 帧（00:13:20–00:13:22，25 fps）和本机独立 ASR 环境，真实完成 Stage1—Stage4。
- 将这次运行的同一批特征用 `scripts/render_review_samples.py --start 800 --end 802` 分别渲染暖白横版/竖版，均为 50 帧、2.000 秒、H.264/AAC；1920×1080 与 1080×1920，FFmpeg 完整解码无报错。现有 V3.7 两支 18 秒样片也重新通过专用音画核验。这里不声称肉眼逐帧验收或 AU/情绪准确率提升。

测试数据原节目时码、权重下载与私有样片索引详见 [交接主文档](HANDOVER.md)和[云端补遗](HANDOVER_CLOUD_V44.md)。
