# V4.4 部署前检查（不下载、不启动模型）

前检区分云端 CPU 接口/成片验证与本机 GPU 生产条件。通过前检不等于模型实跑、显存峰值实测或正式成片已验收。

## 用法

云端 CPU 开发环境：

    python -m behavior_engine.v4.deploy_doctor44 --profile cpu --json

本机 NVIDIA GPU 生产环境（在生产配置的 Python 环境中运行）：

    python -m behavior_engine.v4.deploy_doctor44 --production --gpu-index 0 --min-total-mib 7200 --min-free-mib 6000 --ct2-compute int8_float16 --llama-server "/path/to/llama-server" --asset "llm=/path/to/text.gguf" --asset "vlm=/path/to/vision.gguf" --asset "vlm_projector=/path/to/mmproj.gguf" --asset "asr_dir=/path/to/local-whisper" --json

显卡序号是 nvidia-smi 的物理序号。多卡环境如果已经设置了 CUDA 可见范围，请使用明确的 GPU UUID，而不是可能按不同顺序解释的数字掩码。检查不会扩大已有限制；生产子进程可以按报告中的 recommended_child_cuda_visible_devices 设置 UUID，再使用逻辑 cuda:0。

退出码 0 表示指定配置通过此项环境检查；2 表示阻塞，读取 JSON 的 blockers。CPU 模式通过不能作为 GPU 生产通过的证明。传入 --asset 后，检查文件或目录是否可读且非空；内容完整性、来源、许可证和文件兼容性由独立模型清单与本机推理检查。

## 检查内容

- NVIDIA 驱动实报的总显存和当前可用显存；计算进程仅记录程序名、PID 和占用，不记录完整路径或命令行。进程列表在 WDDM 等环境可能不可用。
- 生产模式在指定设备上执行 PyTorch 小型 CUDA 张量运算；无 GPU 时不会改用 CPU 得到“通过”。显存压力或读数不明时不运行 PyTorch CUDA 探针。
- CTranslate2 查询指定设备与计算模式。云端 CPU 默认 int8，生产默认 float16，可按部署配置指定 int8_float16 等。此查询不替代真实 ASR 推理。
- FFmpeg/ffprobe 版本、必要滤镜、libx264 和 AAC 编码器。列出 NVENC 仅表示 FFmpeg 提供该选项，不表示 NVENC 设备或驱动可用。
- llama-server 版本、GPU 层数和多模态投影参数、所选 CUDA 设备枚举。不会启动 HTTP 服务、加载模型或下载文件。
- 通过后仍需本机逐阶段核对真实模型设备、显存峰值、VLM 投影器兼容性和最终成片。前检显存是时点值，不会为后续阶段保留，也不代替各阶段重新检查。

## 本次实际核对

云端实际运行两个 CLI 配置。CPU 模式通过：FFmpeg/ffprobe 7.1.6、libx264/AAC、必需滤镜、CTranslate2 4.9.4 CPU int8 可用。生产模式退出 2：当前云端未找到 nvidia-smi，也没有可选 CUDA 设备或可用的生产 llama-server，未运行实际 GPU 模型。另用模拟硬件输出覆盖了显存不足、设备掩码、CPU 后端误判、编码能力和资产缺失。独立测试不是用户电脑实测。
