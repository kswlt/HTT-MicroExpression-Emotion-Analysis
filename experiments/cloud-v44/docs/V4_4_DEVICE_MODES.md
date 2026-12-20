# V4.4 · 本机 CUDA 与云端 CPU 的区别

这两个入口默认沿用 CPU。没有自动从 GPU 改用 CPU 的分支；需要 CPU 时重新明确指定 CPU。

- **LibreFace AU**：在原有 `v4-observations` 命令上加 `--au-device cuda`。保持原有验证过摘要的权重、对齐、时间戳、缺测规则和 8 张一批的 FP32 张量。区间可继续用 `--au-window` 选择；稠密测量用 `--au-stride 1 --au-audit`。CUDA 没有被 PyTorch 识别时，命令报错；运行时显存不足也不会自动改跑 CPU。清单记录请求的设备、实际设备、批大小、张量 dtype、CUDA 设备名（如适用），并保留输出/时间/采样清单的摘要。
- **Whisper ASR**：CPU 使用 `--asr-device cpu --asr-compute-type int8`；CUDA 使用 `--asr-device cuda --asr-compute-type int8_float16`。CTranslate2 必须能看见 CUDA 设备并报告支持所选模式。显式传错设备/类型组合会报错，不请求自动精度转换。模型和 tokenizer 从本地目录读取，无网下载。Silero VAD 仍使用 CPU。只有实际运行 Whisper 后清单才记录实际的 ASR 设备和精度；无语音/无音轨/没配模型均单独标记。转录仍是全局音轨，不绑定人物。

为了让两个模型不会同时占显存，可先单独跑 AU（不传 `--whisper-dir`），再启动独立语音进程：

```bash
python -m behavior_engine.v4.audio SOURCE.mp4 NEW_AUDIO_DIR \
    --whisper-dir LOCAL_CT2_MODEL \
    --asr-device cuda --asr-compute-type int8_float16
```

音频命令生成 `global_speech.jsonl`、`audio_turns.jsonl` 和 `manifest.json`。清单标注源视频和两个输出的 SHA-256；不跑其他阶段、不覆盖已有目录。不指定模型可以用同一入口只跑 VAD。

**实测范围**：本轮云端没有 CUDA。原片使用真 LibreFace 权重重新跑 3 个 CPU AU 观测，与上一轮相同时刻强度最大绝对差 1.12×10⁻⁷；独立入口使用 CPU Silero 在原片上产生 6 个全局语音窗。实际 PyTorch 2.7.1+cpu 和 CTranslate2 4.9.4 均正确拒绝 CUDA 请求。Whisper 的 CUDA 构造、精度和离线参数转发用测试替身检查；本轮未运行真实 CUDA ASR、未验证本机驱动/CUDA/cuDNN 安装、未测 8GB 显存峰值或 GPU 加速比。
