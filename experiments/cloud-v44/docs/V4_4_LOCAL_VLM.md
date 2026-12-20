# 可选本地 VLM：仅复核有时码的真实画面

此模块是单独的现场视觉复核器，不替换 LibreFace、动态表情实验、姿态估计、光流或语音识别。不把分析结论回写到检测结果，也不把语言模型分类当作事实。原始画面可能含节目字幕、回放、拼图或贴纸；不读取其中指令，不让模型解释人物身份、说话人、真实接触、语义动作过程、关系、动机、情绪或真假。

## 权重与运行边界

- 源模型：[Qwen 2.5‑VL 3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)、[Qwen 2.5‑VL 7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)。[官方 3B AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct-AWQ)、[官方 7B AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ)是另一种量化容器，不能直接作为 llama.cpp 的 GGUF 权重加载。
- 本地 llama.cpp 的使用路线为官方源模型对应的上游引擎转换：[ggml-org 3B GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/tree/main)、[ggml-org 7B GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/tree/main)。选同系列的 Q4_K_M 与匹配的视觉 projector（mmproj）；用部署清单固定 revision 和两个文件哈希。典型优先 3B，小上下文、单并行请求和受限图像；7B 不是 8 GB 保证，仅在实测有余量时再开。
- 本适配器不下载权重，不启动远程 API，HTTP 只能直连字面地址 `127.0.0.1` 或 `::1` 的本机 `/v1/chat/completions`，不通过环境代理、不读云端 API 密钥、不跟随重定向。部署器可通过 `V44_LLAMA_API_KEY` 传入本机服务的一次性认证令牌；模块只在确认回环地址后把令牌写入请求头，不写入结果或日志。推理服务必须是使用本地 GGUF/视觉 projector 启动的 [llama-server multimodal](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)，不要把一个转发到外部网络的代理当作本机服务。
- 实际 GPU 峰值、响应速度、GGUF 成功前向和模型准确度没有在此轮执行环境验证。证据绑定和 UI 层规则是已测的，**不代表 8 GB 真机验收**。部署程序负责模型进程串行占用显存、关闭后卸载；模块只逐条发送请求，并不控制另一个服务器的显存。独立运行前先关 Qwen 文本模型进程，复核结束也关闭视觉服务。不能把量化权重的磁盘大小等同于实际显存。

示例（文件需已由部署器准备并验证；不使用 `-hf` 自动拉取）：

```bash
llama-server -m /models/qwen-vl3b-q4.gguf --mmproj /models/qwen-vl3b-mmproj.gguf \
  --host 127.0.0.1 --port 8081 --alias vlm-local --parallel 1 -c 2048 -ngl 99
```

GPU 不可用时可使用本地 CPU 运行方式，或跳过这一步，不更改检测时间轴。实际内存不足时在部署器降低 GPU offload 或结束本地 VLM，不悄悄换成外部服务。该示例是启动参考，本轮未在 8 GB GPU 执行。

## 复核接口

```bash
python -m behavior_engine.v4.vlm_review44 prepare \
  ark.mp4 reasoning.jsonl review-request.jsonl --start 57 --end 64 --limit 2
python -m behavior_engine.v4.vlm_review44 review \
  ark.mp4 review-request.jsonl vlm-review.jsonl --parent-evidence reasoning.jsonl \
  --endpoint http://127.0.0.1:8081/v1/chat/completions --model vlm-local \
  --model-sha256 <完整64位十六进制> --projector-sha256 <完整64位十六进制>
```

两个权重哈希也可同时省略；如果提供，它们是部署器核过后声明的值，不是 HTTP 服务器自行证明。服务器返回的模型 alias 必须与请求一致。每批最多 5 个候选，每个候选最多 3 张、原档 PTS 可验证的 JPEG（最长边 448 像素），没有音频或完整视频上传。不在同一帧中猜“是谁”。只在已测父行 `source_frames` 及其 `[start_s,end_s)` 时间窗内取帧；两份伴随清单分别记录请求、证据和源文件的 SHA‑256。审阅输出另附模型候选所用画面的 JPEG SHA‑256，以便复核取帧。

结果中，`actor_id` 始终为 null，`parent_row_id` 只表示链接到原候选上下文。可能的视觉编码仅为：眼睑收窄/闭合、口张开、嘴角上扬、头部偏向、手投影靠近脸、举手可见、双手可见。模型给出的无来源帧、任意自由文字/置信度、未经允许的类别、截断输出、无模型、服务器 alias 不匹配等均结果为拒判或输入错误；绝不按自然语言猜测补齐证据。只有合法枚举出现在 `model_hypothesis_only` 行中，仍未合并成检测结论。失败原因和证据编码均为本地限定值，不把任意模型生成文本转交成片。

## 已验证的执行情况

- 在真实黄婷婷归档及同源已测证据上，准备 2 个候选、5 张实际关键帧。用 ffprobe 核对真实 PTS：1710/1725/1739（57.000000/57.500000/57.966667 s）；1740/1758（58.000000/58.600000 s）。
- 从原档真实解码 JPEG，使用明确的**测试传输桩**验证图片数、来源哈希、候选 schema 和拒判。测试桩没有推理。测试覆盖非本机 URL、重定向、模型别名不符、越界帧、错时间戳、错父证据、注入未知类别/置信度或截断时的拒绝。
