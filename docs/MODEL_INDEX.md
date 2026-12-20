# V3 本地模型索引

这些文件只放在本地 `models/`，由 `.gitignore` 排除。`scripts/bootstrap_v3_models.py` 下载至此处并在原子替换前核验大小与 SHA-256。来源 URL 若上游内容变化，脚本会拒绝文件，不会静默信任新版。

| 文件 | 作用/运行状态 | 固定下载地址 | 大小 / SHA-256 | 授权与限制 |
|---|---|---|---|---|
| `face_landmarker.task` | MediaPipe Face Landmarker；V3.7 全段已运行 | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` | 3,758,596 B / `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` | MediaPipe 模型包；按上游模型卡/许可及项目许可文件核验。478 点/Blendshape 不等于 FACS AU。 |
| `fer_v3.onnx` | OpenCV Zoo Progressive Teacher 七分类；V3 主线不调用，旧 V5/专项实验可选 | `https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx` | 4,791,892 B / `4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9` | 上游目录标 Apache-2.0；不代表分类校准或心理状态有效。 |
| `enet_b2_7.onnx` | HSEmotion 七类宏表情；V3 可选运行，V3.7 曾运行，CPU ONNX Runtime | `https://github.com/HSE-asavchenko/face-emotion-recognition/raw/refs/heads/main/models/affectnet_emotions/onnx/enet_b2_7.onnx` | 30,774,088 B / `7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f` | HSEmotion ONNX library code Apache-2.0；权重与 AffectNet 训练数据条款未由本项目确认。限制为本地评估；勿据此宣称商用许可或心理状态。 |
| `large-v3-turbo/` Whisper model snapshot | faster-whisper/CT2 中文 ASR；完整 V3.7 转录已运行于独立本机 ASR 环境 | 由 Hugging Face snapshot 在离线前获取；本仓库不自动下载 | 每个 snapshot 文件 SHA 写入本地忽略的 `docs/HANDOVER_ASSETS.local.json`；完整 39 段/13 VAD 结果在 V3.7 | 运行必须设 `HF_HUB_OFFLINE=1`；模型权重及 tokenizer license 依模型卡。说话人仍为 `unknown`，文本待人工听核。 |

## 获取与校验

```bash
python3 scripts/bootstrap_v3_models.py
python3 scripts/bootstrap_v3_models.py --check
python3 scripts/check_local_gpu.py
```

`--check` 只校验、不联网。若已有路径上的文件内容不匹配，脚本报错且保留文件，不覆盖。以上三个视觉权重 URL 曾在本机通过真实下载与本地哈希对比；HSE 文件下载副本与 V54 相邻目录可用权重 SHA 完全一致。
