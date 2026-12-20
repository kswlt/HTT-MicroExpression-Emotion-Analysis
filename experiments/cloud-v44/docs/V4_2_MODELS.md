# V4.2 模型运行实况

调研、下载、成功前向、正式接入、效果验证是不同状态。下表不以论文指标替代本项目结果；详细权重校验、输入帧与分数见交付包中的逐项 JSON。

| 模型 | 实际运行与集成 | 观察 / 局限 |
|---|---|---|
| [LibreFace 2.0](https://github.com/ihp-lab/LibreFace/tree/b98b2598f2ef14979f17a71b8fd280326d4d9748) RepVGG/DISFA | 真实 checkpoint CPU；12 个强度 AU 入正式输出 | 口型案例 4.533→4.800 秒，AU25 0.26→1.76；这一例不证明全类别精度。AU7/10/14/23/24/45 未提供强度；当前对齐预处理非上游等价认证。教育/科研/非商业或非营利用途以对应上游代码/模型条款为准；成片商业发布前核权。 |
| [OpenFace 3.0](https://github.com/CMU-MultiComp-Lab/OpenFace-3.0) | CPU 真实 MTL 前向，26 个同样对齐的人脸裁剪、8 个通道，仅内部测试，未集成 | 原始头部输出与 LibreFace 的 DISFA 0–5 强度不是同一量纲；不做伪对比，遵守上游研究使用限制。Py-Feat 未跑。 |
| [S2D](https://github.com/MSA-LMC/S2D) | 实验路径，CPU 16 帧前向，真实 DFEW split-01 权重；未集成 | 短片从旧定格测窗改至连续活画面，0.5/1/2s 三窗 top1 均是索引0、0.778/0.812/0.824。无独立真值，旧定格窗 top1 索引1；两个窗同起帧，不解读成三次独立命中。S4D/DFER-CLIP 未跑。遵守仓库代码和数据权重各自条款，不随包分发。 |
| [MediaPipe Pose Landmarker Heavy](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | 正式：全画面 CPU 真实三维关键点模型；再用观测质量、相对位置和完整时间段生成二维投影动作 | 短片 207 个采样视频帧、271 条多轨躯干观测，耗时 30.163 s；并非 271 人，不把投影当物理接触。MediaPipe 源码 Apache-2.0，模型条款按官方分发页。 |
| [X3D-XS](https://github.com/facebookresearch/pytorchvideo) | 实验：真实 Kinetics 权重严格装载，CPU；未接入 | 官方射箭演示可复现；归档会议般画面猜颁奖、唱歌、布桌，不涵盖甩发等任务。PyTorchVideo 源码 Apache-2.0，checkpoint 条款请单独检查。 |
| [PoseC3D](https://github.com/open-mmlab/mmaction2/tree/a5a167dff2399e2d182a60332325f9c0d4663517) | 实验：官方 NTU60 XSub CPU、严格权重加载，48 帧/窗，MediaPipe Heavy→COCO-17 非原生 HRNet；未接入 | CPU 0.414 s 加载，9 次中位 0.680 s，峰值进程 1,353,148 KiB（不是 GPU 显存）。抱臂误作指点，手势误作撕纸，手靠下巴误作拥抱，定格对照仍给偏高分。MMAction2 源码 Apache-2.0，checkpoint 条款请单独检查。 |
| DIS / TV-L1 / RAFT-Small | 已有受控光流实验，DIS 是轻量正式基线；本轮不把其他候选送入全片 | 同一真实脸裁剪上的合成旋转位移已知，不等于真实自然微表情 ground truth。保持头动质量门槛，真实聚焦 25/30fps 归档不能验证 onset/apex/offset 或专业识别。 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) / [Silero VAD](https://github.com/snakers4/silero-vad) | 正式 CPU：tiny 本地中文转录与 ONNX VAD；两段耗时 5.10s/1.884s | 声音存在不等于人物正在说话；说话人 unknown，字幕待复核。两库源代码 MIT，模型哈希见实际运行清单。 |

## 权重索引

- LibreFace AU 强度：`6b50fa3421de494fa6c4325477716b652878a27242ab37976d492e4c9fa0d8f5`
- OpenFace MTL：`72f45843c7a3ed9500835c507467f32e864a23971160f733aeb23797a05a5bcd`
- S2D DFEW split-01：`88c970a773f7dcc76f0f3fdeaf5b4fd93394851dcda7bcefc043408293ef4fa9`
- Pose Landmarker Heavy：`64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b`
- X3D-XS：`6dafc96144c88f800b190d2cb179ff69b8fd48c40afd4deca6c1e61f76fdfe86`
- PoseC3D NTU60 XSub：`38db104be0139bc2d57d662031de2e59eaa5302b6d33548628de1bf4af2a0f9d`
- Whisper tiny CTranslate2：`dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1`
- Silero ONNX：`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`
