# V4.4 动态表情实测：黄婷婷专项归档

**用途：** 检查研究模型是否真的推理、数据是否丢在裁剪/组窗、活画面与负对照是否可区分。此记录不是逐帧表情真值，任何模型分类都不是内心状态、心理概率或说谎概率。正式渲染器不读取试验 JSON。

- 素材：已核对 SHA‑256 `fa2eefb6a0419b2dee39cd97c30dc068868362a4e9a7854e2f4f43729ab47ba2` 的黄婷婷归档主画面。仅测试 57.20–58.24、59.10–60.14、61.76–62.80 与另一个 82.00–83.04 秒对照片段；时间是归档播放 PTS。前三段均在分屏切换前，包含说话口型或手势，不是原生表情数据集；对照为动作相对少、姿态偏侧的视频，不能当作真值中性。
- 输入：用 16 个不同、真实、近均匀的归档帧。只用恰好一张脸且成功对齐的帧；槽位无法观测时最多就近选择 44 ms 内的实拍帧，次序保持，邻间最大 117 ms，脸框相邻 IoU 至少 0.40，未达到直接拒绝。每段另算中间帧冻结及原帧倒序。全程不跨窗口、不循环原帧作正常输入、不补造缺测。跟踪是匿名的单脸实验，不自动等同 AU/肢体/说话人 ID。
- [S2D 官方实现](https://github.com/MSA-LMC/S2D/tree/e1b5e5dfb57ab15f70103c933b346bfa62943159)，[公开 split‑1 权重](https://huggingface.co/cyinen/S2D/blob/ab5b317a5a5287b3b5c67e0b7ca2c8077362dc38/ckpts/dfew/without_oversampler/split01_checkpoint-best.pth)；SHA‑256 `88c970a773f7dcc76f0f3fdeaf5b4fd93394851dcda7bcefc043408293ef4fa9`。上游 MobileFaceNet SHA‑256 `b994af026bfddbafc507a6f1c8737a9896bab20ed2b0cfb6ae90b81736970313`。DFEW 原论文标签 1–7 为 happy、sad、neutral、angry、surprise、disgust、fear；S2D 官方训练脚本的 split‑1 CSV 已是 0–6、直接置入损失函数，所以本次可确认 checkpoint 索引映射。
- [DFER‑CLIP 官方实现及 DFEW fold‑1 链接](https://github.com/zengqunzhao/DFER-CLIP/tree/d10d5a4310a60c477778a086a292b591ee50e2ce)，完整权重 SHA‑256 `f8107cc439e5e924ea566f92905dd5ba05a0eaefdb449ae8f9dadd1eb519a385`；按官方脚本构造 8 个类特定提示上下文、使用描述提示和 1 层视频时序网络，复用权重内 CLIP ViT-B/32，不另行下载 CLIP。按官方测试数据加载器使用 RGB [0,1]，不是 ImageNet 标准化。
- [S4D 官方发布](https://huggingface.co/cyinen/S4D/tree/521ac355955111d2cd4df16b5555d3e297604d0b)仅有预训练 `vit_base_voxceleb2+affectnet_100.pt`，官方文档路径要求再微调；没把预训练骨干当作可用分类器，也没有现场训练或伪造分类头。
- 复跑命令：`python -m behavior_engine.v4.dynamic44_probe VIDEO UPSTREAM CHECKPOINT OUT --source-sha256 <sha> --model s2d --window 57.20 58.24 --window 59.10 60.14 --window 61.76 62.80 --window 82.00 83.04`；DFER‑CLIP 用 `--model dfer-clip`，另需 `ftfy` 和 `regex`。S2D 用隔离的 timm 0.6.12；Python 3.12 下，在该隔离目录的 `timm/models/maxxvit.py` 中将两个 dataclass 默认对象改为等价 `default_factory`，不影响推理模型结构。CPU 正式运行不调用联网接口；初次权重下载后离线执行。环境不提供 8 GB GPU，不把 CPU 实测冒作 GPU 验收。

## S2D 已实跑（CPU，2 线程）
固定 16 个格点在四个候选全部遇到缺测；改用上面的真实近邻选择后，有三段达到了质量门槛，完成 9 次前向。对照段仅 19/32 帧合格，仍拒绝。下表均为模型 softmax 分数，不是精度或概率校准结论。“差异”是活画面对照完整 7 维分布的总变差距离。

|归档秒|合格候选帧|活画面 top1|冻结 top1|倒序 top1|冻结 / 倒序差异|
|---|---:|---|---|---|---|
|57.20–58.24|30/32|neutral .432|neutral .361|neutral .449|.270 / .032|
|59.10–60.14|27/32|neutral .509|surprise .348|neutral .515|.370 / .011|
|61.76–62.80|27/31|neutral .378|surprise .661|neutral .376|.502 / .025|
|82.00–83.04|19/32|拒绝组窗|—|—|—|

S2D 会对冻结与活画面变化做出响应，但倒序不改 top1 且分布变化小。实际三段的最高类都为 neutral，不足以细分片中嘴型及眨眼，更不证明对“苦笑”或内心状态的识别。单次前向约 9.4–10.6 秒（包括权重已加载后的模型；非 GPU 性能）。两份 JSON 保留拒绝、PTS、控制组和原始分数。

## DFER‑CLIP 已实跑（同源、同窗口、串行 CPU、2 线程）
官方 fold‑1 是 flat DataParallel state_dict，严格恢复 618 项完整权重，不是训练脚本示意的字典外壳。不加载原版 CLIP 的另一个权重文件。在同一已接收的三段完成另 9 次前向。

|归档秒|活画面 top1|冻结 top1|倒序 top1|冻结 / 倒序差异|
|---|---|---|---|---|
|57.20–58.24|neutral .372|disgust .328|neutral .317|.248 / .155|
|59.10–60.14|neutral .503|neutral .451|neutral .425|.329 / .121|
|61.76–62.80|surprise .524|surprise .837|surprise .483|.313 / .066|
|82.00–83.04|拒绝组窗|—|—|—|

单次前向约 1.0–1.7 秒，较 S2D 轻，且同一窗口倒序的输出分布变化更大，作为下轮候选更实用。但 61.76–62.80 秒的说话口型窗口，两模型最高类矛盾（surprise 对 neutral），而冻结单帧反而让 surprise 分数提高至 .837。这不证明出现了动态“惊讶”。另一窗口冻结由 neutral 变为 disgust，也不宜作为材料中的情绪判断。更高原始分数不是更可靠的标签。

**成片决定：本轮不接任何一组分类条。** 18 次 CPU 前向证明模型可运行，不证明在当前归档上辨认得到特定动态表情或相对于单帧更准。最终盘面应显示紧凑的验收状态和真实 AU/动作序列，而不是七条虚构概率或对人内心的判断。两组完整试验 JSON/日志随本轮证据输出。
