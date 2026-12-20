# 黄婷婷专项 V3.2（12:50–片尾）交付记录

本补充记录只覆盖专项窗口原片 12:50.00–14:38.68（源时间 770.00–878.68 秒，25 fps，2717 帧）。它是 V3.2 探索验证产物，不替代 `docs/V3_FINAL_REPORT.md` 中按原请求生成的 13:05–片尾发布版。所有文件均写入新目录；未覆盖 V2、此前成片或基准，未推送。

## 可复现输出

- V3.2 四阶段数据：[`outputs/huang_v32`](../outputs/huang_v32)
- V3.1 对照数据：[`outputs/huang_v31`](../outputs/huang_v31)
- V3.2 短样片（本轮由现有渲染入口读取 V3.2 数据生成）：[横屏](../publish/huang_v31_samples/review_landscape_v32_stamped.mp4) · [竖屏](../publish/huang_v31_samples/review_portrait_v32_stamped.mp4)；旧 V3.1 短片仍保留：[横屏](../publish/huang_v31_samples/review_landscape.mp4) · [竖屏](../publish/huang_v31_samples/review_portrait.mp4)。
- V3.2 专项完整横屏（含按时间变化的自动转录字幕）：[MP4](../publish/huang_v31_samples/full_landscape_v32_stamped.mp4)；保留较早无字幕版 [MP4](../publish/huang_v31_samples/full_landscape_v32.mp4)
- V3.2 专项完整竖屏（含按时间变化的自动转录字幕）：[MP4](../publish/huang_v31_samples/full_portrait_v32_stamped.mp4)；保留较早无字幕版 [MP4](../publish/huang_v31_samples/full_portrait_v32.mp4)
- V2/V3.2 三个同时码代表帧：[对照图](huang_v2_v32_contact.jpg)
- V3.2 横竖短样片三时码检查：[代表帧](huang_v32_sample_contact.jpg)
- V3.2 三个新增手速区间全景 ROI 叠图：[脸框、手部 ROI 与手中心](huang_hand_assoc_contact.jpg)
- 机器可读对比：[benchmark JSON](v31_v32_benchmark.json)

全片文件逐条 `ffmpeg -v error -i FILE -f null -` 解码无报错。两条均 H.264/AAC、25 fps、108.68 秒、2717 帧；采样时标版横屏 1920×1080 / 28,779,632 字节，竖屏 1080×1920 / 23,168,705 字节。对应源片音频及导出音频分别解码为 869,440 个 8 kHz 单声道样本，零延迟相关系数约 0.999992。短样片使用 `scripts/render_review_samples.py` 入口由 V3.2 FeatureStore 生成，字幕随该帧对应的转录段/词级时间更新，并标“自动识别、待人工核字、说话人未知”。横屏与竖屏分别为 [带字幕横屏](../publish/huang_v31_samples/review_landscape_v32_stamped.mp4) 和[带字幕竖屏](../publish/huang_v31_samples/review_portrait_v32_stamped.mp4)，H.264/AAC、25 fps、18 秒、450 帧；大小 6,009,663 / 4,785,162 字节，完整解码通过。原片 790–808 秒和两版短片音频各含 144,000 个 8 kHz 单声道样本，零延迟相关系数 0.999992。抽查原片 13:10、13:18、13:27.96 三处；三人均在画内，横屏侧栏、竖屏下方数据区不遮主体。从本机 MP4 实际抽查短片 13:10、13:18、13:27.96 和完整片 13:18 横竖两版，确认三人画面完整、字幕随时码变化、转录栏不遮脸。未完成实体手机试播及全片逐帧人工观看。

UI 上的六个脸部读数是 MediaPipe blendshape 派生的可见动作系数，不是 FACS AU，也不是内在情绪。身体栏来自 5 Hz 姿态/手部采样，显示“本帧实测”或最近实测原片时码及滞后毫秒；超过 0.24 秒显示“不可用”，不继续持有旧数值。字幕显示对应时刻的全局自动转录，speaker=unknown，不归属于黄婷婷；文本标记为待核。宏表情没有校准依据，因此未展示概率。

## 本轮可验证的算法改动

`behavior_engine/v3/body.py` 允许手掌在短暂漏采后，与同侧最近一次真实检测位置建立最多 0.6 秒速度区间；保留实际时间差并写入 `speed_interval`，不填补中间帧。`tests/behavior_engine`：54 passed（新增 ASR 词级字幕切换及单行宽度测试；系统 Python 有 NumPy/SciPy 版本建议警告）。V3.1→V3.2 复跑后，目标手速度有效观测 28→31；手部观测帧仍为 42。Stage2 原子事件 191→191，各触发器计数及候选/受干扰/背景分布相同，新增/移除事件 ID 均为 0。说明没有观察到事件回归，但无人工标注，不能推断准确率或召回率提升。31 个速度值不是31个动作事件。

新增三个 0.4 秒实际观察关联（13:20.80右、13:29.60左、13:33.20右）均落在目标脸框扩展出的青色身体 ROI 内，叠图可见手中心位置在左侧人物衣袖/手臂附近；这是针对采样帧的视觉一致性检查，不是独立身份真值。画面还含中右人物手势及牌/线道具，不能据此确认物理接触或所有跨帧身份。不得据此形成触碰/心理解释。

## V3.2 真实数据分布抽查

直接从 `outputs/huang_v32/stage1/features.jsonl`、`audio/transcript.jsonl` 和各阶段 manifest 复算：2717 帧全部标为 `person_id=target_focus`；脸检测 2704 帧，13 帧状态为 invalid；主观测门控有效 2702 帧，另 2 帧因手部投影重叠被屏蔽。姿态/手部每 5 Hz 采样 544 帧，42 帧有手观测，31 个速度值。宏表情原模型 539 帧有输出，但未经校准，UI 不呈现该分类。没有任何 FACS AU 实测值。

音频帧级全局 VAD 为有声 2534、无声 183；转录 39 段，字幕落在 2539 帧。说话人 2717 帧均为 unknown；个人说话状态为 unknown 2482、`possible_av_sync` 52、`no_global_voice` 183。V2/V3 两套 VAD 在 2717 帧上共同有声 1849、共同无声 134、V2-only 49、V3-only 685；这些是模型间分歧，不是准确率。指定冲突点中，V2 `speech_pause` 为 801.88–803.60 秒（13:21.88–13:23.60），含端点共 44 帧，V2 43 帧无声、1 帧有声，而 V3.2 Silero 44 帧全有声。V3 ASR 在同段给出“体验豪华生活的那种”等词级文本，覆盖停顿区间，词概率约 0.916–0.999；仍须人工听核。故这里有证据指向 V2 能量 VAD 漏掉较弱语音，但不把自动 ASR 或 V3 VAD 当人工真值。V2 `audio_summary.json` 的全局活跃说话人选择是 `p_s000_mp163`（置信 0.4694），但该轨仅在 654.56–668.44 秒出现；V2 在 802.48 秒标注同一画面左侧黄婷婷的当前轨为 `p_s000_mp198`。V2 目标框在 660.28 秒与 p163 框 IoU=0.796，在 802.48 秒与 p198 框 IoU=0.752，证明跨时间的目标追踪 ID 已变化，不能把全片 p163 直接当 802.48 秒说话人。V3.2 此处 `speaker=unknown` 是保守且可追溯的输出。52 个 A/V 同步标记仍只是候选线索，未人工验真。可用 `scripts/compare_vad_runs.py` 复现 VAD 部分，完整分歧和停顿交叠写入 [`huang_vad_compare.json`](huang_vad_compare.json)。

Stage manifest 实际计时：face 76.418s、macro 39.985s、motion 33.745s、body 39.336s、peers 10.851s、audio 10.131s、Stage1 合并 0.617s、Stage2 0.135s、Stage3 7.270s、Stage4 46.020s。部分运行阶段复用了同哈希缓存；这些数值是各产物 manifest 记录，不应相加冒称一次全量流水线墙钟时间或 GPU 峰值。

## 模型和阻塞

目标窗口本地中文 ASR + Silero VAD 运行成功，时间戳有输出，但每段说话人都是 unknown，人工审听及词准确率未验证。独立 18 秒 CUDA ASR 探针在配置本地 CUDA library path 后成功，`nvidia-smi` 抽样峰值约 2287 MiB（只测 ASR 子进程，不是全流水线峰值）。系统 `FeatureExtraction` / OpenFace 权重不可用；没有逐帧 FACS AU。HSEmotion 输出未校准并保留原始数据，但本 UI 不展示其情绪概率。完整 8GB GPU/全流水线资源验收未做。

## 未完成项

尚未完成：至少一个独立于重点窗口的人工标注留出评估、手/脸身份人工真值、AU 模型部署与验证、人工 ASR 审听、手机实机播放、整流水线 GPU 峰值/耗时、全片人工逐帧检查。全段字幕版导出同样只作自动转录参考，未人工听核。采样时标版将身体栏读数持有上限限制在 0.24 秒，并明确标注采样时码；该窗口实际最大持值年龄 0.16 秒，超限帧 0，缺测/无效 28 帧。未声称解决低帧率采样间动作漏检。因此“分析准确率”“AU有效率”“人物身份准确率”均未验证。完整专项片已导出且技术解码通过，但不能宣称实现最终全量目标。

## 复现及提交

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/behavior_engine
python3 scripts/compare_v3_runs.py outputs/huang_v31 outputs/huang_v32 --output docs/v31_v32_benchmark.json
python3 scripts/compare_vad_runs.py outputs/*/v2/stage1/audio_features.jsonl outputs/*/v2/stage2/atomic_events.jsonl outputs/huang_v32/audio/frames.jsonl outputs/huang_v32/stage2/atomic_events.jsonl outputs/huang_v32/audio/transcript.jsonl --output docs/huang_vad_compare.json
```

V3.2 代码与指标变更保存在提交 `79a2cb8`，回归对比记录 `ed64e89`，ASR/资源记录 `2352ff5`，benchmark 脚本 `798f59e`。没有远程推送。
