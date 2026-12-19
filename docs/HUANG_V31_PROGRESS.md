# 黄婷婷 V3.1 本机进展记录

## 本轮可复现产物

原始视频 25 fps，V3.1 窗口为帧 19250–21967（原片 12:50.00–14:38.68）。`outputs/huang_v31` 保存四阶段输出；Stage1–4 实际完成。原始视频和旧版输出未覆盖。

环境：项目 `.venv` 使用 Python 3.11.15，MediaPipe 0.10.21、OpenCV contrib 4.11.0.86、NumPy 1.26.4、SciPy 1.15.3、Pillow 11.3.0、ONNX Runtime 1.32.0。无额外模型下载。旧系统 Python 缺 mediapipe；使用项目隔离环境解决。模型运行记录显示本地 CPU/XNNPACK；未据此声称 GPU/8GB 显存已验收。

Stage1 2717 帧，2702 有效观测，13 帧大侧脸无效，2 帧手部投影门控；宏表情 539 帧有输出；手速 28 帧有值。Stage2 191 原子事件，其中 candidate 50、confounded 33、context 108。Stage4 完整生成 1920×1080、25 fps、108.68 秒、H.264/AAC 文件，约 43.6 MB。逐帧样图仍显示旧紫白布局，未作为最终交付。

## 新增横竖短样片

从同一原片帧区间 19750–20200（13:10.00–13:28.00）及上述特征数据输出：

- `publish/huang_v31_samples/review_landscape.mp4`，1920×1080，18 秒，5,877,094 字节。
- `publish/huang_v31_samples/review_portrait.mp4`，1080×1920，18 秒，4,612,519 字节。

均为 H.264/AAC，25 fps，450 帧。完整解码与播放器空设备解码到片尾成功。抽查 13:17 帧。字幕通道标为“全局转录｜说话人未确认”，明确不归属黄婷婷。面部六项显示 blendshape 动作系数，非 FACS AU 或情绪概率；身体显示原有 pose 读数及缺测。两版原片区间与成片均解码为 16 kHz 单声道，零延迟相关系数均为 0.999989。

## 测试及限制

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/behavior_engine`：49 passed。系统 Python 有 SciPy/NumPy 兼容警告；隔离环境未安装 pytest，故测试使用系统解释器。短片以 V3.1 预计算特征离线渲染，无模型重跑。

当前已修复展示层的字幕归属提示，但说话人归属算法仍为 unknown，未解决。没有 OpenFace/LibreFace FACS AU 的逐帧输出或独立标注，因此 AU 缺测和准确率未验证。宏表情分类没有新校准。本批只生成短样片，完整暖白横竖成片尚未生成。横竖样片为暖白底和简化指标栏，但人脸与动作定性分析、手部动作解释及安全区仍需进一步设计验收。性能报告未量整段 GPU 峰值和完整过程耗时。

复现：

```bash
src=$(find ~/Downloads -maxdepth 1 -name '*御三家*.mp4' -print -quit)
.venv/bin/python scripts/render_review_samples.py "$src" outputs/huang_v31 publish/huang_v31_samples/replay.mp4 --orientation landscape --start 790 --end 808
```

## 完整横竖视频补充验收

使用 `scripts/render_review_samples.py` 复用 `outputs/huang_v31`，将窗口扩展到 770–878.68 秒。输出 `publish/huang_v31_samples/full_landscape.mp4` 与 `full_portrait.mp4`。横屏 1920×1080、竖屏 1080×1920；两者均 25 fps、2717 帧、108.68 秒，分别 27,943,668 与 22,186,552 字节。`ffmpeg -v error -i <file> -f null -` 全片解码无错误。音轨为 AAC，视频 H.264。播放器空设备解码曾完整播到短片片尾；全片播放器因耗时手动中止，故完整可播放性以全片 FFmpeg 解码为证。

全片原声分段解码 8 kHz 单声道比较，对应源区间与成片分别有 869,440 个样本，零延迟相关系数 0.999992。抽查横屏原片 13:16.00 帧，三人均在画内，左侧表情和肢体读数对应黄婷婷专项特征；字幕栏明确标为全局转录且说话人未确认。完整版当前显示六个 MediaPipe 面部动作系数和三项姿态/手部数据。宏表情因尚未校准没有显示。无 OpenFace/LibreFace AU 结果。该 UI 不具备完整交接目标里要求的全部面部/肢体解释与全部模型能力。

## 手部速度短断检改进试验

观察到旧版 `body()` 在采样间隔中只保留最近一帧的 `found`。若同一只手漏检一次，下一次检出便无法和更早的真实位置计算速度。修改 `behavior_engine/v3/body.py`，最多保留该侧最近一次真实检出三采样间隔（本片 0.6 s）；速度按两次检出的真实时间差和真实掌心位置计算，并保存 `speed_interval`。任何位置或速度都不向缺测帧填充。超过 0.6 s 仍不关联。

对原始 12:50–14:38.68 V3.1 `body/hands.jsonl` 做离线回放，现有 28 个速度样本，真实左右手观测序列中有 31 个同侧间隔在 0.6 秒以内（28 个 0.2 秒间隔，3 个 0.4 秒间隔），42 个手部有效观测帧。因此该逻辑最多增加 3 个可计算速度间隔，样本数估算 28→31，约 +10.7%。这是从已落盘手检测重放的结果，不是重新运行 MediaPipe 后端，也不是准确率提升。人物同侧关联若错，速度也会错，须人工复核。

新增单元用两次真实观测、一次缺采样模拟，验证真实 dt 与速度及区间字段。项目行为测试 50 passed。未重跑全部四阶段，旧 `outputs/huang_v31` 保持原样，修改适用于之后的新运行。

## V3.2 手速试验完整重跑

新建 `outputs/huang_v32`，保留 V3.1 作为对照。复用哈希相同的 face、macro、motion、peers、audio 阶段，只重跑改过的 body 及 features、events、stage3、stage4。身体运行耗时 39.336 秒，Stage4 46.02 秒，V3.2 完整重点窗口 Stage1–4 完成。实际同侧真实手部观测对应速度值从 V3.1 的 28 增至 V3.2 的 31，手部观测帧两版均为 42；差异正是 3 个跨 0.4 秒的真实观察间隔。没有人工真值，不能据此声称精度提升。

重新导出 `full_landscape_v32.mp4` 与 `full_portrait_v32.mp4`，两支分别 1920×1080/1080×1920，25 fps、2717 帧、108.68 秒，大小 27,945,464 / 22,187,932 字节。FFmpeg 全片解码成功。对应音轨各解码为 869,440 个 8 kHz 单声道样本，和源片零延迟相关系数均为 0.999992。50 项行为测试通过。没有完成手机实机测试、人工动作标注或全片逐帧观看。

## 本机 ASR 与显存抽样

V3.2 `audio/attempts.json` 显示完整 108.68 秒音频转录子进程 CUDA 返回码 0，产出 ASR 与 Silero 时间戳；所有 speaker 均为 unknown，review=pending。ASR 为中文 large-v3-turbo，faster-whisper/ctranslate2 版本记录为 1.2.1/4.8.1。该结果证明转录执行成功，不代表词准确率或说话人正确。

另用原片 790–808 秒音频按既有 worker 重跑 18 秒 CUDA 窗口。首次因未带 CUDA 库路径失败（libcublas.so.12 未找到）；使用 audio.py 相同的环境库路径后成功，输出 19 行（含 VAD/ASR）。nvidia-smi 每秒采样从空闲 23 MiB 上升至约 2,287 MiB，利用率峰样本 76%。这是 ASR 子进程单独的资源抽样，不包含视觉模型并行或显示占用，也不是整流程峰值。

### V3.1/V3.2 事件回归与新增速度时刻复核

在相同 2717 帧窗口比较 Stage2 汇总：V3.1 与 V3.2 均为 191 atoms、71 clusters；各触发器计数、candidate/confounded/context 数完全一致。新增速度数据未产生新增事件或改动事件边界。这说明此数据上规则检测无可见回归，不能证明检出率或准确度改善。

新增三段速度关联均为间隔 0.4 秒的真实观测，原片全景复核时码 13:20.80（右手）、13:29.60（左手）、13:33.20（右手）。画面可见中右互动和道具线，手部靠近牌/线区域；没有将其解释为触碰或心理动作。手检测可能受混合人物手臂及道具影响，未来需要人工标注目标手归属。
