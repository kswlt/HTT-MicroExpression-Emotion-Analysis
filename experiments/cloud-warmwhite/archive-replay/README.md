# 暖白科学纪录片：云端历史渲染复现源码

此包仅含源码，不含节目原片、成片、人工标注、数据、字体、权重、账号或密钥。文件是代码原样，未改逻辑。与较新的本机 25 fps/108.68 秒工作流并行保存，不能直接替代本机 production 默认入口。

## 两种变体

- `full-light/render_full.py`：98% 白纸暖色基调的测量型归档版，双平台版式；只显示带来源的真实测量，动态表情未验收，不把样例值画成测量。
- `full-review/compose.py`：更晚的精选编辑复核版，使用本片已有复核章节和手部关键图，不显示空仪表，也不等于自动分析或可泛化模型。

原剪辑归档固定 30 fps、2,867 帧、95.5667 秒。要求解码坐标系下主画面裁剪 `1392:784:504:24`；整个归档原文件 SHA-256 为 `a257db85434baec89de427d61365c748badbb16eb82f0d1dc14aac4400f438d1`，主画面 ROI 视频 SHA-256 为 `fa2eefb6a0419b2dee39cd97c30dc068868362a4e9a7854e2f4f43729ab47ba2`。时码是归档播放时码，不是本机原节目 12:50–14:38.68。源视频由本人从已保存的合法素材提供；不要拿现成渲染成片替代或修改固定摘要强行通过。历史脚本默认路径为 `/tmp/full-light-source.mp4`，它不是用户隐私路径；在本机可在独立目录运行，或只修改 `SRC` 指向相同摘要的文件。FFmpeg/FFprobe、支持 Python 3.11+ 的 Pillow/NumPy、系统 Noto Sans CJK SC 字体必需；制作眼嘴查找表还需要 MediaPipe 及其 face_landmarker 权重。字体默认 Linux 系统 `/usr/share/fonts/opentype/noto`。

`python full-light/render_full.py still` 输出两个静帧，`both` 输出两个版本。它会在脚本同级创建同名 MP4 和 JPG（因此仅在独立复现目录执行）；读取 `full-light/v42/evidence/clip1/{source.source.json,pose.jsonl,pose-manifest.json}`、`full-light/v44/motion/hand_observations.jsonl`、`full-light/v44/qc/scoped-hands.json` 和可选的 `face.json`、`eye-mouth.json`、`captions.json`。数据另外使用原来的 V4.2 对照报告与证据包、V4.4 单片验证报告与证据包；如缺少其余历史中间文件，本包不保证逐像素复现。 `build_face_lookup.py --help`、`build_eye_mouth.py --help` 查看索引再生成参数。 `python full-review/compose.py still` 或 `both` 仅依赖固定原视频和版面运行依赖；输出是原声章节复核，不是动态表情输出。 `python full-light/verify_full.py --help` 查看独立视频源画面、PTS、AAC 数据包与时钟核验参数。

此包 SHA256SUMS.txt 对所有源码与 README 逐项摘要；归档文件本身的 SHA-256 另行提供。
