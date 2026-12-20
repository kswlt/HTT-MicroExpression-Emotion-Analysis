# 黄婷婷专项 V3.3 暖白版交付与验收

## 范围与数据来源

视频范围为原片 **12:50.00–14:38.68**（源帧 19,250–21,967，共 2,717 帧，25 fps），目标为画面左侧黄婷婷。源视频 SHA-256：`82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`。

本次暖白成片复用已完成且有 manifest 校验的 V3.3 特征、事件、证据与音频数据，没有再次加载视觉模型或 ASR。渲染入口：`scripts/render_review_samples.py`。新增面部数据说明和姿态单位，并用回归测试保护缺测与单位显示。原 V2、旧 V3 及历史 V3.3 文件保留。

## 新输出

短样片先行，随后以相同数据导出全范围横竖版：

- 横屏 18 秒：`publish/Huang_V33_WarmWhite/short_landscape_1250_1308_r2.mp4`
- 竖屏 18 秒：`publish/Huang_V33_WarmWhite/short_portrait_1250_1308_r2.mp4`
- 完整横屏：`publish/Huang_V33_WarmWhite/full_landscape_1250_tail.mp4`
- 完整竖屏：`publish/Huang_V33_WarmWhite/full_portrait_1250_tail.mp4`
- V2/V3.3 同时码对照页：`publish/Huang_V33_WarmWhite/compare.html`
- 输出哈希与媒体信息：`publish/Huang_V33_WarmWhite/manifest.json`
- 横竖代表帧：`docs/huang_warmwhite_hv_samples_contact.jpg`

## 内容与数据可信度

- 面部面板展示嘴角上扬、眼睑闭合、下颌张开、双唇压紧、眉部上移、眉部下移六项 MediaPipe Blendshape 映射值，并明确标成映射系数、不是 FACS AU 或情绪概率。宏表情分类未作为心理情绪结论展示。
- **AU 专项核查：当前 V3.3 没有计算 FACS AU。** 2,717 帧都有 MediaPipe Blendshape 原始观测，但 Stage1 没有 AU 字段；OpenFace 在配置中关闭，环境也没有 `FeatureExtraction` 可执行文件，仓库未找到 AU 权重。因此这不是“AU 检测后出现断档”，而是该版本没有 AU 通道。Blendshape 不可替代 FACS AU；逐帧 AU 断档/侧脸质量仍未验证。证据清单见 [huang_au_status.json](huang_au_status.json)。 本地替代审查也未发现可安全直接接入的权重：OpenFace 许可适用性未确认；Py-Feat v2 当前权重标为非商业研究用途，v1 XGB 权重的数据/参数许可范围仍需逐检查点核实；Py-Feat 安装 dry-run 会引入 65 个包，其中包括 PyTorch/CUDA 依赖；LibreFace 2.0 尚未在本机安装或验证。详见状态 JSON 的 `alternative_checks`。
- 躯干侧倾用度数、双腕间距用肩宽倍数、手速用肩宽/秒；观测缺失时显示“不可用”，未填零。身体样本展示来源时码和观测年龄。
- 语音仅作全局转录并标记说话人未确认；39 段转录全部仍为待人工核听。原始文件：[转录 JSONL](../outputs/huang_v33/audio/transcript.jsonl)、[字幕 SRT](../outputs/huang_v33/audio/zh.srt)。没有把自动转录写成已听审，也没有将语音归属到黄婷婷。
- V3.3 人脸质量门控在 2,717 帧中输出 2,702 帧有效；其余 15 帧保持不可用。身体数据仅在有效采样时展示，手速有效记录 31 帧。无人工逐帧标注，不能把这些数字表述为检测准确率或动作召回率。
- 原子事件共 184 条，候选 50、上下文 108、受干扰 26；V2 旧规则 118 个候选不作为 V3.3 结果复用。详细口径、V2/V3 变化及误报限制见 [V3 最终报告](V3_FINAL_REPORT.md) 与 [V3.3 交付记录](HUANG_V33_DELIVERY.md)。

## 短样片验收

短片范围为原片 12:50.00–13:08.00；横屏 1920×1080，竖屏 1080×1920，均为 H.264/AAC、25 fps、18.00 秒。文件大小分别约 3.94 MB 与 3.22 MB。两个文件均完整 FFmpeg 解码通过。0、9、17.9 秒代表帧检查确认时码推进、原始三人全景保留，竖屏使用全宽画面入框，无拉伸和人物裁切；面部曲线显示对应真实帧值并随时间变化。原片音频在 0、9、16 秒三个采样点偏移均为 0 秒，相关系数范围 `0.999974–0.999994`。

![暖白横竖样片代表帧](huang_warmwhite_hv_samples_contact.jpg)

## 完整成片验收

横屏已导出：1920×1080，25 fps，H.264/AAC，108.68 秒，28,776,502 字节。两条音轨总时长一致，完整 FFmpeg 解码通过。音频在片头、约中点及尾段三个 3 秒区间分别对齐源片 770.00、824.00、874.68 秒，最佳偏移均为 0 秒，归一化相关系数为 `0.999985–0.999990`。

竖屏已导出：1080×1920，25 fps，H.264/AAC，108.68 秒，23,190,785 字节。完整 FFmpeg 解码通过。片头、中段、尾段三处抽帧确认全画幅原片均保留三人，信息面板不遮挡原片；源画面按横幅比例完整排入竖屏画布。短片横竖版音频偏移均为 0 秒；完整横屏和竖屏片头、中段、尾段六组音频比较偏移均为 0 秒，相关系数范围 `0.999986–0.999990`。

![完整横屏代表帧](huang_warmwhite_full_landscape_frames.jpg)

![完整竖屏代表帧](huang_warmwhite_full_portrait_frames.jpg)

## 复现、性能与局限

```bash
.venv/bin/python scripts/render_review_samples.py '<source.mp4>' outputs/huang_v33 '<out.mp4>' --orientation landscape --start 770 --end 878.68
.venv/bin/python scripts/render_review_samples.py '<source.mp4>' outputs/huang_v33 '<out.mp4>' --orientation portrait --start 770 --end 878.68
.venv/bin/python scripts/verify_warmwhite_delivery.py '<source.mp4>' publish/Huang_V33_WarmWhite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine
node --test tests/behavior_engine/compare_page.test.cjs
```

全片导出使用 CPU H.264。竖屏渲染墙钟 4:20.13，最大常驻内存 1,954,188 KB，无 swap；详细计时在 `outputs/huang_v33/warmwhite_portrait.time.log`。横屏渲染约 4 分 45 秒完成，未单独包裹资源计时。两次渲染期间 GPU 未参与编码；V3.3 算法运行和 8GB 显存采样记录见 [V3 最终报告](V3_FINAL_REPORT.md) 与本地 `outputs/huang_v33/` manifest/log。对照页已在本机浏览器实测：点击 13:27.76 后 V2 跳至源片 807.76 秒、V3.3 跳至片内 37.76 秒；双路播放时原片时码差约 0.06 秒，V2 静音，V3.3 保留原声。对照服务须支持 HTTP Range 和 UTF-8 路径以便 H.264 随机 seek；禁用脚本时另有单路媒体片段链接回退。按钮逻辑也有 Node VM 回归用例。没有人工标注或人工核听的项目继续标作未验证。当前交付为可观察行为辅助画面，不推断动机、人格、欺骗或内心情绪。
