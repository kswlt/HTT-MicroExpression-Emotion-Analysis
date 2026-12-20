# 黄婷婷专项 V3.3（12:50–片尾）增量交付

本版本在 V3.2 的 12:50.00–14:38.68（源时码 770.00–878.68 秒、25 fps、2717 帧）上，只调整快速转头后的光流质量门控。原件、V3.1/V3.2 目录和成片保持不变。

## 变更与针对性证据

V3.2 原片 13:27.56–13:27.80 连续帧显示左侧目标人物快速转头；[原片连续帧图](huang_headturn_contact.jpg)。V3.2 的 DIS+人脸配准在 13:27.84 得到 0.7051 肩宽/秒的局部残差，当帧头部角速度已降到 62.18°/秒，因而旧门控接受它；事件层后来把 13:27.84–13:27.88 降为 `confounded`，但 Stage1 仍把数值保留为有效光流。

V3.3 的 `behavior_engine/v3/motion.py` 在 `fast_rotation` 后再屏蔽两次可配准观测，标记 `rotation_recovery`。不复制、不插值、不记零值。该时段 13:27.60、13:27.84、13:27.88 光流均为缺测，13:27.92 恢复有效。快速转头的 yaw 及姿态观测仍保留。

V3.2→V3.3 的比较脚本输出在 [`v32_v33_benchmark.json`](v32_v33_benchmark.json)：相同 2717 帧、有效面部观测均为2702；原子事件 191→184，簇均为71。候选数保持50，背景/context保持108，受干扰事件33→26。光流事件25→18；旧版移除的8个全标为 `confounded`，新增的1个也标为 `confounded`。其他触发器计数和候选事件 ID 均不变。该结果支持“减少转头余波进入有效光流”，不能代表准确率或召回率提升；没有人工标注真值。

单元测试覆盖快速转头后两次配准的抑制、缺帧后恢复重置；全套 `tests/behavior_engine`：56 passed，1条 NumPy/SciPy 版本警告。

## V3.3 视频

V3.3 四阶段分析数据：[`outputs/huang_v33`](../outputs/huang_v33)。本地 ASR 的完整自动转录：[SRT](../outputs/huang_v33/audio/zh.srt) · [词级 JSONL](../outputs/huang_v33/audio/transcript.jsonl)；39段均为自动生成、说话人 unknown，待人工核字。

短样片：[横屏](../publish/huang_v31_samples/review_landscape_v33_stamped.mp4) · [竖屏](../publish/huang_v31_samples/review_portrait_v33_stamped.mp4)，取原片 13:10–13:28，18 秒、450帧。全段：[横屏](../publish/huang_v31_samples/full_landscape_v33_stamped.mp4) · [竖屏](../publish/huang_v31_samples/full_portrait_v33_stamped.mp4)，取原片 12:50–片尾，108.68秒、2717帧。所有片段保留原声，身体/手部栏显示最近实测时码及年龄；超过0.24秒显示不可用。

完整片均通过 FFmpeg 全片解码。横屏 1920×1080，28,779,632 字节；竖屏 1080×1920，23,168,705 字节。两者 H.264/AAC、25 fps。各自与源片对应音轨均为869,440个8 kHz单声道样本，零延迟相关系数0.999991915。抽查 V3.3 短片13:27.84以及完整片代表帧；移动/姿态面板、自动转录待核提示、人物画面和原片时间均可见。未做实体手机试播或全片逐帧人工观看。

## 可复现命令

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/behavior_engine
python3 scripts/compare_v3_runs.py outputs/huang_v32 outputs/huang_v33 --output docs/v32_v33_benchmark.json
```

V3.3 处理运行复用了内容哈希一致的 face/body/macro/peers/audio；motion 用18.464秒重算，stage1 0.596秒、stage2 0.141秒、stage3 7.325秒、Stage4 H.264 46.262秒。完整暖白横竖导出由 `scripts/render_review_samples.py` 完成。ASR 说话人仍全部 unknown、文本待人工核字；AU/FACS 没有可用权重及真实输出；全流程 GPU 峰值、独立人工留出集和动作/人物真值仍未验证。上述问题不得据此声称已解决。
