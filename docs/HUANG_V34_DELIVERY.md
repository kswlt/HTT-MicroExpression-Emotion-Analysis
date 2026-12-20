# 黄婷婷专项 V3.4 暖白版交付与复核记录

## 本轮范围

源视频为 Downloads 中原始节目文件，SHA-256 `82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`。本轮沿用已校验的 V3.3 上游观测（原片 12:50.00–14:38.68，2,717 帧，25 fps），重新运行事件/推理/展示下游并生成暖白版横竖视频。没有重跑昂贵视觉模型或 ASR，没有修改 V2、V3.3 产物；结果单独放在 `outputs/huang_v34c` 和 `publish/Huang_V34_WarmWhite`。本轮无付费 API、无远程推送。

## 原片动作复核（机器视觉辅助观察，不是人工真值）

检查了 5 fps 连续帧以及关键时刻宽画面；代表帧见 [13:23 左右连续帧](huang_1323_hair_sequence_5fps.jpg) 和 [13:28–13:32 三人语境](huang_1328_1332_context_5fps.jpg)。原片中，左侧黄婷婷在约 13:24.4 将画面右侧的手抬向自己的耳侧/头发，约 13:26 放下；约 13:28.4 再次抬手整理头发，约 13:30.4 手在肩发附近。同期中间人物低头并与右侧人物手持的物件有互动；右侧人物可见微笑，之后身体向中间倾。没有清楚画面证明头发碰到其他人；二维画面不足以确认中间/右侧手部是否物理接触。黄婷婷没有明确、连续的转向两人或打断动作证据。后续片段里中间人物重新面向前方，但仅凭时序不能归因于黄婷婷动作。

自动转录在 13:17.38–13:26.36 与第一段整理头发时间重叠，后一段 13:26.42–13:29.82 覆盖第二段附近；两段说话人均为 unknown，文本仍待核听。音频保留于视频，但本轮没有人工听审，不能把字幕当作已核实对白或人物发言。

支持的观察是两次可见的顺发/整理头发动作，以及中间和右侧同框互动。反证/限制是未见明确的头发接触、黄婷婷明确注视后作出提醒，或中间人物因她的动作改变行为。现有画面只能说明时间上的并行，不能确定“吃醋”“提醒”或因果；也不能据此断言不存在这些动机。

## 可复用的 Stage2 修正及实测对照

V3.3 将 3 个左手靠近本人脸部投影的原子事件放在 `candidate`，语义容易被误读为人与人互动。本轮保留事件 ID、原始几何值、帧边界及 onset/apex/offset，只把这三条 `left_proximity` 的角色改成 `context`，并在复核页和视频中标注“靠近本人脸部投影；二维不证明接触”。其余事件未被删除或改时间。

自动回归结果见 [role_benchmark.json](../outputs/huang_v34c/stage2/role_benchmark.json)：184 条事件 ID 完全相同；所有 onset/apex/offset 完全相同；candidate 50→47、context 108→111、confounded 26→26。此结果只验证了语义角色变更范围与未改事件时间边界，不是准确率或误报率提升证据，没有逐帧人工真值。

事件例 `target_focus.left_proximity.20115`：原片 13:24.60–13:25.40，5 次样本，未完整（窗口边界截断），交互线索为 false，峰值二维投影重叠量为 2。另两条约 13:28.4–13:28.6 和 13:30.4–13:30.8。生成的 [交互复核简报](HUANG_1250_INTERACTION_REVIEW.md) 记录可见证据、反证与不确定项。未把个别动作手工改写成模型检测结果。

![横屏事件叠加关键帧抽查](huang_v34_landscape_event_check.jpg)

关键帧上低质/缺测值显示“缺测”或“不可用”，不是零值；身体、手部指标继续显示观测状态和原片时间。当前曲线/条仍是 MediaPipe Blendshape 映射系数，不是 FACS AU 或内心情绪概率。AU 本轮没有接入或验证。

## 新交付视频

新文件和验证清单：

- [短横屏 12:50–13:08](../publish/Huang_V34_WarmWhite/short_landscape_1250_1308_r2.mp4)
- [短竖屏 12:50–13:08](../publish/Huang_V34_WarmWhite/short_portrait_1250_1308_r2.mp4)
- [重点横屏 13:20–13:38](../publish/Huang_V34_WarmWhite/short_landscape_1320_1338.mp4)
- [重点竖屏 13:20–13:38](../publish/Huang_V34_WarmWhite/short_portrait_1320_1338.mp4)
- [全范围横屏 12:50–片尾](../publish/Huang_V34_WarmWhite/full_landscape_1250_tail.mp4)
- [全范围竖屏 12:50–片尾](../publish/Huang_V34_WarmWhite/full_portrait_1250_tail.mp4)
- [V2/V3.4 同时码本机对照页](../publish/Huang_V34_WarmWhite/compare.html)
- [完整视频解码与音频同步记录](../publish/Huang_V34_WarmWhite/verification.json)
- [短样片解码与音频同步记录](../publish/Huang_V34_WarmWhite/verification_samples.json)

完整横屏 SHA-256 `bbbbcbf90fd1da82124612796e4289e41a690731a862e81ead0f120b205682a4`，28,949,768 字节，1920×1080，25 fps，108.68 秒，H.264/AAC。完整竖屏 SHA-256 `ea55ad12ca601a119e37120582c548f44392308875232523721b278387eea536`，23,447,982 字节，1080×1920，25 fps，108.68 秒，H.264/AAC。均经 FFmpeg 全文件解码。

三个音频抽样区间分别比较源片 770.00、824.00 和 874.68 秒与输出 0、54.00 和 104.68 秒；横竖版各抽样的最佳偏移均为 0 秒，归一化相关系数 `0.9999857–0.9999895`。短片亦有独立多点同步记录。注意该检查验证抽样的原声对齐，不是逐样本全片校验。

渲染使用 CPU H.264，GPU 未参与渲染。全横屏墙钟 4:53.32，最大 RSS 1,858,112 KB，无 swap；全竖屏墙钟 4:37.68，最大 RSS 1,956,772 KB，无 swap。计时日志在 `outputs/huang_v34c/warmwhite_landscape.time.log` 和 `warmwhite_portrait.time.log`。这是渲染资源值，不是分析阶段显存测试。

对照页已通过本机浏览器实际加载，能读到同源 V2/V3.4 标题、关键时码按钮、转录/事件/报告链接；点击 13:24.60 后页面报告定位到该节目时码。浏览器窗口较窄，视觉上不能完整同时展示双视频；MP4 文件本身由 FFmpeg 完整解码，最终代表帧已直接检查。V2/V3.4 在桌面大窗口下的双路同步播放和真实扬声器核听未在本轮完成。

## 测试及状态

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine`：60 passed。
- `node --test tests/behavior_engine/compare_page.test.cjs`：3 passed。
- Python `compileall`、`git diff --check`：通过。
- `verify_warmwhite_delivery.py --profile v34_samples` 与 `--profile v34_full`：通过；FFmpeg 完整解码及抽样音频同步通过。
- V2/V3.4 对照页在本机入口载入；关键时码可定位。页面当前默认较窄窗口的双视频画面布局体验仍需桌面环境复看。

准确率、召回率、人物识别准确度、情绪分类准确度和 ASR 字错率均未验证。ASR 未经人工听审、说话人未知；无 FACS AU 通道；没有独立手部检测模型确认 2D 姿态；接触深度、真实意图和因果无法由单机位画面确认。没有新增模型安装，8GB 显存下新增模型路线也未测试。

## 复现

```bash
.venv/bin/python scripts/benchmark_huang_stage2_roles.py outputs/huang_v33 outputs/huang_v34b
.venv/bin/python scripts/verify_warmwhite_delivery.py '<source.mp4>' publish/Huang_V34_WarmWhite --profile v34_samples --output publish/Huang_V34_WarmWhite/verification_samples.json
.venv/bin/python scripts/verify_warmwhite_delivery.py '<source.mp4>' publish/Huang_V34_WarmWhite --profile v34_full --output publish/Huang_V34_WarmWhite/verification.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine
node --test tests/behavior_engine/compare_page.test.cjs
```
