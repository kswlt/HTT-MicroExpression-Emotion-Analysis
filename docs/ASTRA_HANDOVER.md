# Astra 核心实验交接

实验分支 experiment/astra-core-20261220，基点 869d00b。保留主线、交接分支和 V3.7 的只读输出。当前是离线研究入口，不驱动 UI。产物在本 worktree 的 outputs/astra，原始视频、权重、连续帧和大数组未入 Git。小型统计、失败输出和计时在 docs/astra。没有人工真值，所有复核为 Codex 观察。

## 已落盘的实测

- 1dc0db0、c1b3e3e。Qwen3-VL-2B Q4_K_M 配 Q8 视觉投影。在 804、806、807.2、808.8、810.4、811.6 秒多帧问答，倒序漏两项。原分辨率逐张且至少 1024 图像 token 时，13/13 都答右侧俯靠，和 802、808 等直立帧冲突。不得直接用于事件归属。
- 29f5705。12:50–14:38.68 单镜头左侧，25 Hz，2717 帧。原 V3.7 没有这条专业 AU。LibreFace RepVGG DISFA 严格载入 12 项，逐帧保留 raw 和裁剪至 0–5 的 intensity。五点 LMEDS、三点刚性、五点最小二乘分别有 2634、2488、2641 帧。共同 2623 对相邻帧的鼻梁位移 P95 为 2.902→2.500 px，AU 一阶平均绝对差 P95 为 0.1042→0.1030，P99 为 0.2210→0.2213。三点在大笑处丢点严重，不能用筛剩的低抖动子集证明优越。ls5 仍在 813.04–814.24 缺 31 帧。probe 字段严禁合并。
- eae9835。DFER-CLIP DFEW fold1，153416449 参数，严格载入。23 窗中 3 个缺帧拒绝，20×4 次前向。冻结、倒放、下部固定各改变 2、1、2 个首类。783.96 起可见露齿笑，旧窗口均值首类 disgust，新 happy 0.9913。809.24 起正放 happy 0.3025，冻结 surprise，倒放 disgust。宏表情只做研究。原始分数见 dynamic.jsonl。
- fccefff。姿态 5 Hz，以肩宽归一，连续腕高过同侧肩，取离同侧耳最近点，另记独立手点。旧 proximity 三段。新高腕段 804.8–806.0、808.4–809.0，各有 4 帧手点。810.4 是肩前整理，保留旧原子事件。短峰用半高宽、局部眼口相对光流和眼裂或 AU 独立对照。试跑后沿用 V3 原幅度参数，见 temporal_matched.log.txt。67 个短眼部峰中 55 个证据同向，792.40 原片眼裂明显缩小但未必全闭。仅 3/16 口部峰、0/3 笑峰同向，不可据此删除旧结果。25 fps 无微表情识别验收。
- 7501940。中右人脸配对有效 2399/2717，单镜头座位顺序。双向纹理对照 4182 个有观测的座位帧，正向位移误差 P95 0.082 个脸高，仅相对检测器。809.08–811.72 两端追踪未会合，原日志中该行 0 是空集默认值，不代表误差为零。Qwen3-4B 文本 Q4_K_M 测试 7 次，ASR 单独输入仍编造抬腕时刻，混合输入仍会擅认发言者，一次达到 220 token 上限。禁止自动发布。原项目测试 85 passed。

## 扩展实验

- 46565c4、acebbce。冻结了 19 个窗口的三种间距和外部测试源。Intel 独立留出为另一人物、另一摄像机、12 Hz、1615 帧的头姿视频，Git blob 4a6ee1adf4be27d3f3db9ddc635eef1628d4d1ba。早期 SHA 取自下载中的文件，入口阻止使用。完整文件核对远端 blob 后重新锁定。与访谈分开统计，闭唇只作候选倾听外观。
- ca8d963。4B 文本生成上限从 220 到 512，原失败测试保留，复测 6/6。七次输出均自然结束，仍不保证内容。S2D 在 timm 1.0.15 下先后报 helpers 路径和 Block(drop) 不兼容。独立目录 0.6.13 解决，无修改第三方源码。
- e9a2ed9、c6883f4。Qwen3-VL 4B/8B 各 15 次，原分辨率三图、结构化、混合与视觉倒序，整卡采样峰值 4322/6838 MiB。4B 混淆秒和毫秒；8B 把 808 秒腕高 −1.15 解释为正。两者都能指出自评演技不足与从配角磨练的相容性，但不能任其推断说话者身份或笑的动机。
- 580167d。跨 24 个正脸校准帧建立个人模板，不平滑 AU。源视频鼻梁位移 P95 2.48→2.54，独立片 1.99→2.55，否决。424e4d。改用四个内侧平面锚点后，31 帧都取得 LibreFace 原始诊断值。AU25 与唇缝相关 0.362，与绝对偏航 −0.772，不能解除原门控。独立视频侧脸可取的 20 帧中唇缝相关 0.059。OpenFace 3.0 MLT 也取到 31 帧 8 通道原值，但增加 10% 裁剪边距可使逐帧最大通道差的 P95 达 0.491，未核实训练列序，不作 AU 强度替代。
- S2D 本机严格载入 split01 与 MobileFaceNet。CPU 第一批完成 20 个采样窗口后进程 143 退出，保留分片。导出固定 16×224×224×3 RGB uint8 到 opset 17，包含预处理。默认 CUDA 首窗最大差 0.000167 超过预设 1e−4，禁用 TF32 后 20 窗七维最大绝对差 2.98e−7。第一张计算图 3369 个节点有 CUDA 执行记录。完整 57 个采样条件中 51 个可用、6 个缺测，另做 34 次倒放和冻结。入口 22.73 秒，整卡采样峰值 1160 MiB。

## 第二轮进度快照

- e35eb01。Intel 每 5 秒取连续 16 帧，27 窗中 18 窗通过几何检查。840 帧起露齿笑，两模型都给 happy；900 帧起笑容消退仍给 happy；1020 帧起明显皱眉，两者都给 sad，不能从皱眉推出悲伤。1440 帧起 S2D 和 DFER-CLIP 分歧。后者首批运行中断，24 号窗口起续跑。无外部人工 FACS 或情绪真值。
- c54f644。固定参考 ECC 让鼻梁位移 P95 在原片和外片都增加，拒绝。独立镜像裁剪重检全部 76 个缺 AU 帧，按鼻尖到下巴高归一，最长 31 帧中两路唇缝比值相关 0.925。813.32/813.40/813.52 原视图 0.162/0.015/0.176，镜像 0.174/0.017/0.174。只支持合唇再张开，仍然缺有效 AU，同一模型重检不是独立人工真值。
- 8B 分席裁剪三联图共 9 次，另 2 次只做语义。两段均选中第二张抬腕，时刻 805.40、808.80，模型把手侧报错，第一组还把中间人的俯身误归给右侧。810.40 右侧俯靠在两组都选中。上部纹理追踪相对 809.04 到 810.44 估计左移 160、下移 59 像素，双向差约 0.06 个脸高，811.64 升至约 0.21。该方法在完整观测控制上的 P95 误差 0.091，保留为补充轨迹。不能声称接触或动机。原片 811.60 中间人物又朝右转，抵触“此后停止互动”。自动转录提示提到游戏后回到综艺设想，语义可相容，未确认说话人，未亲耳核听。

## 本机复现实验入口

在当前分支根目录使用 Bash。源路径用下方单一文件 glob，inputs 会核对视频、各阶段清单及逐帧身份。已有 outputs/astra 不可直接重跑。新实验建空目录链接已有运行时，所有数据在新目录独立写入。不要切换原 worktree。示例命令按顺序执行。环境见 scripts/astra 中固定摘要和 docs/astra 计时，CPU Python 3.11、torch 2.6.0+cpu、torchvision 0.21.0+cpu、timm 1.0.15、onnx 1.17.0、numpy 1.26.4、opencv-python-headless 4.11.0.86；旧环境 mediapipe 0.10.21、ORT 1.32.0。S2D 单独 timm 0.6.13。

```bash
set -eu
P=outputs/astra/env/bin/python
M=../ort-cuda-20261220/.venv/bin/python
W=../../../Kahuang-source/models/face_landmarker.task
D=$(mktemp -d outputs/astra-run-XXXXXX)
for p in outputs/astra/{weights,DFER-*,S2D-*,s2d_deps,sysroot,llama-b13529,holdout.mp4,of_*.py,of_*.pth}
do
  ln -s "$(realpath "$p")" "$D/"
done
A=(/home/kswlt/Downloads/SNH48总决选御三家专访完整版*.mp4 ../../../Kahuang-source/outputs/huang_v37 "$D")
"$P" scripts/astra/measure.py "${A[@]}"
"$P" scripts/astra/measure.py "${A[@]}" --ls5
for s in compare dynamic ablation temporal
do
  "$P" scripts/astra/$s.py "${A[@]}"
done
for s in peers external lips
do
  "$M" scripts/astra/$s.py "${A[@]}" "$W"
done
"$P" scripts/astra/texture.py "${A[@]}"
"$P" scripts/astra/texture.py "${A[@]}" --upper
for s in viewpoint check_registration align_video inner openface_probe side
do
  "$P" scripts/astra/$s.py "${A[@]}"
done
"$P" scripts/astra/sampling.py "${A[@]}" dfer
"$P" scripts/astra/sampling.py "${A[@]}" s2d 0 20
"$P" scripts/astra/sampling.py "${A[@]}" s2d 20 13
"$P" scripts/astra/export_s2d.py "${A[@]}"
"$M" scripts/astra/s2d_gpu.py "${A[@]}"
"$M" scripts/astra/independent.py "${A[@]}" s2d
"$P" scripts/astra/independent.py "${A[@]}" dfer
for s in blind individual fuse
do
  "$P" scripts/astra/$s.py "${A[@]}"
done
"$P" scripts/astra/joint.py "${A[@]}" 4
"$P" scripts/astra/joint.py "${A[@]}" 8
"$P" scripts/astra/focused.py "${A[@]}"
for n in ls5.jsonl paired.json dynamic.jsonl temporal.json peers.jsonl texture.json
do
  ln -s "../$n" "$D/complete/"
done
"$P" scripts/astra/test_real.py "$D/complete"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$M" -m pytest --import-mode=importlib -q tests/behavior_engine tests/v6
```

当前可直接运行 `outputs/astra/env/bin/python scripts/astra/test_real.py outputs/astra/complete`。命令为单项实测整理，未在新目录整体从零重放。下一步把分数与 AU、眼口变化以共同时间窗和明确缺测标记接入图谱，增加语义证据引用校验，盲评主动说话与倾听，继续做跨视频短峰对照。禁止在主线直接启用分类。

## 双人完整竖版 · feature/kh-duo

从工作树根目录复用 outputs/duo/interaction.json 和 global_audio/audio/mono.wav。原片 SHA 固定。仅渲染 12:50 至 14:38.68。已有成片拒绝覆盖。

```bash
../ort-cuda-20261220/.venv/bin/python -m behavior_engine.duo.portrait ~/Downloads/*御三家*mp4 outputs/duo
../ort-cuda-20261220/.venv/bin/python -m behavior_engine.duo.check_portrait ~/Downloads/*御三家*mp4 outputs/duo
```

输出 outputs/duo/portrait_full/KH_1250_portrait.mp4 和 checks.json。1080×1920，2717 帧，25 fps，108.68 秒。全片解码通过，八帧原片对照平均绝对像素差均低于 2.12，四处音频互相关偏移均为零。未核听或逐字校对。

显示取两个模型的等权均值，按 16 帧窗口中心就近选择，隐藏低于 9% 的项，最多四项，不重归一化。文字为窗口值，条长在相邻有效窗口内做视觉过渡。缺测保留。AU 为 LibreFace 强度。虹膜是相对偏移，无法定位注视对象。转录段无法证实说话人切换。NOTES 为本片 Codex 复核文案，包含原帧观察和 ASR 语境，无心理真值。该入口不启动本地语言模型。
