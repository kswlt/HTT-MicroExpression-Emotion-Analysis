# 行为引擎 V3 优化与回归计划

[审计依据](CODEX_AUDIT.md) · [按时码复核](../audit_v3/index.html) · [基准指标](../audit_v3/baseline/metrics.json)

本轮截至审计和诊断。以下改动均待实施。优先以左侧人物 13:05.00–14:38.68 验收，同时保留全片负样本和其他人物动作。禁止通过逐条改事件或仅提高阈值获得表面改善。

## 1　统一人物、证据和时间来源

**证据与影响**　专项有效脸 21,929 帧；主线同帧有效脸中心横向命中专项框 7,041 帧。13:05 后分别 2,329 与 753 帧。26 个视觉峰在目标框外，6 个无法定位。13:16.60 明确串人，14:09.36 同一人两路压眉相差 0.862。主线缺测也会切碎原子窗并影响 OAO、基线和规则。

**改动顺序**

1. `behavior_engine/stage1/face/target_tracker.py`、`mediapipe_backend.py`、`features/store.py` 落盘 source_frame、PTS、track、人物映射、原始框和裁剪变换、首检/重检/预测/保持/插值/无观测、质量原因、478 点和原始系数。身份不确定就断开，禁止把估计值计作有效检测。先保存两路，按可验证的身份与质量选择输入。
2. `pipeline_runner.py`、`stage2/runner.py`、`baseline/multilevel.py` 令专项数据在 Stage2 前可用并纳入缓存指纹。对目标单建基线和触发序列，全局、他人和身份不明事件分轨保留。按有效连续观测计算速度及起峰末，缺测截断另记原因。
3. `stage2/evidence/pack_builder.py`、`stage4/timeline/builder.py`、`scripts/render_v2_ui.py` 统一 event_id、原子主指标、人物和 PTS。每个原子独立选择前、起、峰、末、后，标出恢复缺失。峰按该指标定义和有向变化选择，区分原始最大值与偏离最大值。全景回退保留比例并注明无脸框。音频半开结束与末帧分别存储。

**验收**　对 0103、0081 和 0115 做固定帧回放，目标 UI 中未标明的异人事件为 0，来源不明显示 unknown。核验每项 UI 动作能追到同人同 PTS 原始行；同帧两路冲突不生成强结论。逐一核对证据图像帧号、目标和峰值，时间标签与实际源帧一致。分别报告目标有效覆盖、身份切换、误关联、未关联、分段数、短动作召回；不得靠隐藏全部事件通过。

## 2　把缺测和不确定性传到界面，先修手与宏表情

**证据与影响**　38 帧未过质量仍有读数。手速全空，22 次触脸全部零时长，0106 有 7 次；默认显示修正改变 1,243 帧第一分类。0081 和 0115 说明错误可进入标题和规则。

**改动顺序**

1. `stage1/pose/{target_body,pose_backend}.py`、`hands/hands_backend.py` 保存每关节可见度、手 ID、腕肘连接、归属与观测龄期。多人手按人体和轨迹分配，无法确定保留 unknown。速度用同手位移除真实时间差和有效肩宽。近脸、遮挡、可能接触分开。单视图肩髋角改称画面内侧倾。采样无返回保持 null。
2. `stage2/triggers/{common,channels}.py` 区分未采样和明确否定，按时戳及连续手轨迹评估过程，保留独立动作、原子证据和不完整状态。先做手部归属和采样修复，再评估是否需要改阈值。
3. `scripts/render_v2_ui.py`、`stage2/clustering/clusterer.py` 将概率转移和没有独立证据的反差加分隔离、默认关闭。原始七类保留，UI 可隐藏未验证宏表情。保留浅紫白底，动作曲线在无效帧断开，估计值与真实采样分开。不要在无证据时写“平稳”“否”。平滑仅作辅助，给出原值、测量时间和状态。

**验收**　原始输出哈希不变，新增自动测试覆盖 quality=0、miss、held、无手、两人交叉、跨采样帧、切镜和静止。无效值伪装实测为 0，默认概率转移为 0。验证 805.36、810.40 的手与发丝，813.72 的侧脸，787.76 和 850.44 的短眨眼。已知位移合成序列核对手速单位；真实接触精度只在人工确认后报告。

## 3　恢复本地语音并校验停顿归属

**证据与影响**　V2 无转录，110 条停顿、57 个纯停顿簇。重点窗 11 次停顿中 8 次与另一 VAD 完全冲突。直接将全局 mask 当人物发言会影响说话抑制、时间关联与报告。

**改动顺序**　`stage1/audio/perceiver.py`、`speaker_match.py`、`active_speaker.py`、`configs/default.yaml` 加本地路径和依赖预检，指定中文，实际消费推理迭代器后才记录成功。CUDA 缺库时退出该进程，再用 CPU INT8；保存设备、错误、时间戳和原文。复核 Silero 与能量 VAD 分歧。ASR 段、语音轮次和人物身份分列，无法确认就 unknown。`stage2/triggers/channels.py`、`stage3/context/retriever.py`、UI 按重叠时长连接事件与转录，区分全局静音、说话间隔和某人未发言，只有音频时不生成局部动作标题。

**验收**　空音轨、缺包、缺权重、缺 CUDA 库和中途失败均有测试；正常路径的文字、起止、设备、重试状态可追溯。逐条听审重点 11 窗和对应有声对照，标记重叠语音、人名不确定性。报告字错率、停顿精确率/召回、边界误差、说话人覆盖及误归属。未核实身份的归属数必须为 0。不得仅以产生转录作为质量验收。

## 后续实验和 8 GB 约束

- `stage1/optical_flow/local_flow.py` 先比较固定裁剪、框归一、稳定点相似配准和亮度扰动，记录对齐内点、方向、脸宽归一速度。对照真实眨眼和嘴动的峰值保留率。当前 LK 实验有退化，暂不部署。仅在本地权重、torch/torchvision 兼容且收益可验证时测试 RAFT-Small 候选帧对。
- `core/model_manager.py` 接入真实模型生命周期。逐进程顺序运行视觉、ASR、局部复核，HSE 先保留 CPU。记录整卡基线、峰值、采样间隔、耗时、失败和卸载后余量。当前只有单独 ASR 的整卡采样，禁止据此假定全流程显存安全。保留规则、本地模型、Codex 文件桥接，暂不加载额外大模型。
- `core/config.py`、缓存与 stage manifest 保存合并后的有效配置、Git 提交、依赖版本、模型校验、源文件哈希和每阶段输入摘要。新根目录按版本隔离，特别注意旧 runner 自动追加 v2。基准只读，严禁对旧根使用 force。

## 复现流程

在仓库根目录 Bash 执行。需要本机 FFmpeg、FFprobe 和带 NumPy、OpenCV、SciPy、Pillow 的 Python。现有环境无项目 .venv，系统 Python 可用但有 SciPy 版本警告。ASR 使用本机独立环境，不需联网。示例为本机现有资源，只读已有视频及模型。输出必须是新目录。

```bash
set -euo pipefail
v=(outputs/SNH48*御三家*/v2)
src=("$HOME"/Downloads/*御三家*mp4)
ui=(publish/SNH48御三家_V2_UI/*mp4)
d=$(mktemp -d "$PWD/audit_v3/recheck.XXXXXX")
mkdir "$d/focus"
s=scripts/audit_v3
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/behavior_engine
python3 "$s/benchmark.py" "$v" "$d/replay" --clips
python3 "$s/flow_probe.py" "$v" >"$d/flow.txt"
ffmpeg -v error -i "$src" -vn -ar 16000 -ac 1 "$d/audio.wav"
ffmpeg -v error -ss 785 -i "$src" -t 93.68 -c:v libx264 -crf 16 -preset veryfast -c:a aac "$d/focus/13m05.mp4"
py="$HOME/luyin/.venv/bin/python"
model="$HOME/luyin/models/large-v3-turbo"
export HF_HUB_OFFLINE=1
"$py" "$s/asr_probe.py" "$d/audio.wav" "$model" --samples >"$d/asr_cpu.jsonl"
libs=$(find "$HOME"/luyin/.venv/lib/python*/site-packages/nvidia/ -type d -name lib | paste -sd :)
if ! LD_LIBRARY_PATH="$libs" "$py" "$s/asr_probe.py" "$d/audio.wav" "$model" --cuda >"$d/focus/asr.jsonl" 2>"$d/cuda.txt"; then
  "$py" "$s/asr_probe.py" "$d/audio.wav" "$model" >"$d/focus/asr.jsonl"
fi
python3 "$s/benchmark.py" "$v" "$d/baseline" --asr "$d/asr_cpu.jsonl"
cmp "$d/replay/metrics.json" "$d/baseline/metrics.json"
python3 "$s/focus.py" "$v" "$ui" "$d/focus/asr.jsonl" "$d/review"
"$py" "$s/vad_probe.py" "$d/audio.wav" "$d/review/events.csv" >"$d/focus/vad.jsonl"
python3 "$s/gallery.py" "$d"
echo "$d/index.html"
```

无语音环境时可单独运行 benchmark.py 和 flow_probe.py。benchmark 限定本片哈希、25 fps 与 V2 数据契约，检查 PTS、事件唯一性及覆盖、OAO 校验并重算当前渲染器；不会重跑 CV。metrics 的四值数组依次为最小值、中位数、P95、最大值。samples.csv 为 [start,end) 的 75 帧窗口，事件结束点按 V2 包含处理，peak 为存储原始值（含未通过质量的排错值），ui 为锚帧模拟值，候选含所有人物。ASR 按段重合附带上下文，不代表逐字对齐。重点帧表 quality 为有效标志，非评分。短片为重编码回看副本，定量分析使用原片。产物在本机保留，不随源码提交。

## 回归记录和验收方法

首次基准为 [metrics.json](../audit_v3/baseline/metrics.json) 和 [samples.csv](../audit_v3/baseline/samples.csv)，另一次 [重放](../audit_v3/replay/metrics.json) 与其逐字节一致。现有代码仅做诊断，生产算法没有改后指标。历史渲染需锁定基线提交或使用归档结果，不用新渲染器反推旧版。

|检查项|V2 / 原算法|同数据诊断对照|解释|
|---|---:|---:|---|
|默认概率转移导致首类改变|1,243 帧|增益 0 时 0 帧|仅为显示消融，不代表分类准确率|
|冻结脸旋转 5° 的 DIS 残差|4.0612|配准后 0.2687|单位为 128 裁剪像素|
|850.44 秒眨眼残差|0.7347|配准后 0.3628|可能削弱真动作|
|13:05 后转录|0 段|本地独立转录 47 段|人物均 unknown，尚未听审|

以后每次单项变更在独立目录保存 before/after、差值、提交、配置、权重、硬件、耗时、显存及回退原因，附受影响窗口。先跑现有测试和针对性回归，再同源重提取并复测。新数据契约变更时加只读适配器，不改历史文件。

人工复核时先盲看原片，再看候选。逐人标注动作类型、起峰末、可见性、是否截断、说话人和不确定项，分歧复审。按时间段分组，重叠片段不得跨开发和留出集。同人同类按一对一时间匹配，报告事件级精确率、召回、峰时误差、普通片段每分钟误报、无效帧展示率和缺测率；单帧点事件单列。匹配容差先据人工一致性确定并冻结。未确认样本不计准确率。后续另补跨场景留出视频，验证后再导出 V3 数据、浅紫白底 UI 与 V2/V3 报告。
