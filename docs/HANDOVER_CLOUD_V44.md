# 云端 V4.4 与本机交接补遗

## 哪条链路是默认

- 仓库根目录保留本机 V3.7 四阶段流水线与原节目 12:50–14:38.68 的暖白横竖版。基准代码起点为 `8a9a2346857475005e14f1543711779877001137`。优先沿这条已验证的原片链路开发；专业 AU 校验完成以前，不能把面部几何系数当作 FACS AU。
- [云端 V4.4 工程快照](../experiments/cloud-v44/)独立保留，含 AU、动态表情资格门、语音、运动、LLM/VLM、配置、测试、脚本。其历史记录的源码提交短哈希为 `7d1aac6`，本分支从校验过的发行归档导入，不声称保留了原云端 Git 对象。两条历史有重名模块和入口，不共享虚拟环境，不将 V4.4 静默覆盖到根目录。
- [暖白历史渲染源码](../experiments/cloud-warmwhite/archive-replay/README.md)保存真实测量版与人工证据复核版。它们使用剪辑归档 30 fps、95.57 秒，而不是本机原节目 25 fps、108.68 秒的重点段。[`static-draft`](../experiments/cloud-warmwhite/static-draft/)只是有明确模拟标识的版式草图，不作为任何成片输入。

## 实际运行记录

| 模块 | 本机默认 V3.7 | 云端 V4.4 实测与失败边界 |
|---|---|---|
| 面部与 AU | MediaPipe 用于几何系数。V3.7 将手脸二维投影与脸部有效性分开，实测特征 2702→2704 / 2717；无本机专业 AU 验收 | LibreFace DISFA/RepVGG 权重用 CPU 实跑。归档 57–63.30 秒 106/189 帧有效，83 帧被偏航门控（±25°），连续最长缺测 21 帧。缺测不是人脸跟丢，不用插值或放宽门控凑覆盖 |
| 动态表情 | HSEmotion 是静态外观对照，非经过验证的动态分类 | S2D、DFER-CLIP CPU 各真跑 9 次；两者在说话段分歧，DFER-CLIP 的惊讶分数还从约 0.52 升到停帧对照约 0.84；静默控制覆盖不足。S4D 取得的是预训练骨干而非完整分类器。均不准进入发布数据 |
| 肢体 | MediaPipe 加时序与人体尺度规则；实跑确认手速观察增加是可用测量变多，不是准确率提升。2D 投影不能证明接触 | 双侧姿态及手部关键点真实运行，189 帧窗口 123 帧有至少一手；另有无法归属的手部 ROI。没有已验收的独立细粒度动作分类或跨人因果归属 |
| 语音 | ASR/VAD 有实测，V3.7 39 条转录和 13 个语音区间；混合音轨不可直接归属个人 | 云端 CPU Whisper/VAD 有证据，正式 CUDA 未由云端验证。说话人未知时必须保留 unknown |
| 高层推理 | 语境观察可结合原片、结构化证据和人工复核；无独立准确率 | 0.5B Qwen CPU 能走通，但重排后仍偏向首选项，不能上线。Qwen3 4B/8B、Qwen2.5-VL 3B/7B 只有来源、接口或部署预检证据，未获得这一串行配置的完整 GPU 前向与峰值显存实测 |

完整来源、许可线索和权重摘要在 [models.json](../experiments/cloud-v44/configs/deploy44/models.json)、[部署手册](../experiments/cloud-v44/docs/V4_4_LOCAL_8GB.md)、[AU 门控报告](../experiments/cloud-v44/docs/V4_4_AU_AUDIT.md)及[动态表情实验](../experiments/cloud-v44/docs/V4_4_DYNAMIC_EXPRESSION.md)。允许下载并不等于允许再分发或发布模型。没有人工真值不报准确率。

## 云端快照单独运行

```bash
cd experiments/cloud-v44
bash scripts/deploy44.sh setup --profile local-8gb
bash scripts/deploy44.sh download --profile local-8gb
bash scripts/deploy44.sh doctor --profile local-8gb
bash scripts/deploy44.sh smoke /绝对路径/短片.mp4 ./runs/gpu-smoke --profile local-8gb
bash scripts/deploy44.sh run /绝对路径/短片.mp4 ./runs/huang-01 --profile local-8gb
```

这套生产候选配置默认 4B 文本 + 3B 视觉、各模型分阶段串行，避免显存叠加；实际 GPU 结果和峰值要在 8GB 机器记录。云端的 CPU 接口通过不能替代本机试跑。本机默认已验证的原节目渲染入口与命令详见 [HANDOVER.md](HANDOVER.md)。

## 大文件分离与校验

| 私有交接素材 | SHA-256 | 用途 |
|---|---|---|
| KH-V3.7-基准与暖白双版样片.zip | `bd4f9ee5b483f9d1349793f048ba8569d6eeeea294bcefc1f566504dc83cc163` | 两支 18 秒真实样片、回归数据、解码同步核验、人工标注模板 |
| V4.4-单片验证报告与证据.zip | `763ebdc4e4a2a544450c8cacaa8cf5641784c1232b67b59d1f3cc75c0e48797c` | CPU AU、动态模型、推理与渲染实验的原始证据 |
| V4.4-本地部署完整源码.zip | `25f39797e2b5f0e230a9dfe8319193187b8589fccbb8d15837719f8a044b160b` | 云端 V4.4 源码导入的原归档 |
| KH-warm-archive-renderers-code.zip | `b72f9434e19cb5898ab38df2d7f23cbfaf12ccdc775a7a304ed8721307a8db34` | 暖白云端历史渲染原始代码 |

分别通过交接消息的私有下载获取；不把私人入口写进 Git。原节目仍由本机持有，精确复现所需 SHA-256 为 `82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`；样片不是精确复现时的输入替代。权重仅从发布者来源下载，不从此 Git 分支中取。

## 本次归档复验

本机 FFmpeg 4.4 不识别云端归档旧版的 `-fps_mode passthrough`。交接改为等价的 `-vsync 0`，解码失败时关闭管道并给子进程关闭时限，防止挂住。原云端归档 ZIP 保持不变。在快照目录中用本机 Python 3.11 运行 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --import-mode=importlib -p no:cacheprovider -q tests/behavior_engine tests/v4`，129 项通过，含横竖版尺寸和 AAC 音频检查。这不代表真实模型已通过本机 GPU 验收。静态草图的参考画面不放 Git，可从私有「暖白科学纪录片-源码与诊断.zip」获取；原包 SHA-256 为 `70c88a2ebd36dedccd0448f8064c5d2e468b2e81211820de0e063726ca631888`。

补充：根目录 `scripts/fetch_v3_asr_model.py` 使用公开 deepdml CTranslate2 仓库的固定版本。联网阶段用 ASR Python 3.11 运行 `python scripts/fetch_v3_asr_model.py models/large-v3-turbo`；在原本机可对已有目录传入 `--check`，不联网、不覆盖。已对照公开 LFS 元数据并计算本机文件的 SHA-256，确认主 `model.bin` 一致。本机旧环境的配置和 tokenizer 文件不等于这次固定版本的公开快照，因此新下载的整套目录需要重新跑短段，不能宣称严格复现原转录。脚本验证本机二进制和旁文件存在，正式长段验证另做。
