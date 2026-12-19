# Behavior Engine V2.0（进行中）

独立、可离线、可插拔推理的多模态行为分析引擎。当前已完成 **工程审计 + 统一数据协议 v2.0 + 核心接口/缓存/版本 manifest + 旧 V6 适配器**；后续按 `docs/v2/03_MIGRATION_PLAN.md` 的 Phase 1–6 渐进实施。

核心原则：

- `behavior_engine` 是系统主体；大模型只是可插拔 `Reasoner`。
- 默认配置 `cloud_api_enabled: false`；无任何云 API 也能运行基础规则/报告。
- 旧 `scripts/v5`、`scripts/v6`、`scripts/extract.py` 保持不变；V2 产物写到 `outputs/<video>/v2/`，不覆盖旧结果。
- 时间轴使用真实 PTS 秒；缺失值显式 `null`，不填 0；MediaPipe Blendshape 不冒充 FACS AU。

## 快速验证

```bash
python -m behavior_engine.cli validate-config
python -m behavior_engine.cli import-v6 <video_name> --legacy-dir outputs/<video_name>
python -m unittest discover -s tests/behavior_engine -v
python -m unittest tests.v6.test_pipeline_v6 -q
```

文档：

- `docs/v2/01_AUDIT_AND_ARCHITECTURE.md`
- `docs/v2/02_DATA_PROTOCOL.md`
- `docs/v2/03_MIGRATION_PLAN.md`
