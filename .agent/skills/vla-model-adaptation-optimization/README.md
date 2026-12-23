# VLA / 世界模型 NPU 适配与优化

把**含训练 pipeline 的 VLA（视觉-语言-动作）与世界模型**从 GPU(CUDA) 迁移到昇腾 NPU、做性能优化，
并产出可入库的交付件（迁移 patch、`test/` 训练脚本、README、`MIGRATION_LOG.md`）。
方法论提炼自本仓 `model_examples/` 已适配语料与官方迁移调优文档。

流程分**迁移 → 优化 → 交付**三步；每一步的判据、手段与硬约束见 [`SKILL.md`](./SKILL.md)。

## 使用方法

向 AI 助手调用该 skill，说明要迁移的模型与卡数即可触发，例如：

```text
基于 skill：vla-model-adaptation-optimization
把 spirit-v1.5 迁移到昇腾 NPU，完成八卡训练上的迁移与优化，产出交付件。
```

补充阶段要求可以约束执行质量，例如「先采 profiling 再动手」「一次只加一项优化」「中性/负收益一律回退」。
完整示例见下节。

## 使用示例：Spirit-v1.5 八卡迁移与优化

### 原始 prompt

```text
基于 skill：vla-model-adaptation-optimization
把 spirit-v1.5 迁移到昇腾 NPU，完成**八卡训练**上的迁移与优化，产出交付件。
**优化阶段要求做到极限**：先量后猜（先采 profiling 定瓶颈类别，再动手）；一次只加一项优化；
每一项都要有量化收益与精度对齐；中性/负收益一律回退并记录在案。不要浅尝辄止，
把 profiling 指出的瓶颈逐个打掉，直到继续投入不再有可测收益为止。
```

### 执行结果

一轮会话内完成迁移、优化、交付三阶段，交付件落在 `model_examples/Spirit-v1.5/`：

- **迁移 patch**：`spirit-v1.5.patch`
- **训练脚本**：`test/env_npu.sh`、`train_full_8p.sh`（精度）、`train_performance_8p.sh`（性能）；
  两个脚本均端到端冒烟跑通并正确提取 FPS / Loss
- **文档**：`README.md`、`MIGRATION_LOG.md`
  （逐处「改了什么 + 为什么 + 为什么工具兜不住 + 审计结论」+ 优化项数值 + 基线）
- **依赖**：`requirements.txt`（NPU 版，无 flash-attn）
- 工作区产物（不入库）：`model-card.md`、`pitfalls.md`、`smoke_forward.py`、`dev_run.sh`

优化从一次开箱 profiling 起步（量得瓶颈：通信未掩盖 31%、FSDP Linear 粒度导致小包通信激增），
逐项 A/B + loss 对齐，各项收益如下：

| 手段 | 收益 |
| --- | --- |
| FSDP wrap 粒度 Linear → block（Qwen3VLTextDecoderLayer / Qwen3VLVisionBlock / BasicTransformerBlock） | +13% |
| `param_dtype` → bf16 | +14% |
| `reduce_dtype` → bf16 | +5% |
| Qwen3VLTextRMSNorm 融合 | +10% |
| Qwen3VLRoPE 融合 | +3% |
| `get_placeholder_mask` 融合 | +3% |
| fused AdamW | +3% |

批量图像预处理为中性收益，已回退并记录在案。

**结果**（8p · global 256 · batch 32/卡 · num_workers 32）：开箱 5.15 s / 49.7 → 优化后 3.55 s / **72.2 samples/s**（+45%）；
loss 60 步 0.59 → 0.08 呈下降趋势，无 NaN / Inf。
