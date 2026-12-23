# LeRobot PI0.5 Ascend NPU 推理优化

本交付包提供用于官方 LeRobot 的 PI0.5 Ascend NPU 推理优化补丁。

## 1. 包内容

- `lerobot_pi05_npu_inference_b74a551.patch`：推理优化补丁。
- `README.md`：安装和运行用法。
- `LICENSE`：许可。

## 2. 官方基线

| 项目 | 值 |
| --- | --- |
| 官方仓库 | [huggingface/lerobot](https://github.com/huggingface/lerobot) |
| 官方基线 | [`b74a551d38f6cf33ddde8e55b0c6f5a9b0c42e85`](https://github.com/huggingface/lerobot/commit/b74a551d38f6cf33ddde8e55b0c6f5a9b0c42e85)，LeRobot 0.5.2 |

## 3. 优化范围

- Ascend TorchAir 编译 Prefix 和 Denoise 双图，复用前缀 KV，并启用视觉 PFA、融合 QKV 和 AdaRMS folding。
- Selective-99 INT8 覆盖 Prefix 的部分投影和视觉 `fc2`，Action Expert 保持 BF16，去噪使用 AB2 六步。
- batch=1 全优化路径默认开启 Token 压缩。首条请求保留完整视觉序列，后续压缩视觉 Token，文本只裁掉右侧 padding。

主要实现在 `src/lerobot/policies/pi05/`、`src/lerobot/quantization/` 和 `scripts/npu/pi05/`。应用补丁后可用 `git diff --cached --stat` 查看文件差异。

## 4. 环境准备

验证环境为 Ascend 910B1、驱动 25.5.0、CANN 9.2.0、Python 3.12.13、PyTorch 与 torch-npu 2.10.0、Transformers 5.5.4。

```bash
source /path/to/Ascend/cann/set_env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -c 'import torch, torch_npu, tbe; assert torch.npu.is_available()'
```

## 5. 拉取官方基线

```bash
export DELIVERY_DIR=/absolute/path/to/pi05-delivery
export LEROBOT_BASE=b74a551d38f6cf33ddde8e55b0c6f5a9b0c42e85
export PATCH_FILE="$DELIVERY_DIR/lerobot_pi05_npu_inference_b74a551.patch"

GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/huggingface/lerobot.git lerobot
cd lerobot
GIT_LFS_SKIP_SMUDGE=1 git checkout --detach "$LEROBOT_BASE"
test "$(git rev-parse HEAD)" = "$LEROBOT_BASE"
test -z "$(git status --porcelain)"
export LEROBOT_REPO="$PWD"
```

## 6. 校验并应用补丁

```bash
cd "$LEROBOT_REPO"
git apply --check "$PATCH_FILE"
git apply --index "$PATCH_FILE"
git diff --cached --check
```

只在工作树仍对应本补丁时，可用下面的命令撤销这些改动。

```bash
git apply --reverse --check --index "$PATCH_FILE"
git apply --reverse --index "$PATCH_FILE"
```

## 7. 安装与检查

```bash
cd "$LEROBOT_REPO"
python -m pip install --no-build-isolation -e '.[pi]'
python -m scripts.npu.pi05.infer --help
```

## 8. 准备模型

下载 LeRobot 官方 PI0.5 LIBERO Quantiles BF16 快照，其中包含权重、前后处理配置和归一化统计。[官方 checkpoint](https://huggingface.co/lerobot/pi05_libero_finetuned_quantiles_v044/tree/b6bfb493bc0f21c4ab24d816409ea3cebf5e43bd)

```bash
cd "$LEROBOT_REPO"
export PI05_BF16_MODEL="$PWD/outputs/pi05/models/pi05-libero-bf16"
export PI05_MODEL="$PWD/outputs/pi05/models/pi05-libero-sel99-int8"
export PI05_TOKENIZER="$PWD/outputs/pi05/models/paligemma-tokenizer"
export NPU_DEVICE=npu:0

hf download lerobot/pi05_libero_finetuned_quantiles_v044 \
  --revision b6bfb493bc0f21c4ab24d816409ea3cebf5e43bd \
  --local-dir "$PI05_BF16_MODEL"
```

首次下载 PaliGemma tokenizer 时，先接受模型条款并执行 `hf auth login`。[PaliGemma tokenizer](https://huggingface.co/google/paligemma-3b-pt-224)

```bash
hf download google/paligemma-3b-pt-224 \
  tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json added_tokens.json config.json \
  --local-dir "$PI05_TOKENIZER"
```

部署前在 CPU 上导出 RTN 权重并组装 Selective-99 INT8 checkpoint。两步的输出目录须尚未创建。组装脚本会把 BF16 快照的处理器配置和统计文件复制到 `PI05_MODEL`。

```bash
PI05_RTN_SOURCE="${PI05_MODEL}-rtn-source"
python scripts/npu/pi05/make_int8_rtn_perchannel_source.py \
  --fp-model-path "$PI05_BF16_MODEL" --output-dir "$PI05_RTN_SOURCE"
python scripts/npu/pi05/make_selective_positive_quant_pi05_checkpoint.py \
  --fp-model-path "$PI05_BF16_MODEL" --quant-model-path "$PI05_RTN_SOURCE" \
  --source-manifest "$PI05_RTN_SOURCE/selection_provenance.csv" --output-dir "$PI05_MODEL"

test -f "$PI05_MODEL/config.json"
test -f "$PI05_MODEL/model.safetensors"
test -f "$PI05_TOKENIZER/tokenizer.json"
```

## 9. 统一 Policy E2E 入口

在仓库根目录运行：

```bash
export PI05_CARD=${PI05_CARD:-2}
npu-smi info -t proc-mem -i "$PI05_CARD" -c 0
ASCEND_RT_VISIBLE_DEVICES="$PI05_CARD" python -m scripts.npu.pi05.infer \
  --int8-model-path "$PI05_MODEL" --tokenizer-path "$PI05_TOKENIZER" \
  --device "$NPU_DEVICE" --warmup 10 --iterations 100 \
  --output-dir outputs/pi05/full-e2e
```

结果保存在 `--output-dir`：`summary.json` 中的 `weighted_mean_ms` 是 E2E 时延，`iteration_records.csv` 是逐次记录，`actions_full_e2e.npy` 是动作输出。更多参数见 `python -m scripts.npu.pi05.infer --help`。

## 10. 常见问题

- 找不到 `tbe` 或 TorchAir 时，重新加载目标机器的 CANN 环境，并确认 Python 用的是与驱动及 CANN 配套的 torch-npu。
- 权重检查失败时，确认传入的是完整 Selective-99 INT8 运行时 checkpoint，并保留处理器 sidecar。
- 开启压缩时，如果有效文本超出长度限制，缩短指令或使用 `--token-compression off`。

可用优化开关：`--graph-compile`、`--quantization`、`--ab2` 和 `--token-compression on|off`，默认均开启。
