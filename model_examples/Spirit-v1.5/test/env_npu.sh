#!/bin/bash
# 0 关 / 1 Level1（默认）/ 2 Level2。官方建议值就是 2。
export TASK_QUEUE_ENABLE=2

# ---- CPU 绑核（15/15）----
# 0 关（默认）/ 1 粗粒度 / 2 细粒度。不设 = 不绑核。
export CPU_AFFINITY_CONF=1

# ---- 显存（11/15；长序列模型建议开）----
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# ---- 杂项 ----
export TOKENIZERS_PARALLELISM=false   # 关 tokenizer 多进程告警
export WANDB_MODE=offline             # 离线环境

if command -v msnpureport >/dev/null 2>&1; then
    # 容器里必须带 --docker：不带的话命令**直接失败**（连 `-r` 读当前级别都报
    # 「should be used with --docker」）—— 语料里这段在容器中一直是空操作。
    # 这里用「读一次级别」来探测，不依赖 /.dockerenv 这类运行时特定标记。
    MSP_ARGS=""
    if ! msnpureport -r >/dev/null 2>&1 && msnpureport --docker -r >/dev/null 2>&1; then
        MSP_ARGS="--docker"
    fi
    for i in $(seq 0 7); do
        msnpureport $MSP_ARGS -g error -d $i >/dev/null 2>&1
    done
    msnpureport $MSP_ARGS -e disable >/dev/null 2>&1
fi

echo "[env_npu.sh] NPU environment configured."
