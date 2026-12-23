#!/bin/bash
# ============================================================================
# Spirit-v1.5 性能训练脚本（8 卡，NPU）—— 报 FPS
#
# 用法：
#   bash test/train_performance_8p.sh --dataset_path=xxx --model_path=xxx [--backbone_path=xxx]
#
# 可选：PROFILE=1 开启 Ascend profiling（环境开关，不做成命令行参数）
# ============================================================================

set -uo pipefail

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
if [ -f "${CUR_DIR}/env_npu.sh" ]; then
    source "${CUR_DIR}/env_npu.sh"
fi


# ---------------------------------------------------------------------------
# 默认参数
# ---------------------------------------------------------------------------
Network="Spirit-v1.5"
ROOT_DIR=$(pwd)

num_npus=8
batch_size=32                 # 每卡 micro batch（无梯度累积，global = 32 × 8 = 256）
max_train_steps=1000
perf_steps=300                # 性能统计取最后 N 步的均值
num_workers=32
prefetch_factor=8
norm_num_samples=2000         # 性能跑用较小样本量加速启动（不影响 FPS，只影响 norm stats 数值）
seed=42

dataset_path=""
model_path=""
backbone_path=""
output_dir=${ROOT_DIR}/output

master_port=${MASTER_PORT:-29500}

# ---------------------------------------------------------------------------
# 解析 --key=value
# ---------------------------------------------------------------------------
for para in "$@"; do
    if [[ $para == --num_npus=* ]]; then
        num_npus=${para#*=}
    elif [[ $para == --batch_size=* ]]; then
        batch_size=${para#*=}
    elif [[ $para == --max_train_steps=* ]]; then
        max_train_steps=${para#*=}
    elif [[ $para == --perf_steps=* ]]; then
        perf_steps=${para#*=}
    elif [[ $para == --dataset_path=* ]]; then
        dataset_path=${para#*=}
    elif [[ $para == --model_path=* ]]; then
        model_path=${para#*=}
    elif [[ $para == --backbone_path=* ]]; then
        backbone_path=${para#*=}
    elif [[ $para == --output_dir=* ]]; then
        output_dir=${para#*=}
    elif [[ $para == --num_workers=* ]]; then
        num_workers=${para#*=}
    elif [[ $para == --seed=* ]]; then
        seed=${para#*=}
    elif [[ $para == --master_port=* ]]; then
        master_port=${para#*=}
    fi
done

# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------
if [[ ! "$max_train_steps" =~ ^[1-9][0-9]*$ ]]; then
    echo "[Error] max_train_steps must be a positive integer." >&2
    exit 1
fi
if [[ "$dataset_path" == "" ]]; then
    echo "[Error] para \"dataset_path\" must be configured."; exit 1
fi
if [ ! -d "$dataset_path" ]; then
    echo "[Error] dataset path \"$dataset_path\" does not exist."; exit 1
fi
if [[ "$model_path" == "" ]]; then
    echo "[Error] para \"model_path\" must be configured."; exit 1
fi
if [ ! -f "$model_path/model.safetensors" ] || [ ! -f "$model_path/config.json" ]; then
    echo "[Error] model_path must contain model.safetensors and config.json."; exit 1
fi

global_batch_size=$((batch_size * num_npus))
if [[ ! "$perf_steps" =~ ^[1-9][0-9]*$ ]]; then
    echo "[Error] para \"perf_steps\" must be a positive integer (got \"${perf_steps}\")."; exit 1
fi
if [ "${perf_steps}" -gt "${max_train_steps}" ] 2>/dev/null; then
    echo "[Warn] perf_steps(${perf_steps}) > max_train_steps(${max_train_steps})：实际只有 max_train_steps 步参与统计"
fi

# ---------------------------------------------------------------------------
# 设备可见性
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
    _visible_devices=""
    for ((_i = 0; _i < num_npus; _i++)); do
        _visible_devices="${_visible_devices:+${_visible_devices},}${_i}"
    done
    export ASCEND_RT_VISIBLE_DEVICES="${_visible_devices}"
fi

# ---------------------------------------------------------------------------
# profiling（环境开关，默认关）
# ---------------------------------------------------------------------------
if [ "${PROFILE:-0}" = "1" ]; then
    export PROFILE_STEPS=5
    export PROFILE_SKIP_FIRST=10
    export PROFILE_DIR=${CUR_DIR}/output/profile_out
fi

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
CaseName=${Network}_bs${global_batch_size}_${num_npus}p
LOG_DIR=${CUR_DIR}/output/${CaseName}
mkdir -p "$LOG_DIR" "$output_dir" || exit $?
LOG_FILE=${LOG_DIR}/train.log
RESULT_FILE=${LOG_DIR}/${CaseName}_result.log
rm -f -- "$RESULT_FILE" || exit $?

echo "=========================================="
echo " Network        : ${Network}"
echo " NPUs           : ${num_npus}"
echo " global batch   : ${global_batch_size}"
echo " max steps      : ${max_train_steps}"
echo " dataset        : ${dataset_path}"
echo " model          : ${model_path}"
echo " backbone       : ${backbone_path}"
echo " log            : ${LOG_FILE}"
echo "=========================================="

start_time=$(date +%s)

model_args=(--data_root "$dataset_path" --pretrained_path "$model_path")
if [ -n "$backbone_path" ]; then
    model_args+=(--backbone_path "$backbone_path")
fi

torchrun \
    --nproc-per-node=${num_npus} \
    --master-port=${master_port} \
    train.py \
        "${model_args[@]}" \
        --output_dir "${output_dir}" \
        --batch_size ${batch_size} \
        --max_train_steps ${max_train_steps} \
        --save_steps 1000000000 \
        --log_interval 25 \
        --num_workers ${num_workers} \
        --prefetch_factor ${prefetch_factor} \
        --norm_num_samples ${norm_num_samples} \
        --wandb_mode disabled \
        --seed ${seed} \
    2>&1 | tee "$LOG_FILE"
status=$?
if [ "$status" -ne 0 ]; then
    echo "[Error] Training or log recording failed (exit $status). See $LOG_FILE." >&2
    exit "$status"
fi

end_time=$(date +%s)
e2e_time=$((end_time - start_time))

# ---------------------------------------------------------------------------
# 结果提取
# ---------------------------------------------------------------------------
last_step=$(grep -aoE "Step [0-9]+/[0-9]+, Loss [^,]+, StepTime " "$LOG_FILE" | tail -n 1)
if [[ "$last_step" != "Step $max_train_steps/$max_train_steps, Loss "* ]]; then
    echo "[Error] Training did not reach step $max_train_steps. See $LOG_FILE." >&2
    exit 1
fi

number='[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?'
FinalLoss=$(sed -nE "s/^Step [0-9]+\/[0-9]+, Loss ($number), StepTime $/\1/p" <<< "$last_step")
if [ -z "$FinalLoss" ]; then
    echo "[Error] No numeric loss was recorded for the final step. See $LOG_FILE." >&2
    exit 1
fi

step_time=$(grep -aE "Step [0-9]+/[0-9]+, .*StepTime " "$LOG_FILE" \
    | tail -n "$perf_steps" \
    | sed -nE "s/.*StepTime ($number)s.*/\1/p" \
    | awk '$1 > 0 {sum += $1; count += 1} END {if (count > 0) print sum / count}')
if [ -z "$step_time" ]; then
    echo "[Error] No positive step time was recorded. See $LOG_FILE." >&2
    exit 1
fi

FPS=$(awk -v batch="$global_batch_size" -v time="$step_time" 'BEGIN {printf "%.2f", batch / time}')
EstimatedTrainingTime=$(awk -v steps="$max_train_steps" -v time="$step_time" 'BEGIN {printf "%.1f", steps * time}')

{
    echo "Network       = ${Network}"
    echo "DeviceType    = $(uname -m)"
    echo "CaseName      = ${CaseName}"
    echo "BatchSize     = ${global_batch_size}"
    echo "WorldSize     = ${num_npus}"
    echo "MaxSteps      = ${max_train_steps}"
    echo "ActualFPS     = ${FPS}"
    echo "EstimatedTrainingTime = ${EstimatedTrainingTime}"
    echo "ActualLoss    = ${FinalLoss}"
    echo "E2ETrainingTime = ${e2e_time}"
    echo "StepTime      = ${step_time}"
} | tee "$RESULT_FILE" || exit $?

echo ""
echo "结果已写入: ${RESULT_FILE}"
