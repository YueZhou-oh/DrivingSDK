#!/usr/bin/env bash
set -euo pipefail

export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# 根据当前硬件配置通信优化，先清除外部环境中可能不兼容的配置。
unset TORCH_HCCL_ZERO_COPY HCCL_OP_EXPANSION_MODE
if ! DEVICE_NAME="$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')"; then
  echo "Error: Failed to detect NPU model. Check the torch_npu and CANN environment." >&2
  exit 1
fi

case "${DEVICE_NAME}" in
  Ascend950*|Ascend910_95*)
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    ;;
  Ascend910_93*|Ascend910C*)  # A3
    export TORCH_HCCL_ZERO_COPY=1
    ;;
  *)  # 910B 及其他型号均不启用这两项优化
    ;;
esac
echo "[npu] device=${DEVICE_NAME} TORCH_HCCL_ZERO_COPY=${TORCH_HCCL_ZERO_COPY:-unset} HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-unset}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FASTWAM_DIR="${FASTWAM_DIR:-${SCRIPT_DIR}/../FastWAM}"
BASE_TRAIN_SCRIPT="${FASTWAM_DIR}/scripts/train_zero1.sh"

# 默认训练参数，可通过脚本参数覆盖
DEFAULT_NPROC_PER_NODE=8
DEFAULT_TASK_NAME="libero_uncond_2cam224_1e-4"
BATCH_SIZE=16
MAX_STEPS=1000

# 先使用默认值，后面根据参数覆盖
NPROC_PER_NODE="${DEFAULT_NPROC_PER_NODE}"
TASK_NAME="${DEFAULT_TASK_NAME}"

# 标记是否已经显式设置过，兼容位置参数写法
NPROC_SET=0
TASK_SET=0

HYDRA_ARGS=()

# 统一解析参数：同时兼容位置参数和 --key=value / --key value 格式
while [[ $# -gt 0 ]]; do
  case "$1" in
    --nproc_per_node)
      NPROC_PER_NODE="${2:?Error: --nproc_per_node requires a value}"
      NPROC_SET=1
      shift 2
      ;;

    --nproc_per_node=*)
      NPROC_PER_NODE="${1#*=}"
      NPROC_SET=1
      shift
      ;;

    --nproc-per-node)
      NPROC_PER_NODE="${2:?Error: --nproc-per-node requires a value}"
      NPROC_SET=1
      shift 2
      ;;

    --nproc-per-node=*)
      NPROC_PER_NODE="${1#*=}"
      NPROC_SET=1
      shift
      ;;

    --task)
      TASK_NAME="${2:?Error: --task requires a value}"
      TASK_SET=1
      shift 2
      ;;

    --task=*)
      TASK_NAME="${1#*=}"
      TASK_SET=1
      shift
      ;;

    --batch-size)
      BATCH_SIZE="${2:?Error: --batch-size requires a value}"
      shift 2
      ;;

    --batch-size=*)
      BATCH_SIZE="${1#*=}"
      shift
      ;;

    --max-steps)
      MAX_STEPS="${2:?Error: --max-steps requires a value}"
      shift 2
      ;;

    --max-steps=*)
      MAX_STEPS="${1#*=}"
      shift
      ;;

    --)
      shift
      HYDRA_ARGS+=("$@")
      break
      ;;

    *)
      # 兼容旧写法：
      # bash test/train_performance.sh 4 libero_uncond_2cam224_1e-4
      if [[ "${NPROC_SET}" -eq 0 && "$1" =~ ^[0-9]+$ ]]; then
        NPROC_PER_NODE="$1"
        NPROC_SET=1
      elif [[ "${TASK_SET}" -eq 0 && "$1" != *=* && "$1" != --* ]]; then
        TASK_NAME="$1"
        TASK_SET=1
      else
        # 其他全部作为 Hydra 参数透传
        HYDRA_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

EXTRA_ARGS=(
  "task=${TASK_NAME}"
  "num_workers=10"
  "${HYDRA_ARGS[@]}"
  "batch_size=${BATCH_SIZE}"
  "max_steps=${MAX_STEPS}"
)

NUM_MACHINES="${NNODES:-1}"
MACHINE_RANK="${NODE_RANK:-0}"

if [[ ! -f "${BASE_TRAIN_SCRIPT}" ]]; then
  echo "Error: ${BASE_TRAIN_SCRIPT} does not exist." >&2
  exit 1
fi

if [[ -z "${RUN_ID:-}" ]]; then
  RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
fi

export RUN_ID

echo "[launch] nproc_per_node=${NPROC_PER_NODE} num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK} run_id=${RUN_ID}"

LOG_DIR="$(pwd)/logs"
mkdir -p "${LOG_DIR}"

LOG="${LOG_DIR}/${TASK_NAME}_${RUN_ID}.log"

echo "[log] ${LOG}"

CONFIG="${FASTWAM_DIR}/configs/task/${TASK_NAME}.yaml"
CONFIG_BAK="${CONFIG}.bak_${RUN_ID}"

if [[ ! -f "${CONFIG}" ]]; then
  echo "Error: ${CONFIG} does not exist." >&2
  exit 1
fi

# 训练开始时间
start_time=$(date +%s)

# 备份 config
cp "${CONFIG}" "${CONFIG_BAK}"

restore_config() {
  if [[ -f "${CONFIG_BAK}" ]]; then
    mv -f "${CONFIG_BAK}" "${CONFIG}"
  fi
}

cleanup() {
  restore_config
}

# 设置信号捕获，如果训练
#   正常退出（EXIT）
#   用户中断（SIGINT）
#   Kill终止请求（SIGTERM）
#   命令执行失败（ERR）
# 可以自动还原对config文件的修改
trap restore_config EXIT SIGINT SIGTERM ERR
# ##################################################################

# 修改 config 中的 batch_size 和 max_steps
sed -i -E "s/^([[:space:]]*batch_size:[[:space:]]*).*/\1${BATCH_SIZE}/" "${CONFIG}"
sed -i -E "s/^([[:space:]]*max_steps:[[:space:]]*).*/\1${MAX_STEPS}/" "${CONFIG}"

set +e

(
  cd "${FASTWAM_DIR}"

  bash "${BASE_TRAIN_SCRIPT}" \
    "${NPROC_PER_NODE}" \
    "${EXTRA_ARGS[@]}"
) 2>&1 \
  | sed '/^\[launch\] nproc_per_node=/d' \
  | tee "${LOG}" \
  | grep --line-buffered -Ei "speed=[0-9.]+[[:space:]]*step/s|samples/s|loss=|error|runtimeerror|traceback|oom|out of memory|killed"

TRAIN_STATUS=${PIPESTATUS[0]}

set -e

# 训练结束时间
end_time=$(date +%s)
e2e_time=$((end_time - start_time))

echo "------------------ Final result ------------------"

# samples/s 是最近 10 步的滑动平均。取 30、40、... 步的不重叠窗口，
# 排除前 20 步后，用总样本数 / 总耗时汇总吞吐和平均每步耗时。
read -r TrainingTime ActualSPS MeasuredSteps < <(
  python - "${LOG}" "${NPROC_PER_NODE}" "${NUM_MACHINES}" "${BATCH_SIZE}" "${TRAIN_STATUS}" <<'PY_STATS'
import math
from pathlib import Path
import re
import sys


def summarize():
    if int(sys.argv[5]) != 0:
        raise ValueError("training failed; performance statistics are unavailable")
    text = Path(sys.argv[1]).read_text(errors="replace")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    global_batch = int(sys.argv[2]) * int(sys.argv[3]) * int(sys.argv[4])
    warmup_steps, window_size = 20, 10
    records = {}
    for block in re.split(r"(?=epoch=\d+\s+step=\d+/\d+\s+loss=)", text):
        step = re.match(r"epoch=\d+\s+step=(\d+)/(\d+)\s+loss=", block)
        rate = re.search(r"([0-9.eE+-]+)\s*samples/s", block)
        if step and rate:
            records[int(step[1])] = (int(step[2]), float(rate[1]))
    if not records:
        raise ValueError("no training throughput records found")
    totals = {total for total, _ in records.values()}
    if len(totals) != 1:
        raise ValueError("inconsistent total step counts in training log")
    total_steps = totals.pop()
    if max(records) != total_steps:
        raise ValueError("training is incomplete or the final throughput record is missing")
    if total_steps <= warmup_steps:
        raise ValueError("no measured steps remain after 20 warmup steps")
    if (total_steps - warmup_steps) % window_size:
        raise ValueError("measured steps must be a multiple of the 10-step logging window")
    elapsed = 0.0
    for end in range(warmup_steps + window_size, total_steps + 1, window_size):
        if end not in records:
            raise ValueError(f"missing throughput record at step {end}")
        rate = records[end][1]
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid throughput at step {end}")
        elapsed += window_size * global_batch / rate
    measured_steps = total_steps - warmup_steps
    print(f"{elapsed / measured_steps:.6f} {measured_steps * global_batch / elapsed:.6f} {measured_steps}")


try:
    summarize()
except (OSError, ValueError) as exc:
    print(f"[performance] {exc}", file=sys.stderr)
    print("NA NA 0")
PY_STATS
)

# loss：取最后 20 个 loss 的平均值
ActualLoss=$(
  grep -oE "(^|[[:space:]])loss=[0-9.eE+-]+" "${LOG}" \
    | awk -F'loss=' '{print $2}' \
    | tail -n 20 \
    | awk '{sum += $1} END {if (NR > 0) printf "%.6f", sum / NR; else print "NA"}' \
    || true
)

if [[ -z "${ActualLoss}" ]]; then
  ActualLoss="NA"
fi

echo "Measured Training Steps : ${MeasuredSteps} (excluding first 20 warmup steps)"
echo "Training Time per step : ${TrainingTime} s"
echo "E2E Training Time : ${e2e_time} s"
echo "Final Performance images/sec : ${ActualSPS}"
echo "Final Train Loss : ${ActualLoss}"

exit "${TRAIN_STATUS}"
