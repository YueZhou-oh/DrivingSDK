#!/usr/bin/env bash

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

CONFIG="configs/bevdet/bevdet-stbase-4d-stereo-512x1408-cbgs.py"
NUM_NPU=8
BATCH_SIZE=8
MAX_EPOCHS=24
WORKERS_PER_GPU=${BEVDET4D_WORKERS_PER_GPU:-4}
WORK_DIR="${ROOT}/output/bevdet4d"
PERFORMANCE=0
FP16=0
VALIDATE=0
NO_PRETRAINED=0
NO_BEVDET4D_PATCH=0
DISABLE_PATCHES=()

for argument in "$@"; do
    case "${argument}" in
        --config=*) CONFIG=${argument#*=} ;;
        --num_npu=*) NUM_NPU=${argument#*=} ;;
        --batch-size=*) BATCH_SIZE=${argument#*=} ;;
        --max-epochs=*) MAX_EPOCHS=${argument#*=} ;;
        --workers-per-gpu=*) WORKERS_PER_GPU=${argument#*=} ;;
        --work-dir=*) WORK_DIR=${argument#*=} ;;
        --performance) PERFORMANCE=1 ;;
        --fp16) FP16=1 ;;
        --validate) VALIDATE=1 ;;
        --no-pretrained) NO_PRETRAINED=1 ;;
        --no-bevdet4d-patch) NO_BEVDET4D_PATCH=1 ;;
        --disable-patch=*) DISABLE_PATCHES+=("${argument#*=}") ;;
        -h|--help)
            echo "Usage: bash migrate_to_ascend/train.sh [--performance] [--fp16] [--validate]"
            echo "       [--num_npu=N] [--batch-size=N] [--max-epochs=N]"
            echo "       [--workers-per-gpu=N]"
            echo "       [--config=PATH] [--work-dir=PATH]"
            echo "       [--no-pretrained]"
            echo "       [--no-bevdet4d-patch] [--disable-patch=NAME]"
            echo "Multi-node env vars: NNODES NODE_RANK MASTER_ADDR MASTER_PORT"
            exit 0
            ;;
        *)
            echo "Unknown argument: ${argument}" >&2
            exit 2
            ;;
    esac
done

if [[ "${etp_running_flag:-}" != "true" ]]; then
    source "${ROOT}/migrate_to_ascend/env_npu.sh"
fi

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29501}
[[ "${NUM_NPU}" =~ ^[0-9]+$ && "${NUM_NPU}" -gt 0 ]] || {
    echo "--num_npu must be a positive integer" >&2
    exit 2
}
[[ "${NNODES}" =~ ^[0-9]+$ && "${NNODES}" -gt 0 ]] || {
    echo "NNODES must be a positive integer" >&2
    exit 2
}
[[ "${NODE_RANK}" =~ ^[0-9]+$ && "${NODE_RANK}" -lt "${NNODES}" ]] || {
    echo "NODE_RANK must be in [0, NNODES)" >&2
    exit 2
}

export BEVDET4D_SOURCE_DIR=${BEVDET4D_SOURCE_DIR:-"${ROOT}/BEVDet"}
export BEVDET4D_BATCH_SIZE=${BATCH_SIZE}
export BEVDET4D_BRAKE_AT=${BEVDET4D_BRAKE_AT:-250}
mkdir -p "${WORK_DIR}"
LOG_FILE="${WORK_DIR}/train.log"

ENTRY=("${ROOT}/migrate_to_ascend/train.py")
(( PERFORMANCE == 1 )) && ENTRY+=(--performance)
(( FP16 == 1 )) && ENTRY+=(--fp16)
(( NO_BEVDET4D_PATCH == 1 )) && ENTRY+=(--no-bevdet4d-patch)
for patch_name in "${DISABLE_PATCHES[@]}"; do
    ENTRY+=(--disable-patch "${patch_name}")
done

CFG_OPTIONS=(
    "runner.max_epochs=${MAX_EPOCHS}"
    "data.samples_per_gpu=${BATCH_SIZE}"
    "data.workers_per_gpu=${WORKERS_PER_GPU}"
)
(( NO_PRETRAINED == 1 )) && CFG_OPTIONS+=("model.img_backbone.pretrained=None")

UPSTREAM_ARGS=(
    "${CONFIG}"
    --work-dir "${WORK_DIR}"
    --cfg-options "${CFG_OPTIONS[@]}"
)
(( VALIDATE == 1 )) && UPSTREAM_ARGS+=(--validate)

PYTHON_BIN=${BEVDET4D_PYTHON:-python}
if (( NUM_NPU == 1 && NNODES == 1 )); then
    TRAIN_COMMAND=("${PYTHON_BIN}" "${ENTRY[@]}" "${UPSTREAM_ARGS[@]}")
else
    TRAIN_COMMAND=(
        "${PYTHON_BIN}" -m torch.distributed.run
        --nproc_per_node="${NUM_NPU}"
        --nnodes="${NNODES}"
        --node_rank="${NODE_RANK}"
        --master_addr="${MASTER_ADDR}"
        --master_port="${MASTER_PORT}"
        "${ENTRY[@]}"
        "${UPSTREAM_ARGS[@]}"
        --launcher pytorch
    )
fi

echo "[BEVDet4D] NumNPU=${NUM_NPU}, NNodes=${NNODES}, BatchSize=${BATCH_SIZE}, Log=${LOG_FILE}"
echo "[BEVDet4D] Command: ${TRAIN_COMMAND[*]}"
START_TIME=$(date +%s)
set +e
"${TRAIN_COMMAND[@]}" >"${LOG_FILE}" 2>&1
TRAIN_STATUS=$?
set -e
END_TIME=$(date +%s)

ITERATION_TIME=$({ grep -a 'Epoch ' "${LOG_FILE}" || true; } \
    | awk -F 'time: ' '!/Epoch \[1\]\[1/ {print $2}' \
    | awk -F ', ' '{print $1}' \
    | awk '{sum += $1; n++} END {if (n > 0) printf("%.3f", sum / n)}')
ITERATION_TIME=${ITERATION_TIME:-0.000}

# Total wall time spent in iterations; informational only.
TOTAL_TIME=$({ grep -a 'time: ' "${LOG_FILE}" || true; } \
    | awk -F 'time: ' '{print $2}' | awk -F ', ' '{print $1}' \
    | awk '{sum += $1} END {if (sum != 0) printf("%.3f", sum)}')
TOTAL_TIME=${TOTAL_TIME:-0.000}

WORLD_SIZE=$((NNODES * NUM_NPU))
GLOBAL_BATCH_SIZE=$((WORLD_SIZE * BATCH_SIZE))
if awk "BEGIN {exit !(${ITERATION_TIME} > 0)}"; then
    FPS=$(awk "BEGIN {printf \"%.2f\", ${GLOBAL_BATCH_SIZE} / ${ITERATION_TIME}}")
else
    FPS="0.00"
fi
E2E_TIME=$((END_TIME - START_TIME))
echo "[BEVDet4D] Status=${TRAIN_STATUS} IterationTime=${ITERATION_TIME}s FPS=${FPS} TotalTime=${TOTAL_TIME}s E2E=${E2E_TIME}s"

# Generate benchmark summary and loss artifacts.
NETWORK=$(basename "${CONFIG}" .py)
DEVICE_TYPE=$(uname -m)
CASE_NAME="${NETWORK}_bs${BATCH_SIZE}_${WORLD_SIZE}p"
REPORT_FILE="${WORK_DIR}/${CASE_NAME}.log"
PERF_REPORT_FILE="${WORK_DIR}/${CASE_NAME}_perf_report.log"
LOSS_FILE="${WORK_DIR}/train_${CASE_NAME}_loss.txt"
{ grep -a 'Epoch ' "${LOG_FILE}" || true; } \
    | awk -F 'loss: ' 'NF > 1 {print $NF}' \
    | awk -F ', ' '{print $1}' >"${LOSS_FILE}"
ACTUAL_LOSS=$(tail -n 100 "${LOSS_FILE}" | awk '{sum += $1; count++} END {if (count != 0) printf("%.3f", sum / count)}')
ACTUAL_LOSS=${ACTUAL_LOSS:-0.000}
{
    echo "Network = ${NETWORK}"
    echo "RankSize = ${WORLD_SIZE}"
    echo "BatchSize = ${BATCH_SIZE}"
    echo "DeviceType = ${DEVICE_TYPE}"
    echo "CaseName = ${CASE_NAME}"
    echo "ActualLoss = ${ACTUAL_LOSS}"
    echo "ActualFPS = ${FPS}"
    echo "TrainingTime = ${TOTAL_TIME}"
    echo "E2ETrainingTime = ${E2E_TIME}"
} >"${REPORT_FILE}"
{
    echo "Iteration time = ${ITERATION_TIME}"
    echo "FPS = ${FPS}"
    echo "TrainingTime = ${TOTAL_TIME}"
    echo "E2ETrainingTime = ${E2E_TIME}"
} >"${PERF_REPORT_FILE}"

# Terminal summary, same shape as the legacy test/train_full_8p.sh.
echo "------------------ Final result ------------------"
echo "Average Loss: ${ACTUAL_LOSS}"
echo "Average FPS: ${FPS}"
echo "Network = ${NETWORK}"
echo "RankSize = ${WORLD_SIZE}"
echo "BatchSize = ${BATCH_SIZE}"
echo "DeviceType = ${DEVICE_TYPE}"
echo "CaseName = ${CASE_NAME}"
echo "ActualLoss = ${ACTUAL_LOSS}"
echo "ActualFPS = ${FPS}"
echo "TrainingTime = ${TOTAL_TIME}"
echo "E2ETrainingTime = ${E2E_TIME}"

exit "${TRAIN_STATUS}"
