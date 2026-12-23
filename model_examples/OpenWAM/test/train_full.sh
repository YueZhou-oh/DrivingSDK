#!/usr/bin/env bash
set -euo pipefail

# 关掉 tqdm 进度条，避免各 rank 刷屏
export OPENWAM_LOG_STEP_TIMING=1
export TQDM_DISABLE=1

# 避免 capability 报错
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENWAM_DIR="${OPENWAM_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)/OpenWAM}"
TRAIN_SH="${OPENWAM_DIR}/scripts/train.sh"
if [ ! -f "${TRAIN_SH}" ]; then
    echo "[Error] ${TRAIN_SH} not found; clone OpenWAM under model_examples/OpenWAM first." >&2
    exit 1
fi

# ---- 默认训练参数，可通过脚本参数覆盖 ----
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"          # 每节点卡数
BATCH_SIZE="${BATCH_SIZE:-16}"                 # 每卡 batch size
MAX_STEPS="${MAX_STEPS:-10685}"                # 5 个 epoch
SEED="${SEED:-42}"
DATASET_PATH="${DATASET_PATH:-${OPENWAM_DIR}/assets/benchmark_data/libero}"
MODEL_PATH="${MODEL_PATH:-${OPENWAM_DIR}/assets/video_backbone_ckpt/Wan2.2-TI2V-5B}"
OUTPUT_DIR="${OUTPUT_DIR:-}"                   # 留空 = 用 configs/train.yaml 的 outputs/openwam_checkpoints
SAVE_STEPS="${SAVE_STEPS:-0}"                  # 0 = 不存 checkpoint

HYDRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nproc_per_node|--nproc-per-node)
            NPROC_PER_NODE="${2:?Error: $1 requires a value}"; shift 2 ;;
        --nproc_per_node=*|--nproc-per-node=*)
            NPROC_PER_NODE="${1#*=}"; shift ;;
        --batch-size|--batch_size)
            BATCH_SIZE="${2:?Error: $1 requires a value}"; shift 2 ;;
        --batch-size=*|--batch_size=*)
            BATCH_SIZE="${1#*=}"; shift ;;
        --max-steps|--max_steps)
            MAX_STEPS="${2:?Error: $1 requires a value}"; shift 2 ;;
        --max-steps=*|--max_steps=*)
            MAX_STEPS="${1#*=}"; shift ;;
        --seed)
            SEED="${2:?Error: $1 requires a value}"; shift 2 ;;
        --seed=*)
            SEED="${1#*=}"; shift ;;
        --dataset_path|--dataset-path)
            DATASET_PATH="${2:?Error: $1 requires a value}"; shift 2 ;;
        --dataset_path=*|--dataset-path=*)
            DATASET_PATH="${1#*=}"; shift ;;
        --model_path|--model-path)
            MODEL_PATH="${2:?Error: $1 requires a value}"; shift 2 ;;
        --model_path=*|--model-path=*)
            MODEL_PATH="${1#*=}"; shift ;;
        --output_dir|--output-dir)
            OUTPUT_DIR="${2:?Error: $1 requires a value}"; shift 2 ;;
        --output_dir=*|--output-dir=*)
            OUTPUT_DIR="${1#*=}"; shift ;;
        --save-steps|--save_steps)
            SAVE_STEPS="${2:?Error: $1 requires a value}"; shift 2 ;;
        --save-steps=*|--save_steps=*)
            SAVE_STEPS="${1#*=}"; shift ;;
        --)
            shift; HYDRA_ARGS+=("$@"); break ;;
        *)
            HYDRA_ARGS+=("$1"); shift ;;
    esac
done

if [ ! -d "${DATASET_PATH}" ]; then
    echo "[Error] dataset path \"${DATASET_PATH}\" does not exist; pass --dataset_path=<libero dir>." >&2
    exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
    echo "[Error] model path \"${MODEL_PATH}\" does not exist; pass --model_path=<Wan2.2-TI2V-5B dir>." >&2
    exit 1
fi

GLOBAL_BATCH=$((BATCH_SIZE * NPROC_PER_NODE))

# ---- 训练参数：其余全部走 configs/ 默认值，不做覆盖 ----
TRAIN_ARGS=(
    model=dual_system
    dataloader=libero
    dataloader.dataset_dir="${DATASET_PATH}"
    model/video_backbone=wan22_ti2v_5b
    model.architecture.variant=joint_self_attn
    model.architecture.attention_mask_mode=mutual
    model.video_backbone.model_path="${MODEL_PATH}"
    training.debug=false
    training.max_steps="${MAX_STEPS}"
    training.batch_size="${BATCH_SIZE}"
    training.save_steps="${SAVE_STEPS}"
    project.seed="${SEED}"
)
if [ -n "${OUTPUT_DIR}" ]; then
    TRAIN_ARGS+=(training.output_path="${OUTPUT_DIR}")
fi

CaseName="OpenWAM_bs${GLOBAL_BATCH}_${NPROC_PER_NODE}p_full"
LOG_DIR="${SCRIPT_DIR}/output/${CaseName}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train.log"

echo "=========================================="
echo " Network        : OpenWAM (accuracy run)"
echo " NPUs/node      : ${NPROC_PER_NODE}   nodes: ${NNODES:-1}"
echo " global batch   : ${GLOBAL_BATCH} (${NPROC_PER_NODE} x ${BATCH_SIZE})"
echo " max steps      : ${MAX_STEPS}"
echo " dataset        : ${DATASET_PATH}"
echo " model          : ${MODEL_PATH}"
echo " log            : ${LOG_FILE}"
echo "=========================================="

start_time=$(date +%s)

cd "${OPENWAM_DIR}"
set +e
NPROC_PER_NODE="${NPROC_PER_NODE}" bash "${TRAIN_SH}" "${TRAIN_ARGS[@]}" "${HYDRA_ARGS[@]}" \
    2>&1 | tee "${LOG_FILE}" \
    | grep --line-buffered -E "\[perf\]\[step|Error|error|Traceback|RuntimeError|out of memory|OOM|Killed|Abort"
TRAIN_STATUS=${PIPESTATUS[0]}
set -e

end_time=$(date +%s)
e2e_time=$((end_time - start_time))

if [ ! -f "${LOG_FILE}" ]; then
    echo "Log Error: ${LOG_FILE} not found" >&2
    exit 1
fi

ActualLoss=$(grep -a '\[perf\]\[step' "${LOG_FILE}" | tail -n 1 \
    | sed -nE 's/.*\] loss=([0-9.eE+-]+).*/\1/p' || true)
ActualSteps=$(grep -a '\[perf\]\[step' "${LOG_FILE}" | tail -n 1 \
    | sed -nE 's/.*\[perf\]\[step ([0-9]+).*/\1/p' || true)

# 单步耗时：剔除第 1 步
TrainingTime=$(grep -a '\[perf\]\[step' "${LOG_FILE}" \
    | sed -nE 's/.*\[perf\]\[step ([0-9]+).*steps_per_sec=([0-9.eE+-]+).*/\1 \2/p' \
    | awk '$1 > 1 {sum += 1.0 / $2; count += 1} END {if (count > 0) printf "%.4f", sum / count; else print "NA"}' || true)

ActualSPS=$(awk -v gbs="${GLOBAL_BATCH}" -v tt="${TrainingTime}" 'BEGIN{if (tt + 0 > 0) printf "%.2f", gbs / tt; else printf "NA"}')
ActualMFU=$(awk -v gbs="${GLOBAL_BATCH}" -v tt="${TrainingTime}" 'BEGIN{if (tt + 0 > 0) printf "%.2f", 0.6146 * gbs / tt; else printf "NA"}')

[ -z "${ActualLoss}" ] && ActualLoss="NA"
if [ -z "${ActualSteps}" ]; then
    ActualSteps="${MAX_STEPS}"
else
    ActualSteps=$((10#${ActualSteps}))
fi

echo "------------------ Final result ------------------"
echo "Training Time per step : ${TrainingTime} s"
echo "E2E Training Time : ${e2e_time} s"
echo "Trained Steps : ${ActualSteps}"
echo "Final Performance samples/sec : ${ActualSPS}"
echo "Final MFU : ${ActualMFU} %"
echo "Final Train Loss : ${ActualLoss}"

RESULT_FILE="${LOG_DIR}/${CaseName}_result.log"
{
    echo "Network       = OpenWAM"
    echo "DeviceType    = $(uname -m)"
    echo "CaseName      = ${CaseName}"
    echo "BatchSize     = ${GLOBAL_BATCH}"
    echo "WorldSize     = ${NPROC_PER_NODE}"
    echo "MaxSteps      = ${MAX_STEPS}"
    echo "ActualLoss    = ${ActualLoss}"
    echo "ActualFPS     = ${ActualSPS}"
    echo "ActualMFU     = ${ActualMFU}"
    echo "E2ETrainingTime = ${e2e_time}"
    echo "TrainingTime  = ${TrainingTime}"
} > "${RESULT_FILE}"

echo ""
echo "结果已写入: ${RESULT_FILE}"

exit "${TRAIN_STATUS}"
