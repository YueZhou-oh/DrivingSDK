#!/usr/bin/env bash
set -euo pipefail

# ==================== 默认参数 ====================
PERFORMANCE_TEST=0
NUM_NPUS=${NUM_NPUS:-8}
MASTER_PORT=${MASTER_PORT:-29521}
MODEL_PATH=${MODEL_PATH:-./InternVL3-8B}
META_PATH=${META_PATH:-./data/coda_lm/meta.json}
OUTPUT_DIR=${OUTPUT_DIR:-./work_dirs/stage1-npu-$(date +%Y%m%d_%H%M%S)}
BATCH_SIZE=${BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
DROP_PATH_RATE=${DROP_PATH_RATE:-0}
NUM_WORKERS=${NUM_WORKERS:-4}
NUM_EPOCHS=${NUM_EPOCHS:-3}
SAVE_STEPS=${SAVE_STEPS:-200}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-10}
RESUME_FROM_CHECKPOINT=""
EXTRA_ARGS=()
MAX_STEPS=${MAX_STEPS:-}
REPORT_TO=${REPORT_TO:-}

# ==================== 用法说明 ====================
usage() {
    cat <<'HELP'
Run from the upstream recogdrive repository root.
Usage: bash train_8p.sh [options] [-- <extra Trainer arguments>...]

Options:
  --performance-test                 Disable model saves and report throughput
  --model-path <dir>                  (default: ./InternVL3-8B)
  --meta-path <file>                  (default: ./data/coda_lm/meta.json)
  --output-dir <dir>                  (default: ./work_dirs/stage1-npu-<timestamp>)
  --num-npus <n>                      (default: 8; aliases: --num-gpus, --num_gpus)
  --max-steps <n>                     (default: 2000 for training, 100 for performance)
  --num-epochs <n>                    (default: 3; used when max-steps is -1)
  --batch-size <n>                    (default: 1 per device)
  --gradient-accumulation-steps <n>    (default: 1)
  --drop-path-rate <rate>             (default: 0; range: [0, 1))
  --dataloader-workers <n>            (default: 4 per device)
  --master-port <port>                (default: 29521)
  --save-steps <n>                    (default: 200; training only)
  --save-total-limit <n>              (default: 10; training only)
  --resume-from-checkpoint <dir>
  --report-to <name>                  (default: tensorboard; performance: none)
  -h, --help

HELP
}
fail() { echo "[Error] $*" >&2; exit 2; }

# ==================== 参数解析 ====================
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --performance-test) PERFORMANCE_TEST=1; shift; continue ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        --model-path|--model_path) key=MODEL_PATH ;;
        --meta-path|--meta_path) key=META_PATH ;;
        --output-dir|--output_dir) key=OUTPUT_DIR ;;
        --num-npus|--num-gpus|--num_gpus) key=NUM_NPUS ;;
        --max-steps|--max_steps) key=MAX_STEPS ;;
        --num-epochs) key=NUM_EPOCHS ;;
        --batch-size) key=BATCH_SIZE ;;
        --gradient-accumulation-steps) key=GRADIENT_ACCUMULATION_STEPS ;;
        --drop-path-rate|--drop_path_rate) key=DROP_PATH_RATE ;;
        --dataloader-workers|--dataloader_num_workers) key=NUM_WORKERS ;;
        --master-port) key=MASTER_PORT ;;
        --save-steps) key=SAVE_STEPS ;;
        --save-total-limit) key=SAVE_TOTAL_LIMIT ;;
        --resume-from-checkpoint) key=RESUME_FROM_CHECKPOINT ;;
        --report-to) key=REPORT_TO ;;
        *) fail "Unknown argument: $1 (use --help)" ;;
    esac
    (( $# >= 2 )) && [[ -n "$2" && "$2" != --* ]] || fail "Missing value for $1"
    printf -v "$key" '%s' "$2"
    shift 2
done

if [[ "$PERFORMANCE_TEST" == 1 ]]; then
    MAX_STEPS=${MAX_STEPS:-100}
    REPORT_TO=${REPORT_TO:-none}
else
    MAX_STEPS=${MAX_STEPS:-2000}
    REPORT_TO=${REPORT_TO:-tensorboard}
fi

# ==================== 参数检查 ====================
for key in NUM_NPUS BATCH_SIZE GRADIENT_ACCUMULATION_STEPS MASTER_PORT SAVE_STEPS SAVE_TOTAL_LIMIT; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || fail "$key must be a positive integer"
done
(( NUM_NPUS <= 8 )) || fail "NUM_NPUS must be between 1 and 8"
(( MASTER_PORT <= 65535 )) || fail "MASTER_PORT must be between 1 and 65535"
[[ "$NUM_WORKERS" =~ ^(0|[1-9][0-9]*)$ ]] || fail "NUM_WORKERS must be nonnegative"
[[ "$MAX_STEPS" == -1 || "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || fail "MAX_STEPS must be -1 or a positive integer"
[[ "$DROP_PATH_RATE" =~ ^(0([.][0-9]+)?|[.][0-9]+)$ ]] || fail "DROP_PATH_RATE must be a number in [0, 1)"
[[ "$NUM_EPOCHS" =~ ^[0-9]+([.][0-9]+)?$ && "$NUM_EPOCHS" =~ [1-9] ]] || fail "NUM_EPOCHS must be positive"
if [[ "$PERFORMANCE_TEST" == 1 ]]; then
    (( MAX_STEPS > 0 )) || fail "Performance tests require a positive max-steps"
fi
ROOT=$(pwd -P)
[[ -f "$ROOT/internvl_chat/internvl/train/internvl_chat_finetune.py" ]] || fail "Run from the upstream recogdrive repository root"
[[ -r "$ROOT/internvl_chat/zero_stage1_npu_config.json" ]] || fail "Apply recogdrive.patch first"
[[ -r "$MODEL_PATH/config.json" && -r "$MODEL_PATH/model.safetensors.index.json" ]] || fail "Unreadable model directory: $MODEL_PATH"
[[ -r "$META_PATH" ]] || fail "Unreadable dataset meta file: $META_PATH"
MODEL_PATH=$(realpath -- "$MODEL_PATH")
META_PATH=$(realpath -- "$META_PATH")
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
    [[ -d "$RESUME_FROM_CHECKPOINT" ]] || fail "Checkpoint directory not found: $RESUME_FROM_CHECKPOINT"
    RESUME_FROM_CHECKPOINT=$(realpath -- "$RESUME_FROM_CHECKPOINT")
fi
command -v torchrun >/dev/null || fail "torchrun not found; activate the prepared Python environment"

# ==================== 环境变量导出 ====================
export PYTHONPATH="$ROOT/internvl_chat${PYTHONPATH:+:$PYTHONPATH}"
export RECOGDRIVE_NPU=1 LAUNCHER=pytorch DS_ACCELERATOR=npu
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-auto}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-auto}
export TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export MULTI_STREAM_MEMORY_REUSE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

# ==================== 日志设置 ====================
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd -- "$OUTPUT_DIR" && pwd -P)
LOG_DIR="$OUTPUT_DIR/$(date +%Y%m%d)_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_${NUM_NPUS}p_$(date +%H%M%S).log"
GLOBAL_BATCH_SIZE=$(( NUM_NPUS * BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS ))
echo "Global batch size: $GLOBAL_BATCH_SIZE"
echo "Training log: $LOG_FILE"

# ==================== 组装训练命令 ====================
PERSISTENT_WORKERS=True
[[ "$NUM_WORKERS" != 0 ]] || PERSISTENT_WORKERS=False
LAUNCH_CMD=(
    internvl/train/internvl_chat_finetune.py
    --model_name_or_path "$MODEL_PATH" --meta_path "$META_PATH"
    --output_dir "$OUTPUT_DIR" --overwrite_output_dir True
    --conv_style internvl2_5 --use_fast_tokenizer False
    --force_image_size 448 --max_dynamic_patch 16 --down_sample_ratio 0.5
    --drop_path_rate "$DROP_PATH_RATE" --freeze_llm False --freeze_mlp False --freeze_backbone False
    --vision_select_layer -1 --dataloader_num_workers "$NUM_WORKERS"
    --dataloader_persistent_workers "$PERSISTENT_WORKERS"
    --bf16 True --num_train_epochs "$NUM_EPOCHS" --max_steps "$MAX_STEPS"
    --per_device_train_batch_size "$BATCH_SIZE"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
    --evaluation_strategy no --save_strategy steps
    --save_steps "$SAVE_STEPS" --save_total_limit "$SAVE_TOTAL_LIMIT"
    --learning_rate 4e-5 --weight_decay 0.05 --warmup_ratio 0.1 --lr_scheduler_type cosine
    --logging_steps 1 --logging_nan_inf_filter False
    --max_seq_length 12288 --do_train True --grad_checkpoint True
    --group_by_length True --dynamic_image_size True --use_thumbnail True --ps_version v2
    --deepspeed "$ROOT/internvl_chat/zero_stage1_npu_config.json"
    --optim adamw_torch --report_to "$REPORT_TO"
)
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
    LAUNCH_CMD+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi
LAUNCH_CMD+=("${EXTRA_ARGS[@]}")
if [[ "$PERFORMANCE_TEST" == 1 ]]; then
    LAUNCH_CMD+=(--save_strategy no --save_final_model False)
fi

# ==================== 运行训练 ====================
cd "$ROOT/internvl_chat"
set +e
# Keep the launcher on CPU; the training entry imports torch_npu explicitly.
TORCH_DEVICE_BACKEND_AUTOLOAD=0 torchrun --nnodes=1 --nproc_per_node="$NUM_NPUS" \
    --master_addr=127.0.0.1 --master_port="$MASTER_PORT" \
    "${LAUNCH_CMD[@]}" 2>&1 | tee "$LOG_FILE"
PIPELINE_STATUS=("${PIPESTATUS[@]}")
set -e
if (( PIPELINE_STATUS[0] != 0 )); then
    exit "${PIPELINE_STATUS[0]}"
fi
if (( PIPELINE_STATUS[1] != 0 )); then
    exit "${PIPELINE_STATUS[1]}"
fi

# ==================== 日志后处理 ====================
python - "$LOG_FILE" "$OUTPUT_DIR" "$PERFORMANCE_TEST" <<'PY' | tee "$LOG_DIR/result.log"
import json
import math
from pathlib import Path
import re
import sys

log, output, performance = sys.argv[1:]
text = Path(log).read_text(errors='replace')
losses = [float(value) for value in re.findall(r"'loss':\s*([+-]?[0-9.]+(?:[eE][+-]?[0-9]+)?)", text)]
if losses:
    print(f'Mean Loss: {sum(losses) / len(losses):.6f}')
    print(f'Final Loss: {losses[-1]:.6f}')
else:
    print('Mean Loss: N/A')
    print('Final Loss: N/A')
if performance == '1':
    results = Path(output) / 'train_results.json'
    if results.is_file():
        metrics = json.loads(results.read_text())
        fps = metrics.get('train_samples_per_second')
        runtime = metrics.get('train_runtime')
        if isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0:
            print(f'FPS (training average, including warmup): {fps:.6f}')
        else:
            print('FPS: N/A (Trainer did not report valid throughput)')
        print(f'Training runtime (s): {runtime}')
    else:
        print('FPS: N/A (train_results.json not found)')
PY
