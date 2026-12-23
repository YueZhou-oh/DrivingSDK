#!/usr/bin/env bash

# 路径与本地配置
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 可选：在 local_paths.env 中设置本机路径；该文件不会提交。
PATHS_ENV_FILE="${COSMOS_PATHS_ENV:-$REPO_ROOT/local_paths.env}"
if [[ -f "$PATHS_ENV_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$PATHS_ENV_FILE"
    echo ">>> sourced local paths: $PATHS_ENV_FILE"
fi

DATA_ROOT="${COSMOS_DATA_ROOT:-$REPO_ROOT/examples/data}"
CKPT_ROOT="${COSMOS_CKPT_ROOT:-$REPO_ROOT/examples/checkpoints}"

# 默认参数
NODE_COUNT=8
VAE_PATH="${WAN_VAE_PATH:-$CKPT_ROOT/wan22_vae/Wan2.2_VAE.pth}"
DATASET_PATH="${DATASET_PATH:-$DATA_ROOT/BridgeData2-Subset-Synthetic-Captions/sft_dataset_bridge}"

TIER=""                        # required: nano | edge | super
PRETRAINED_MODEL_PATH="${PRETRAINED_MODEL_PATH:-}"   # empty = per-tier default ($CKPT_ROOT/<tier model>)
RECOMPUTE="on"                 # recompute switch: on=enable(full) off=disable(none)
MAX_ITER=""                    # optional: override trainer.max_iter + scheduler.cycle_lengths
GRAD_ACCUM=""                  # optional: override trainer.grad_accum_iter (empty = keep toml value)
CP=""                          # optional: override model.config.parallelism.context_parallel_shard_degree
LOG_CE_AVG_LOSS=false          # optional: log each rank's CE loss and the global mean every step
NUM_WORKERS=8                  # --num_workers: dataloader worker 数（默认 8）

# 解析命令行参数
require_option_value() {
    local option="$1"
    local value="${2:-}"
    if [[ -z "$value" || "$value" == -* ]]; then
        echo "Error: $option requires a value"
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier|-t)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                TIER="$2"
                shift 2
            else
                echo "Error: --tier requires a value (nano|edge|super)"
                exit 1
            fi
            ;;
        --node)
            require_option_value "$1" "${2:-}"
            NODE_COUNT="$2"
            shift 2
            ;;
        --vae_path|--Vae_path)   # --Vae_path kept as a legacy alias
            require_option_value "$1" "${2:-}"
            VAE_PATH="$2"
            shift 2
            ;;
        --dataset_path)
            require_option_value "$1" "${2:-}"
            DATASET_PATH="$2"
            shift 2
            ;;
        --pretrained_model_path)
            require_option_value "$1" "${2:-}"
            PRETRAINED_MODEL_PATH="$2"
            shift 2
            ;;
        --max_iter)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                MAX_ITER="$2"
                shift 2
            else
                echo "Error: --max_iter requires a numeric value"
                exit 1
            fi
            ;;
        --recompute)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                RECOMPUTE="$2"
                shift 2
            else
                RECOMPUTE="on"
                shift
            fi
            ;;
        --grad_accum)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                GRAD_ACCUM="$2"
                shift 2
            else
                echo "Error: --grad_accum requires a numeric value"
                exit 1
            fi
            ;;
        --cp)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                CP="$2"
                shift 2
            else
                echo "Error: --cp requires a numeric value"
                exit 1
            fi
            ;;
        --num_workers)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                NUM_WORKERS="$2"
                shift 2
            else
                echo "Error: --num_workers requires a numeric value"
                exit 1
            fi
            ;;
        --log-ce-avg-loss)
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                if [[ "$2" == "true" || "$2" == "false" ]]; then
                    LOG_CE_AVG_LOSS="$2"
                    shift 2
                else
                    echo "Error: --log-ce-avg-loss expects 'true' or 'false', got: $2"
                    exit 1
                fi
            else
                LOG_CE_AVG_LOSS=true
                shift
            fi
            ;;
        --help|-h)
            echo "Usage: bash $0 --tier nano|edge|super [OPTIONS]"
            echo ""
            echo "Required:"
            echo "  --tier, -t nano|edge|super  Which tier to train"
            echo ""
            echo "Options:"
            echo "  --node N                  Number of NPU devices (default: 8)"
            echo "  --vae_path PATH           Path to Wan2.2 VAE checkpoint"
            echo "  --dataset_path PATH       Dataset dir containing train/video_dataset_file.jsonl"
            echo "  --pretrained_model_path PATH"
            echo "                            Pretrained/base model dir. Overrides \$PRETRAINED_MODEL_PATH."
            echo ""
            echo "  --recompute on|off        Enable/disable gradient checkpointing (default: on)"
            echo "  --max_iter N              Override training iterations"
            echo "  --grad_accum N            Override trainer.grad_accum_iter (gradient accumulation steps)"
            echo "  --cp N                    Override CP shard degree (model.config.parallelism.context_parallel_shard_degree)"
            echo "  --num_workers N           Dataloader worker 数（默认 8）"
            echo "  --log-ce-avg-loss [true|false]"
            echo "                            Log per-rank and global mean CE loss every step (default: false)"
            echo "  -h, --help                Show this help message"
            echo ""
            echo "Path resolution (no machine-specific paths are baked into this script):"
            echo "  1) CLI flag"
            echo "  2) \$COSMOS_PATHS_ENV file (default: <repo>/local_paths.env, gitignored)"
            echo "  3) shell env"
            echo "  4) repo-relative defaults under examples/"
            echo ""
            echo "  Pretrained model default (per --tier), when neither the CLI flag nor"
            echo "  \$PRETRAINED_MODEL_PATH is set:"
            echo "      nano  -> $CKPT_ROOT/Qwen3-VL-8B-Instruct"
            echo "      edge  -> $CKPT_ROOT/Cosmos3-Edge"
            echo "      super -> $CKPT_ROOT/Qwen3-VL-32B-Instruct"
            echo "  Dataset default : $DATA_ROOT/BridgeData2-Subset-Synthetic-Captions/sft_dataset_bridge"
            echo "  VAE default     : $CKPT_ROOT/wan22_vae/Wan2.2_VAE.pth"
            echo "  Overridable env : PRETRAINED_MODEL_PATH DATASET_PATH WAN_VAE_PATH"
            echo "                    COSMOS_DATA_ROOT COSMOS_CKPT_ROOT COSMOS_PATHS_ENV"
            echo "                    HF_HOME OUTPUT_ROOT RUN_NAME"
            echo ""
            echo "Examples:"
            echo "  bash $0 --tier edge"
            echo "  bash $0 --tier super --grad_accum 4"
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'"
            echo "Use --help for usage information."
            exit 1
            ;;
    esac
done

# 档位配置
if [[ -z "$TIER" ]]; then
    echo "Error: --tier is required (nano|edge|super)"
    echo "Hint : choose a tier with --tier nano|edge|super"
    echo "Use --help for usage information."
    exit 1
fi

case "$TIER" in
    nano)
        T_TOML="vision_sft_nano.toml"
        T_MODEL_NAME="Qwen3-VL-8B-Instruct"
        T_MASTER_PORT=29690
        T_CP_DEFAULT=1
        T_LOG_PREFIX="train_generator_"
        T_TITLE="Generator Nano"
        T_BACKBONE="Qwen3-VL-8B-Instruct"
        T_TOKENIZER_REPO=0
        ;;
    edge)
        T_TOML="vision_sft_edge.toml"
        T_MODEL_NAME="Cosmos3-Edge"
        T_MASTER_PORT=29692
        T_CP_DEFAULT=1
        T_LOG_PREFIX="train_generator_edge_"
        T_TITLE="Generator Edge"
        T_BACKBONE="Cosmos3-Edge (Nemotron-2B-Dense-VL, full fine-tune)"
        T_TOKENIZER_REPO=1
        ;;
    super)
        T_TOML="vision_sft_super.toml"
        T_MODEL_NAME="Qwen3-VL-32B-Instruct"
        T_MASTER_PORT=29691
        T_CP_DEFAULT=2
        T_LOG_PREFIX="train_generator_super_"
        T_TITLE="Generator Super"
        T_BACKBONE="Qwen3-VL-32B-Instruct (LoRA)"
        T_TOKENIZER_REPO=0
        ;;
    *)
        echo "Error: --tier must be one of nano|edge|super, got: $TIER"
        exit 1
        ;;
esac

PRETRAINED_MODEL_PATH="${PRETRAINED_MODEL_PATH:-$CKPT_ROOT/$T_MODEL_NAME}"

# 在 cd 前固定相对路径，避免切换工作目录后路径失效。
for path_var in VAE_PATH DATASET_PATH PRETRAINED_MODEL_PATH; do
    path_value="${!path_var}"
    if [[ "$path_value" != /* ]]; then
        printf -v "$path_var" '%s' "$PWD/$path_value"
    fi
done

# DATASET_PATH 统一指向含 train/video_dataset_file.jsonl 的目录，兼容传入上级目录。
DATASET_FINAL_REL="BridgeData2-Subset-Synthetic-Captions/sft_dataset_bridge"
DATASET_PATH="${DATASET_PATH%/}"
case "$DATASET_PATH" in
    */"$DATASET_FINAL_REL")
        DATASET_ROOT="${DATASET_PATH%/$DATASET_FINAL_REL}"
        ;;
    */BridgeData2-Subset-Synthetic-Captions)
        DATASET_ROOT="${DATASET_PATH%/BridgeData2-Subset-Synthetic-Captions}"
        ;;
    *)
        DATASET_ROOT="$DATASET_PATH"
        ;;
esac
DATASET_PATH="${DATASET_ROOT%/}/$DATASET_FINAL_REL"

# 校验参数
if ! [[ "$NODE_COUNT" =~ ^[0-9]+$ ]] || [[ "$NODE_COUNT" -lt 1 ]]; then
    echo "Error: --node must be a positive integer, got: $NODE_COUNT"
    exit 1
fi

if [[ "$RECOMPUTE" != "on" && "$RECOMPUTE" != "off" ]]; then
    echo "Error: --recompute must be 'on' or 'off', got: $RECOMPUTE"
    exit 1
fi

if [[ -n "$MAX_ITER" ]] && ! [[ "$MAX_ITER" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --max_iter must be a positive integer, got: $MAX_ITER"
    exit 1
fi
if [[ -n "$GRAD_ACCUM" ]] && ! [[ "$GRAD_ACCUM" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --grad_accum must be a positive integer, got: $GRAD_ACCUM"
    exit 1
fi
if [[ -n "$CP" ]]; then
    if ! [[ "$CP" =~ ^[1-9][0-9]*$ ]] || (( NODE_COUNT % CP != 0 )); then
        echo "Error: --cp must be a positive integer that divides --node ($NODE_COUNT), got: $CP"
        exit 1
    fi
fi

if [[ "$RECOMPUTE" == "on" ]]; then
    RECOMPUTE_MODE="full"
else
    RECOMPUTE_MODE="none"
fi

if [[ ! -f "$VAE_PATH" ]]; then
    echo "Warning: VAE file not found at '$VAE_PATH' (set WAN_VAE_PATH or --vae_path)"
fi

if [[ ! -d "$DATASET_PATH" ]]; then
    echo "Warning: Dataset directory not found at '$DATASET_PATH' (set DATASET_PATH or --dataset_path)"
fi

if [[ ! -d "$PRETRAINED_MODEL_PATH" ]]; then
    echo "Warning: Pretrained model directory not found at '$PRETRAINED_MODEL_PATH' (set PRETRAINED_MODEL_PATH / COSMOS_CKPT_ROOT or --pretrained_model_path)"
fi

echo "========================================"
echo "  Launch Configuration ($T_TITLE)"
echo "========================================"
echo "  Tier                     : $TIER"
echo "  SFT toml                 : examples/toml/sft_config/$T_TOML"
echo "  Node count (NPU devices) : $NODE_COUNT"
echo "  VAE path                 : $VAE_PATH"
echo "  Dataset path             : $DATASET_PATH"
echo "  Pretrained model path    : $PRETRAINED_MODEL_PATH"
echo "  Backbone                 : $T_BACKBONE"
echo ""
echo "  Recompute (grad ckpt)    : $RECOMPUTE"
echo "  Max iterations          : ${MAX_ITER:-<toml default>}"
echo "  Grad accum               : ${GRAD_ACCUM:-<toml default>}"
echo "  Context parallel (CP)     : ${CP:-<toml default, tier=$T_CP_DEFAULT>}"
echo "========================================"

# NPU 与训练环境
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export MULTI_STREAM_MEMORY_REUSE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

set -euo pipefail
cd "$REPO_ROOT"

export COSMOS_DEVICE="npu"
export TORCHDYNAMO_DISABLE=1
export HF_HUB_OFFLINE=1
# 未设置 HF_HOME 时使用 Hugging Face 默认缓存。
if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
fi

export PYTHONWARNINGS="ignore::UserWarning:triton.language.semantic"
unset http_proxy https_proxy

export DATASET_DIR="$DATASET_ROOT"
export PRETRAINED_MODEL_PATH="$PRETRAINED_MODEL_PATH"
export WAN_VAE_PATH="$VAE_PATH"

CHECKPOINT_DIR="$PRETRAINED_MODEL_PATH"

# 数据与 VAE 仅校验，准备步骤见 README。
DATASET_MARKER="$DATASET_PATH/train/video_dataset_file.jsonl"
if [[ ! -f "$DATASET_MARKER" ]]; then
    echo "Error: Dataset metadata not found: $DATASET_MARKER"
    echo "Prepare BridgeData2 first using the download command in README.md."
    exit 1
fi

if [[ ! -f "$VAE_PATH" ]]; then
    echo "Error: VAE checkpoint not found: $VAE_PATH"
    echo "Prepare Wan2.2_VAE.pth first using the download command in README.md."
    exit 1
fi

# 构造训练覆盖参数并启动
export DATASET_PATH
export BASE_CHECKPOINT_PATH="$CHECKPOINT_DIR"

ITER_OVERRIDES=""
if [[ -n "$MAX_ITER" ]]; then
    ITER_OVERRIDES="trainer.max_iter=$MAX_ITER scheduler.cycle_lengths=[$MAX_ITER]"
fi

ACCUM_OVERRIDES=""
if [[ -n "$GRAD_ACCUM" ]]; then
    ACCUM_OVERRIDES="trainer.grad_accum_iter=$GRAD_ACCUM"
fi

CP_OVERRIDES=""
if [[ -n "$CP" ]]; then
    CP_OVERRIDES="model.config.parallelism.context_parallel_shard_degree=$CP"
fi

# Edge 需显式指定 tokenizer repository。
TIER_TAIL_OVERRIDES=""
if [[ "$T_TOKENIZER_REPO" == "1" ]]; then
    TIER_TAIL_OVERRIDES="model.config.vlm_config.tokenizer.repository=$PRETRAINED_MODEL_PATH"
fi

NW_OVERRIDES=""
if [[ -n "$NUM_WORKERS" ]]; then
    NW_OVERRIDES="dataloader_train.dataloader.num_workers=$NUM_WORKERS"
fi

# 每次运行使用独立输出目录，避免覆盖。
RUN_NAME="${RUN_NAME:-$(date +%Y%m%d_%H%M%S)_$$}"
OUTPUT_DIR="${OUTPUT_ROOT:-$REPO_ROOT/outputs/train}/$TIER/$RUN_NAME"
LOG_FILE="$OUTPUT_DIR/${T_LOG_PREFIX}${RUN_NAME}.txt"
mkdir -p "$(dirname "$LOG_FILE")"

echo "Starting $T_TITLE training with $NODE_COUNT NPU devices..."
echo "Run output directory: $OUTPUT_DIR"
echo "Realtime log will be saved to: $LOG_FILE"

set +e
IMAGINAIRE_OUTPUT_ROOT="$OUTPUT_DIR" COSMOS_LOG_CE_AVG_LOSS="$LOG_CE_AVG_LOSS" torchrun --master_port=$T_MASTER_PORT --nproc_per_node="$NODE_COUNT" \
    -m cosmos_framework.scripts.train --sft-toml="examples/toml/sft_config/$T_TOML" \
    -- $TIER_TAIL_OVERRIDES \
    model.config.activation_checkpointing.mode="$RECOMPUTE_MODE" $ITER_OVERRIDES ${EXTRA_TAIL_OVERRIDES:-} ${NW_OVERRIDES:-} ${ACCUM_OVERRIDES:-} ${CP_OVERRIDES:-} 2>&1 | tee "$LOG_FILE"
TRAIN_EXIT_CODE=$?
set -e

echo ""
echo "========================================"
echo "  Training Summary ($T_TITLE)"
echo "========================================"

RANK0_LINES=$(grep 'Hit counter' "$LOG_FILE" || true)

FINAL_LOSS=$(echo "$RANK0_LINES" | tail -n 1 | sed -n 's/.*Loss: \([0-9.]*\).*/\1/p')
if [[ -n "$FINAL_LOSS" ]]; then
    printf "  Final loss (RANK 0)      : %s\n" "$FINAL_LOSS"
else
    echo "  Final loss (RANK 0)      : N/A"
fi

ITER_TIME=$(echo "$RANK0_LINES" | awk '
{
    for (i = 1; i <= NF; i++) {
        if ($i == "Iteration") {
            iter = $(i + 1)
            gsub(/:/, "", iter)
            if (iter >= 30 && iter <= 50) {
                for (j = i; j <= NF; j++) {
                    if ($j == "Time:") {
                        time = $(j + 1)
                        gsub(/s/, "", time)
                        sum += time
                        count++
                    }
                }
            }
        }
    }
}
END {
    if (count > 0) {
        printf "%.2fs (avg over %d iterations, iter 30-50)\n", sum / count, count
    }
}
')
if [[ -n "$ITER_TIME" ]]; then
    printf "  Iteration time (avg)     : %s\n" "$ITER_TIME"
else
    echo "  Iteration time (avg)     : N/A (no iter 30-50 data found)"
fi

# Nominal tokens/step = (NODE_COUNT / CP) * grad_accum * max_num_tokens_after_packing(45056)
CP_DEGREE=${CP:-$T_CP_DEFAULT}
GRAD_ACCUM_EFF=${GRAD_ACCUM:-2}
VFM_TOKENS_PER_STEP=$(( (NODE_COUNT / CP_DEGREE) * GRAD_ACCUM_EFF * 45056 ))
echo "  Nominal TPS formula      : (NPU / CP) * grad_accum * 45056 / avg_iter_time (iter 30-50)"

ITER_TIME_VAL=$(echo "$ITER_TIME" | awk '{print $1}' | sed 's/s//')

if [[ -n "$ITER_TIME_VAL" && "$ITER_TIME_VAL" != "N/A" ]] && echo "$ITER_TIME_VAL" | grep -qE '^[0-9]+\.?[0-9]*$'; then
    VFM_TPS=$(awk -v tokens="$VFM_TOKENS_PER_STEP" -v time="$ITER_TIME_VAL" 'BEGIN {
        tps = tokens / time
        if (tps >= 1000000) {
            printf "%.2fM tokens/s (raw: %.0f)", tps / 1000000, tps
        } else if (tps >= 1000) {
            printf "%.2fK tokens/s (raw: %.0f)", tps / 1000, tps
        } else {
            printf "%.0f tokens/s", tps
        }
    }')
    printf "  Nominal TPS              : %s\n" "$VFM_TPS"
    printf "  Nominal Tokens per Step  : %d\n" "$VFM_TOKENS_PER_STEP"
else
    echo "  Nominal TPS              : N/A (no iter time data)"
fi

echo "========================================"

exit $TRAIN_EXIT_CODE
