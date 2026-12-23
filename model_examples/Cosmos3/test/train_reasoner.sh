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
TIER=""                        # required: nano | edge | super
PRETRAINED_MODEL_PATH="${PRETRAINED_MODEL_PATH:-}"   # empty = per-tier default ($CKPT_ROOT/<tier model>)
VIDEOPHYSICS_ROOT="${VIDEOPHYSICS_ROOT:-$DATA_ROOT/videophysics}"
RECOMPUTE="on"                 # recompute switch: on=enable(full) off=disable(none)
MAX_ITER=""                    # optional: override trainer.max_iter + scheduler.cycle_lengths
GRAD_ACCUM=""                  # optional: override trainer.grad_accum_iter (empty = keep toml value)
FREEZE_TAIL=false              # --freeze-tail: freeze all but layers.48-63 + lm_head (super only)
LOG_CE_AVG_LOSS=false          # optional: log each rank's CE loss and the global mean every step
NUM_WORKERS=8                  # --num_workers: dataloader worker 数（默认 8）

# 为空时由 model_name 提供权重、架构和分词器。
VLM_SAFETENSORS_PATH="${VLM_SAFETENSORS_PATH:-}"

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
        --pretrained_model_path)
            require_option_value "$1" "${2:-}"
            PRETRAINED_MODEL_PATH="$2"
            shift 2
            ;;
        --videophysics_root)
            require_option_value "$1" "${2:-}"
            VIDEOPHYSICS_ROOT="$2"
            shift 2
            ;;
        --safetensors_path)
            require_option_value "$1" "${2:-}"
            VLM_SAFETENSORS_PATH="$2"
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
        --freeze-tail)
            # 裸写 --freeze-tail 等价于 true。
            if [[ -n "${2:-}" ]] && [[ "$2" != -* ]]; then
                if [[ "$2" == "true" || "$2" == "false" ]]; then
                    FREEZE_TAIL="$2"
                    shift 2
                else
                    echo "Error: --freeze-tail expects 'true' or 'false', got: $2"
                    exit 1
                fi
            else
                FREEZE_TAIL=true
                shift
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
            echo "  --pretrained_model_path PATH"
            echo "                            Pretrained model dir. Overrides \$PRETRAINED_MODEL_PATH."
            echo "  --videophysics_root PATH  Dir containing videophy2_train/ and videophy2_val/"
            echo "  --safetensors_path PATH   Local safetensors weights dir override (optional)"
            echo ""
            echo "  --recompute on|off        Enable/disable gradient checkpointing (default: on)"
            echo "  --max_iter N              Override training iterations (syncs scheduler.cycle_lengths)"
            echo "  --grad_accum N            Override trainer.grad_accum_iter (gradient accumulation steps)"
            echo "  --freeze-tail [true|false]"
            echo "                            Freeze all params except layers.48-63 + lm_head"
            echo "                            (trainable_params + keys_to_select whitelist; default: false)"
            echo "                            Only valid with --tier super"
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
            echo "  VideoPhysics root default : $DATA_ROOT/videophysics"
            echo "  Overridable env : PRETRAINED_MODEL_PATH VIDEOPHYSICS_ROOT VLM_SAFETENSORS_PATH"
            echo "                    COSMOS_DATA_ROOT COSMOS_CKPT_ROOT COSMOS_PATHS_ENV"
            echo "                    HF_HOME OUTPUT_ROOT RUN_NAME"
            echo ""
            echo "Examples:"
            echo "  bash $0 --tier edge"
            echo "  bash $0 --tier super --freeze-tail"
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
        T_TOML="videophy2_sft_nano.toml"
        T_MODEL_NAME="Qwen3-VL-8B-Instruct"
        T_MASTER_PORT=29650
        T_GRAD_ACCUM_DEFAULT=8
        T_LOG_PREFIX="train_reasoner_"
        T_TITLE="Reasoner Nano"
        T_BACKBONE="Qwen3-VL-8B-Instruct"
        T_FREEZE_SUPPORTED=0
        ;;
    edge)
        T_TOML="videophy2_sft_edge.toml"
        T_MODEL_NAME="Cosmos3-Edge"
        T_MASTER_PORT=29662
        T_GRAD_ACCUM_DEFAULT=8
        T_LOG_PREFIX="train_reasoner_edge_"
        T_TITLE="Reasoner Edge"
        T_BACKBONE="Cosmos3-Edge Reasoner (Nemotron-2B-Dense-VL + SigLIP2, full fine-tune)"
        T_FREEZE_SUPPORTED=0
        ;;
    super)
        T_TOML="videophy2_sft_super.toml"
        T_MODEL_NAME="Qwen3-VL-32B-Instruct"
        T_MASTER_PORT=29660
        T_GRAD_ACCUM_DEFAULT=1
        T_LOG_PREFIX="train_reasoner_super_"
        T_TITLE="Reasoner Super"
        T_BACKBONE="Qwen3-VL-32B-Instruct (full fine-tune)"
        T_FREEZE_SUPPORTED=1
        ;;
    *)
        echo "Error: --tier must be one of nano|edge|super, got: $TIER"
        exit 1
        ;;
esac

PRETRAINED_MODEL_PATH="${PRETRAINED_MODEL_PATH:-$CKPT_ROOT/$T_MODEL_NAME}"

# 在 cd 前固定相对路径，避免切换工作目录后路径失效。
for path_var in PRETRAINED_MODEL_PATH VIDEOPHYSICS_ROOT VLM_SAFETENSORS_PATH; do
    path_value="${!path_var}"
    if [[ -n "$path_value" && "$path_value" != /* ]]; then
        printf -v "$path_var" '%s' "$PWD/$path_value"
    fi
done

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

if [[ "$FREEZE_TAIL" == "true" && "$T_FREEZE_SUPPORTED" != "1" ]]; then
    echo "Error: --freeze-tail is only supported with --tier super (got: $TIER)"
    if [[ "$TIER" == "edge" ]]; then
        echo "Hint : Edge reasoner 是 2B（Nemotron-2B-Dense-VL），视觉塔(SigLIP2)已在"
        echo "       videophy2_sft_edge 实验里通过 frozen_params 默认冻结，无需 --freeze-tail。"
    fi
    exit 1
fi

if [[ "$RECOMPUTE" == "on" ]]; then
    RECOMPUTE_MODE="full"
else
    RECOMPUTE_MODE="none"
fi

if [[ ! -d "$PRETRAINED_MODEL_PATH" ]]; then
    echo "Warning: Pretrained model directory not found at '$PRETRAINED_MODEL_PATH' (set PRETRAINED_MODEL_PATH / COSMOS_CKPT_ROOT or --pretrained_model_path)"
fi

if [[ ! -d "$VIDEOPHYSICS_ROOT" ]]; then
    echo "Warning: VideoPhysics root directory not found at '$VIDEOPHYSICS_ROOT' (set VIDEOPHYSICS_ROOT or --videophysics_root)"
fi

echo "========================================"
echo "  Launch Configuration ($T_TITLE)"
echo "========================================"
echo "  Tier                     : $TIER"
echo "  SFT toml                 : examples/toml/sft_config/$T_TOML"
echo "  Node count (NPU devices) : $NODE_COUNT"
echo "  Pretrained model path    : $PRETRAINED_MODEL_PATH"
echo "  VideoPhysics root        : $VIDEOPHYSICS_ROOT"
echo "  Safetensors override     : ${VLM_SAFETENSORS_PATH:-<none, weights from model_name>}"
echo "  Backbone                 : $T_BACKBONE"
echo ""
echo "  Recompute (grad ckpt)    : $RECOMPUTE"
echo "  Max iterations          : ${MAX_ITER:-<toml default>}"
echo "  Grad accum               : ${GRAD_ACCUM:-<toml default, tier=$T_GRAD_ACCUM_DEFAULT>}"
if [[ "$T_FREEZE_SUPPORTED" == "1" ]]; then
    echo "  Freeze-tail              : $FREEZE_TAIL"
fi
echo "========================================"

# NPU 与训练环境
set -euo pipefail
cd "$REPO_ROOT"

export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=2
export MULTI_STREAM_MEMORY_REUSE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export COSMOS_DEVICE="npu"
export TORCHDYNAMO_DISABLE=1
export HF_HUB_OFFLINE=1
# 未设置 HF_HOME 时使用 Hugging Face 默认缓存。
if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
fi
export PYTHONWARNINGS="ignore::UserWarning:triton.language.semantic"

unset http_proxy https_proxy

export PRETRAINED_MODEL_PATH="$PRETRAINED_MODEL_PATH"
export VIDEOPHYSICS_ROOT

# 数据准备见 README；离线模式下不自动下载。
if [[ ! -d "$VIDEOPHYSICS_ROOT/videophy2_train" || ! -d "$VIDEOPHYSICS_ROOT/videophy2_val" ]]; then
    echo "Error: VideoPhy-2 train/val directories not found under: $VIDEOPHYSICS_ROOT"
    echo "Prepare the dataset first using the preprocessing command in README.md."
    exit 1
fi

# 构造训练覆盖参数并启动
ITER_OVERRIDES=""
if [[ -n "$MAX_ITER" ]]; then
    ITER_OVERRIDES="trainer.max_iter=$MAX_ITER scheduler.cycle_lengths=[$MAX_ITER]"
fi

ACCUM_OVERRIDES=""
if [[ -n "$GRAD_ACCUM" ]]; then
    ACCUM_OVERRIDES="trainer.grad_accum_iter=$GRAD_ACCUM"
fi

# 显式传递 model_name，覆盖各档 TOML 中的环境变量引用。
BACKBONE_OVERRIDE="model.config.policy.backbone.model_name=$PRETRAINED_MODEL_PATH"

# 未指定时显式置空，权重由 model_name 提供。
SAFETENSORS_OVERRIDE="model.config.policy.backbone.safetensors_path=$VLM_SAFETENSORS_PATH"

# 仅训练最后 16 层和 lm_head。
FREEZE_OVERRIDES=""
if [[ "$FREEZE_TAIL" == "true" ]]; then
    FREEZE_OVERRIDES="model.config.freeze.trainable_params=[layers.48,layers.49,layers.50,layers.51,layers.52,layers.53,layers.54,layers.55,layers.56,layers.57,layers.58,layers.59,layers.60,layers.61,layers.62,layers.63,lm_head] optimizer.keys_to_select=[layers.48,layers.49,layers.50,layers.51,layers.52,layers.53,layers.54,layers.55,layers.56,layers.57,layers.58,layers.59,layers.60,layers.61,layers.62,layers.63,lm_head]"
    echo "Freeze-tail mode ON: trainable = layers.48-63 + lm_head only"
fi

NW_OVERRIDES=""
if [[ -n "$NUM_WORKERS" ]]; then
    NW_OVERRIDES="dataloader_train.num_workers=$NUM_WORKERS"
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
    -- "$BACKBONE_OVERRIDE" "$SAFETENSORS_OVERRIDE" optimizer=adamw \
    model.config.activation_checkpointing.mode="$RECOMPUTE_MODE" $ITER_OVERRIDES $FREEZE_OVERRIDES ${NW_OVERRIDES:-} ${ACCUM_OVERRIDES:-} 2>&1 | tee "$LOG_FILE"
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

# Nominal tokens/step = NODE_COUNT * grad_accum * max_samples_per_batch(1) * max_sequence_length(16000)
GRAD_ACCUM_EFF=${GRAD_ACCUM:-$T_GRAD_ACCUM_DEFAULT}
TOKENS_PER_STEP=$(( NODE_COUNT * GRAD_ACCUM_EFF * 16000 ))
echo "  Nominal TPS formula      : NPU * grad_accum * 16000 / avg_iter_time (iter 30-50)"

# 从 ITER_TIME 中提取纯数字时间值（格式如 "0.85s (avg over 10 iterations, iter 30-50)"）
ITER_TIME_VAL=$(echo "$ITER_TIME" | awk '{print $1}' | sed 's/s//')

if [[ -n "$ITER_TIME_VAL" && "$ITER_TIME_VAL" != "N/A" ]] && echo "$ITER_TIME_VAL" | grep -qE '^[0-9]+\.?[0-9]*$'; then
    TPS=$(awk -v tokens="$TOKENS_PER_STEP" -v time="$ITER_TIME_VAL" 'BEGIN {
        tps = tokens / time
        if (tps >= 1000000) {
            printf "%.2fM tokens/s (raw: %.0f)", tps / 1000000, tps
        } else if (tps >= 1000) {
            printf "%.2fK tokens/s (raw: %.0f)", tps / 1000, tps
        } else {
            printf "%.0f tokens/s", tps
        }
    }')
    printf "  Nominal TPS              : %s\n" "$TPS"
    printf "  Nominal Tokens per Step  : %d\n" "$TOKENS_PER_STEP"
else
    echo "  Nominal TPS              : N/A (no iter time data)"
fi


echo "========================================"

exit $TRAIN_EXIT_CODE
