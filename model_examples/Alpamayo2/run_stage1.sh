#!/bin/bash
# Alpamayo2-Super SFT on Ascend NPU.
#
# Example:
#   WORKSPACE=/path/to/workspace NPROC=8 MAX_STEPS=1500 GRAD_ACC=2 bash run_stage1.sh
#
set -eo pipefail

# ---------- user configurable ----------
export WORKSPACE="${WORKSPACE:-$(cd "$(dirname "$0")" && pwd)}"
export PAI_DIR="${PAI_DIR:-$WORKSPACE/datasets/PhysicalAI-Autonomous-Vehicles}"
export MODEL_ID="${MODEL_ID:-$WORKSPACE/models/Alpamayo2-Super}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WORKSPACE/outputs/alpamayo2-stage1-$(date +%Y%m%d-%H%M%S)}"
export CANN_HOME="${CANN_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
export RECIPES_DIR="${RECIPES_DIR:-$WORKSPACE/src/alpamayo-recipes}"
export ALPAMAYO2_DIR="${ALPAMAYO2_DIR:-$WORKSPACE/src/alpamayo2}"
PREDIV_OVERLAY="${PREDIV_OVERLAY:-}"          # optional DeepSpeed NPU predivide overlay

NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29501}"
MAX_STEPS="${MAX_STEPS:-1500}"
GRAD_ACC="${GRAD_ACC:-2}"
TRAIN_CHUNKS="${TRAIN_CHUNKS:-0-99}"
VAL_CHUNKS="${VAL_CHUNKS:-99-100}"
SAVE_STRATEGY="${SAVE_STRATEGY:-no}"
SAVE_STEPS="${SAVE_STEPS:-500}"
SAVE_LIMIT="${SAVE_LIMIT:-4}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
DEEPSPEED_CFG="${DEEPSPEED_CFG:-configs/deepspeed/zero3.json}"
RESUME_CKPT="${RESUME_CKPT:-}"
SPARSE_VLM_LOSS="${SPARSE_VLM_LOSS:-true}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
PAD_TO_FIXED_LENGTH="${PAD_TO_FIXED_LENGTH:-false}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
# ---------------------------------------

if [ -f "$CANN_HOME/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source "$CANN_HOME/set_env.sh"
fi

[ -d "$PAI_DIR" ]   || { echo "PAI_DIR not found: $PAI_DIR" >&2; exit 1; }
[ -d "$MODEL_ID" ]  || { echo "MODEL_ID not found: $MODEL_ID" >&2; exit 1; }

export PYTHONPATH="$RECIPES_DIR/src:$RECIPES_DIR/recipes:$ALPAMAYO2_DIR/src${PREDIV_OVERLAY:+:$PREDIV_OVERLAY}${PYTHONPATH:+:$PYTHONPATH}"
# Match the visible device list to NPROC when changing the card count.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE=16666-16800
export TASK_QUEUE_ENABLE=1
# Adjust the CPU ranges if the host uses a different topology.
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF-1,npu0:288-311,npu1:312-335,npu2:96-119,npu3:120-143,npu4:144-167,npu5:168-191,npu6:336-359,npu7:360-383}"
export DS_NPU_PREDIV_CHUNK_ELEMS=67108864
export DS_NPU_PREDIV_USE_MUL="${DS_NPU_PREDIV_USE_MUL:-1}"
export ALPAMAYO_SAVE_DOWN_PROJ_LAST_N="${ALPAMAYO_SAVE_DOWN_PROJ_LAST_N:-64}"

mkdir -p "$OUTPUT_DIR"
cd "$RECIPES_DIR/recipes/alpamayo2_sft"

RESUME_ARG=()
[ -n "$RESUME_CKPT" ] && RESUME_ARG=(trainer.resume_from_checkpoint="$RESUME_CKPT")

torchrun \
  --nnodes=1 \
  --nproc_per_node="$NPROC" \
  --master_port="$MASTER_PORT" \
  -m alpamayo2_sft.train_hf \
  --config-path pkg://alpamayo2_sft/configs \
  --config-name sft_stage1 \
  model.pretrained_model_name_or_path="$MODEL_ID" \
  +model.sparse_vlm_loss="$SPARSE_VLM_LOSS" \
  data.train_dataset.local_dir="$PAI_DIR" \
  data.train_dataset.chunk_ids="$TRAIN_CHUNKS" \
  data.val_dataset.local_dir="$PAI_DIR" \
  data.val_dataset.chunk_ids="$VAL_CHUNKS" \
  trainer.deepspeed="$DEEPSPEED_CFG" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.gradient_checkpointing="$GRADIENT_CHECKPOINTING" \
  trainer.gradient_accumulation_steps="$GRAD_ACC" \
  data.collator.pad_to_fixed_length="$PAD_TO_FIXED_LENGTH" \
  trainer.logging_steps="$LOGGING_STEPS" \
  +trainer.save_strategy="$SAVE_STRATEGY" \
  trainer.save_steps="$SAVE_STEPS" \
  trainer.save_total_limit="$SAVE_LIMIT" \
  paths.output_dir="$OUTPUT_DIR" \
  "${RESUME_ARG[@]}" \
  $EXTRA_ARGS \
  2>&1 | tee "$OUTPUT_DIR/train_stage1_$(date +%Y%m%d-%H%M%S).log"
