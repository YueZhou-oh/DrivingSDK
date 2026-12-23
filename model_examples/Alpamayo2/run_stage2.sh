#!/bin/bash
# Alpamayo2-Super SFT on Ascend NPU.
#
# Example:
#   STAGE1_CKPT=/path/checkpoint-1000 NPROC=8 MAX_STEPS=1500 bash run_stage2.sh
set -eo pipefail

export WORKSPACE="${WORKSPACE:-$(cd "$(dirname "$0")" && pwd)}"
export PAI_DIR="${PAI_DIR:-$WORKSPACE/datasets/PhysicalAI-Autonomous-Vehicles}"
export MODEL_ID="${MODEL_ID:-$WORKSPACE/models/Alpamayo2-Super}"
export STAGE1_CKPT="${STAGE1_CKPT:?STAGE1_CKPT must point to the stage-1 checkpoint}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WORKSPACE/outputs/alpamayo2-stage2-$(date +%Y%m%d-%H%M%S)}"
export CANN_HOME="${CANN_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
export RECIPES_DIR="${RECIPES_DIR:-$WORKSPACE/src/alpamayo-recipes}"
export ALPAMAYO2_DIR="${ALPAMAYO2_DIR:-$WORKSPACE/src/alpamayo2}"

NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29502}"
MAX_STEPS="${MAX_STEPS:-1500}"
GRAD_ACC="${GRAD_ACC:-2}"
TRAIN_CHUNKS="${TRAIN_CHUNKS:-0-99}"
VAL_CHUNKS="${VAL_CHUNKS:-99-100}"
SAVE_STRATEGY="${SAVE_STRATEGY:-no}"
SAVE_STEPS="${SAVE_STEPS:-500}"
SAVE_LIMIT="${SAVE_LIMIT:-4}"
DEEPSPEED_CFG="${DEEPSPEED_CFG:-configs/deepspeed/zero3.json}"
PAD_TO_FIXED_LENGTH="${PAD_TO_FIXED_LENGTH:-false}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ -f "$CANN_HOME/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source "$CANN_HOME/set_env.sh"
fi

export PYTHONPATH="$RECIPES_DIR/src:$RECIPES_DIR/recipes:$ALPAMAYO2_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
# Match the visible device list to NPROC when changing the card count.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE=16666-16800
export TASK_QUEUE_ENABLE=1
# Adjust the CPU ranges if the host uses a different topology.
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF-1,npu0:288-311,npu1:312-335,npu2:96-119,npu3:120-143,npu4:144-167,npu5:168-191,npu6:336-359,npu7:360-383}"
export DS_NPU_PREDIV_CHUNK_ELEMS=67108864

mkdir -p "$OUTPUT_DIR"
cd "$RECIPES_DIR/recipes/alpamayo2_sft"

torchrun \
  --nnodes=1 \
  --nproc_per_node="$NPROC" \
  --master_port="$MASTER_PORT" \
  -m alpamayo2_sft.train_hf \
  --config-path pkg://alpamayo2_sft/configs \
  --config-name sft_stage2 \
  model.pretrained_model_name_or_path="$MODEL_ID" \
  model.stage1_vlm_checkpoint_path="$STAGE1_CKPT" \
  data.train_dataset.local_dir="$PAI_DIR" \
  data.train_dataset.chunk_ids="$TRAIN_CHUNKS" \
  data.val_dataset.local_dir="$PAI_DIR" \
  data.val_dataset.chunk_ids="$VAL_CHUNKS" \
  trainer.deepspeed="$DEEPSPEED_CFG" \
  trainer.max_steps="$MAX_STEPS" \
  trainer.gradient_accumulation_steps="$GRAD_ACC" \
  data.collator.pad_to_fixed_length="$PAD_TO_FIXED_LENGTH" \
  trainer.logging_steps=1 \
  trainer.save_steps="$SAVE_STEPS" \
  trainer.save_total_limit="$SAVE_LIMIT" \
  +trainer.save_strategy="$SAVE_STRATEGY" \
  paths.output_dir="$OUTPUT_DIR" \
  $EXTRA_ARGS \
  2>&1 | tee "$OUTPUT_DIR/train_stage2_$(date +%Y%m%d-%H%M%S).log"
