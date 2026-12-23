#!/usr/bin/env bash
# Ascend DROID accuracy/performance launcher; select with --mode=full|perf.
set -euo pipefail

dreamzero_help() {
    cat <<'EOF'
Usage: bash test/train.sh [--mode=full|perf] [--name=value ...] [--dry_run]

Wan2.1-I2V-14B DROID test; use an activated Python environment.
  --mode=full                 full: accuracy (1000 steps); perf: performance (100)
  --num_npus=8                 Number of Ascend devices per node
  --micro_batch_size=1         Per-device batch size (--batch_size is an alias)
  --global_batch_size=N        Derive gradient accumulation from the total batch
  --gradient_accumulation_steps=1
  --gradient_checkpointing_blocks=N  Requires source with block checkpointing support
  --max_steps=N                Optimizer steps (full: 1000, perf: 100)
  --warmup_steps=10            Exclude these initial steps from timing statistics
  --perf_steps=90              Use this many final measured steps after warmup
  --dataset_path=PATH          Default: SOURCE/data/droid_lerobot
  --model_path=PATH            Default: SOURCE/checkpoints/Wan2.1-I2V-14B-480P
  --tokenizer_path=PATH        Default: SOURCE/checkpoints/umt5-xxl
  --output_dir=PATH            Default: SOURCE/test_outputs/MODE_TIMESTAMP_PID
  --deepspeed_config=PATH      Default: zero3_sft.json (full) / zero3.json (lora)
  --train_architecture=full    full or lora (lora requires a ZeRO stage below 3)
  --learning_rate=FLOAT        Default: 1e-5 (full) / 1e-4 (lora)
  --dataloader_num_workers=1
  --source_dir=PATH            Source repository (otherwise auto-detected)
  --config_path=PATH           Default: SOURCE/groot/vla/configs/conf.yaml
  --nnodes=1                  Also reads NNODES
  --node_rank=0               Also reads NODE_RANK
  --master_addr=127.0.0.1     Also reads MASTER_ADDR; required for multiple nodes
  --master_port=29500         Also reads MASTER_PORT
  --dry_run                   Print command; do not check resources or run training
  --help, -h

Relative explicit paths resolve from the caller's working directory. Existing
nonempty output directories are rejected. This test never downloads resources.
warmup_steps + perf_steps must not exceed max_steps (set both for short runs).
PYTHON_BIN overrides the activated python. Optionally set ASCEND_ENV_SCRIPT to
the CANN set_env.sh to source. Multi-node runs use OUTPUT/node_RANK on each node;
run the same command on all nodes with distinct node_rank and a reachable master.
Checkpoints and profiling are disabled, including the final model export;
trainer_state.json, loss_log.jsonl, step_times.jsonl and summary.json are retained.
Throughput is training samples/second, not video frames/second. Consecutive
optimizer-step timing includes data preparation, accumulated forward/backward,
optimizer update and preceding logging; timing reduction/JSON output is excluded.
EOF
}

dreamzero_error() { printf 'ERROR: %s\n' "$*" >&2; return 1; }

dreamzero_positive_integer() {
    [[ "$2" =~ ^[1-9][0-9]*$ ]] || dreamzero_error "$1 must be a positive integer: $2"
}

dreamzero_hydra_string() {
    local value="$1"
    value="${value//\\/\\\\}"
    value="${value//\"/\\\"}"
    printf '"%s"' "$value"
}

dreamzero_test_main() {
    local mode=full
    local test_dir scripts_dir source_dir=""
    test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    scripts_dir="$(cd -- "$test_dir/../scripts" && pwd)"
    local num_npus=8 batch_size=1 gradient_accumulation_steps=1
    local global_batch_size="" config_path=""
    local nnodes="${NNODES:-1}" node_rank="${NODE_RANK:-0}"
    local master_addr="${MASTER_ADDR:-}" master_port="${MASTER_PORT:-29500}"
    local batch_size_set=false accumulation_set=false
    local gradient_checkpointing_blocks=""
    local max_steps="" warmup_steps=10 perf_steps=90
    local dataset_path="" model_path="" tokenizer_path="" output_dir=""
    local deepspeed_config="" train_architecture=full learning_rate=""
    local dataloader_num_workers=1 dry_run=false option value
    for option in "$@"; do
        case "$option" in
            --help|-h) dreamzero_help; return 0 ;;
            --dry_run) dry_run=true ;;
            --*=*)
                value="${option#*=}"
                [[ -n "$value" ]] || { dreamzero_error "empty argument: $option"; return 1; }
                case "${option%%=*}" in
                    --mode) mode="$value" ;;
                    --num_npus) num_npus="$value" ;;
                    --micro_batch_size|--batch_size)
                        if [[ "$batch_size_set" == true && "$batch_size" != "$value" ]]; then
                            dreamzero_error "conflicting batch_size and micro_batch_size"; return 1
                        fi
                        batch_size="$value"; batch_size_set=true ;;
                    --global_batch_size) global_batch_size="$value" ;;
                    --gradient_accumulation_steps) gradient_accumulation_steps="$value"; accumulation_set=true ;;
                    --gradient_checkpointing_blocks) gradient_checkpointing_blocks="$value" ;;
                    --max_steps) max_steps="$value" ;;
                    --warmup_steps) warmup_steps="$value" ;;
                    --perf_steps) perf_steps="$value" ;;
                    --dataset_path) dataset_path="$value" ;;
                    --model_path) model_path="$value" ;;
                    --tokenizer_path) tokenizer_path="$value" ;;
                    --output_dir) output_dir="$value" ;;
                    --deepspeed_config) deepspeed_config="$value" ;;
                    --train_architecture) train_architecture="$value" ;;
                    --learning_rate) learning_rate="$value" ;;
                    --dataloader_num_workers) dataloader_num_workers="$value" ;;
                    --source_dir) source_dir="$value" ;;
                    --config_path) config_path="$value" ;;
                    --nnodes) nnodes="$value" ;;
                    --node_rank) node_rank="$value" ;;
                    --master_addr) master_addr="$value" ;;
                    --master_port) master_port="$value" ;;
                    *) dreamzero_error "unknown argument: $option"; return 1 ;;
                esac ;;
            *) dreamzero_error "unknown argument: $option (expected --name=value)"; return 1 ;;
        esac
    done
    case "$mode" in
        full) max_steps="${max_steps:-1000}" ;;
        perf) max_steps="${max_steps:-100}" ;;
        *) dreamzero_error "mode must be full (accuracy) or perf (performance): $mode"; return 1 ;;
    esac
    if [[ -z "$source_dir" ]]; then
        if [[ -f "$test_dir/../groot/vla/configs/conf.yaml" ]]; then
            source_dir="$test_dir/.."
        elif [[ -f "$test_dir/../dreamzero/groot/vla/configs/conf.yaml" ]]; then
            source_dir="$test_dir/../dreamzero"
        else
            dreamzero_error "cannot locate DreamZero source; pass --source_dir=PATH"; return 1
        fi
    fi
    source_dir="$(realpath -m -- "$source_dir")"
    [[ -f "$source_dir/groot/vla/configs/conf.yaml" ]] || {
        dreamzero_error "invalid DreamZero source directory: $source_dir"; return 1;
    }
    dreamzero_positive_integer num_npus "$num_npus"
    dreamzero_positive_integer nnodes "$nnodes"
    [[ "$node_rank" =~ ^(0|[1-9][0-9]*)$ ]] && (( node_rank < nnodes )) || {
        dreamzero_error "node_rank must be an integer in [0, nnodes)"; return 1;
    }
    dreamzero_positive_integer master_port "$master_port"
    (( master_port <= 65535 )) || { dreamzero_error "master_port must be <= 65535"; return 1; }
    if [[ -z "$master_addr" ]]; then
        (( nnodes == 1 )) || {
            dreamzero_error "set master_addr or MASTER_ADDR for multi-node training"; return 1;
        }
        master_addr=127.0.0.1
    fi
    dreamzero_positive_integer batch_size "$batch_size"
    dreamzero_positive_integer gradient_accumulation_steps "$gradient_accumulation_steps"
    local micro_global_batch=$((nnodes * num_npus * batch_size))
    if [[ -n "$global_batch_size" ]]; then
        dreamzero_positive_integer global_batch_size "$global_batch_size"
        (( global_batch_size % micro_global_batch == 0 )) || {
            dreamzero_error "global_batch_size must be divisible by nnodes * num_npus * micro_batch_size ($micro_global_batch)"; return 1;
        }
        local derived_accumulation=$((global_batch_size / micro_global_batch))
        if [[ "$accumulation_set" == true && "$gradient_accumulation_steps" != "$derived_accumulation" ]]; then
            dreamzero_error "global_batch_size conflicts with gradient_accumulation_steps"; return 1
        fi
        gradient_accumulation_steps="$derived_accumulation"
    else
        global_batch_size=$((micro_global_batch * gradient_accumulation_steps))
    fi
    if [[ -n "$gradient_checkpointing_blocks" ]]; then
        [[ "$gradient_checkpointing_blocks" =~ ^(0|[1-9][0-9]*)$ ]] && (( gradient_checkpointing_blocks <= 40 )) || {
            dreamzero_error "gradient_checkpointing_blocks must be an integer between 0 and 40"; return 1;
        }
    fi
    dreamzero_positive_integer max_steps "$max_steps"
    dreamzero_positive_integer perf_steps "$perf_steps"
    [[ "$warmup_steps" =~ ^(0|[1-9][0-9]*)$ ]] || {
        dreamzero_error "warmup_steps must be a nonnegative integer"; return 1;
    }
    [[ "$dataloader_num_workers" =~ ^(0|[1-9][0-9]*)$ ]] || {
        dreamzero_error "dataloader_num_workers must be a nonnegative integer"; return 1;
    }
    (( warmup_steps + perf_steps <= max_steps )) || {
        dreamzero_error "warmup_steps + perf_steps must be <= max_steps"; return 1;
    }
    case "$train_architecture" in full|lora) ;; *)
        dreamzero_error "train_architecture must be full or lora"; return 1 ;; esac
    local save_lora_only=false
    if [[ "$train_architecture" == full ]]; then
        learning_rate="${learning_rate:-1e-5}"
        deepspeed_config="${deepspeed_config:-$source_dir/groot/vla/configs/deepspeed/zero3_sft.json}"
    else
        save_lora_only=true
        learning_rate="${learning_rate:-1e-4}"
        deepspeed_config="${deepspeed_config:-$source_dir/groot/vla/configs/deepspeed/zero3.json}"
    fi
    [[ "$learning_rate" =~ ^[0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?$ ]] || {
        dreamzero_error "invalid learning_rate: $learning_rate"; return 1;
    }
    dataset_path="$(realpath -m -- "${dataset_path:-$source_dir/data/droid_lerobot}")"
    model_path="$(realpath -m -- "${model_path:-$source_dir/checkpoints/Wan2.1-I2V-14B-480P}")"
    tokenizer_path="$(realpath -m -- "${tokenizer_path:-$source_dir/checkpoints/umt5-xxl}")"
    output_dir="$(realpath -m -- "${output_dir:-$source_dir/test_outputs/${mode}_$(date +%Y%m%d_%H%M%S)_$$}")"
    # Separate node-local launcher artifacts even when OUTPUT is on shared storage.
    (( nnodes == 1 )) || output_dir="$output_dir/node_$node_rank"
    deepspeed_config="$(realpath -m -- "$deepspeed_config")"
    config_path="$(realpath -m -- "${config_path:-$source_dir/groot/vla/configs/conf.yaml}")"
    [[ -f "$config_path" && "$config_path" == *.yaml ]] || {
        dreamzero_error "config_path must be an existing Hydra .yaml file: $config_path"; return 1;
    }
    local config_dir config_name
    config_dir="$(dirname -- "$config_path")"
    config_name="$(basename -- "$config_path" .yaml)"
    local python_bin="${PYTHON_BIN:-python}"
    command -v "$python_bin" >/dev/null || {
        dreamzero_error "Python not found: $python_bin; activate the training environment or set PYTHON_BIN"; return 1;
    }
    # Keep the environment's bin/python path: resolving its symlink can bypass
    # a virtualenv's pyvenv.cfg and select the system environment instead.
    python_bin="$(command -v "$python_bin")"
    [[ "$python_bin" == /* ]] || python_bin="$PWD/$python_bin"
    export PYTHON_BIN="$python_bin"
    # Parsing the actual JSON also handles arbitrary ZeRO configuration names.
    local zero_stage
    zero_stage="$("$python_bin" "$scripts_dir/validate_resources.py" --deepspeed_config "$deepspeed_config" --stage_only)"
    if [[ "$train_architecture" == lora && "$zero_stage" == 3 ]]; then
        dreamzero_error "NPU ZeRO-3 requires train_architecture=full; LoRA requires an explicit ZeRO<3 config"; return 1
    fi
    export DREAMZERO_NPU_ZERO3=false
    [[ "$zero_stage" != 3 ]] || export DREAMZERO_NPU_ZERO3=true
    local persistent_workers=true
    (( dataloader_num_workers > 0 )) || persistent_workers=false
    local -a command=("$python_bin" -m torch.distributed.run "--nnodes=$nnodes"
        "--nproc_per_node=$num_npus" "--node_rank=$node_rank" "--master_addr=$master_addr"
        "--master_port=$master_port" --no-python "$python_bin" -u "$scripts_dir/train.py"
        --config-path "$config_dir" --config-name "$config_name"
        "hydra.run.dir=$(dreamzero_hydra_string "$output_dir/hydra")" hydra.job.chdir=false
        report_to=none training_args.report_to=none load_from_yaml=null
        trainer.enable_profiling=false trainer.enable_prof_callback=false
        trainer.benchmark_time=false logging_steps=1 +training_args.logging_nan_inf_filter=false
        data=dreamzero/droid_relative
        wandb_project=dreamzero "train_architecture=$train_architecture"
        num_frames=33 action_horizon=24 num_views=3 model=dreamzero/vla
        model/dreamzero/action_head=wan_flow_matching_action_tf
        model/dreamzero/transform=dreamzero_cotrain num_frame_per_block=2
        num_action_per_block=24 num_state_per_block=1 seed=42
        "training_args.learning_rate=$learning_rate"
        "training_args.deepspeed=$(dreamzero_hydra_string "$deepspeed_config")"
        training_args.warmup_ratio=0.05 "output_dir=$(dreamzero_hydra_string "$output_dir")"
        "training_args.output_dir=$(dreamzero_hydra_string "$output_dir")"
        "per_device_train_batch_size=$batch_size" "training_args.per_device_train_batch_size=$batch_size"
        "gradient_accumulation_steps=$gradient_accumulation_steps"
        "training_args.gradient_accumulation_steps=$gradient_accumulation_steps"
        "global_batch_size=$global_batch_size" "max_steps=$max_steps" "training_args.max_steps=$max_steps" weight_decay=1e-5
        save_strategy=no training_args.save_strategy=no ++save_final_model=false upload_checkpoints=false save_total_limit=5
        bf16=true tf32=false eval_bf16=true dataloader_pin_memory=false
        "dataloader_num_workers=$dataloader_num_workers" "dataloader_persistent_workers=$persistent_workers"
        image_resolution_width=320
        image_resolution_height=176 "save_lora_only=$save_lora_only" max_chunk_size=4 frame_seqlen=880
        "droid_data_root=$(dreamzero_hydra_string "$dataset_path")"
        "dit_version=$(dreamzero_hydra_string "$model_path")"
        "text_encoder_pretrained_path=$(dreamzero_hydra_string "$model_path/models_t5_umt5-xxl-enc-bf16.pth")"
        "image_encoder_pretrained_path=$(dreamzero_hydra_string "$model_path/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth")"
        "vae_pretrained_path=$(dreamzero_hydra_string "$model_path/Wan2.1_VAE.pth")"
        "tokenizer_path=$(dreamzero_hydra_string "$tokenizer_path")")
    if [[ -n "$gradient_checkpointing_blocks" ]]; then
        local checkpointing_source="$source_dir/groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py"
        if [[ ! -f "$checkpointing_source" ]] || [[ "$(< "$checkpointing_source")" != *gradient_checkpointing_blocks* ]]; then
            dreamzero_error "source does not support gradient_checkpointing_blocks: $source_dir"; return 1
        fi
        command+=("action_head_cfg.config.diffusion_model_cfg.gradient_checkpointing_blocks=$gradient_checkpointing_blocks")
    fi
    printf 'Mode: %s\nSource: %s\nOutput: %s\nZeRO stage: %s (DREAMZERO_NPU_ZERO3=%s)\n' \
        "$mode" "$source_dir" "$output_dir" "$zero_stage" "$DREAMZERO_NPU_ZERO3"
    printf 'Nodes: %s, node rank: %s, NPUs per node: %s\nMicro batch: %s, accumulation: %s, global batch: %s\n' \
        "$nnodes" "$node_rank" "$num_npus" "$batch_size" "$gradient_accumulation_steps" "$global_batch_size"
    printf 'Command: '; printf '%q ' "${command[@]}"; printf '\n'
    [[ "$dry_run" != true ]] || return 0
    if [[ -n "${ASCEND_ENV_SCRIPT:-}" ]]; then
        [[ -f "$ASCEND_ENV_SCRIPT" ]] || {
            dreamzero_error "ASCEND_ENV_SCRIPT not found: $ASCEND_ENV_SCRIPT"; return 1;
        }
        # CANN setup scripts may reference unset environment variables.
        set +u
        source "$ASCEND_ENV_SCRIPT"
        set -u
    fi
    "$python_bin" "$scripts_dir/validate_resources.py" --deepspeed_config "$deepspeed_config" \
        --dataset_path "$dataset_path" --model_path "$model_path" --tokenizer_path "$tokenizer_path"
    if [[ -e "$output_dir" ]]; then
        [[ -d "$output_dir" && -z "$(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
            dreamzero_error "output_dir must be absent or empty: $output_dir"; return 1;
        }
    fi
    mkdir -p -- "$output_dir"
    printf '%q ' "${command[@]}" > "$output_dir/command.sh"
    printf '\n' >> "$output_dir/command.sh"
    export DREAMZERO_DEVICE_BACKEND=npu ATTENTION_BACKEND=NPU HYDRA_FULL_ERROR=1
    export TORCHDYNAMO_DISABLE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
    export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}" CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
    export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
        local -a visible_devices
        IFS=',' read -r -a visible_devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
        (( ${#visible_devices[@]} >= num_npus )) || {
            dreamzero_error "ASCEND_RT_VISIBLE_DEVICES has fewer devices than num_npus=$num_npus"; return 1;
        }
    else
        local devices="" index
        for ((index=0; index<num_npus; index++)); do devices+="${devices:+,}$index"; done
        export ASCEND_RT_VISIBLE_DEVICES="$devices"
    fi
    (
        cd -- "$source_dir"
        "${command[@]}" 2>&1 | tee "$output_dir/train.log"
    )
    # Trainer state and timing JSONL are written only by global rank 0.
    if (( node_rank == 0 )); then
        "$python_bin" "$scripts_dir/summarize_results.py" --output_dir "$output_dir" --max_steps "$max_steps" \
            --warmup_steps "$warmup_steps" --perf_steps "$perf_steps" --require_timing --require_grad_norm \
            --display_metrics 2>&1 | tee "$output_dir/result.log"
    fi
}

dreamzero_test_main "$@"
