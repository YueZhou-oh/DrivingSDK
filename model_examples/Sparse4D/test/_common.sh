#!/usr/bin/env bash
# Sparse4D 训练/评估入口的共享实现（被 test/train_performance_8p.sh、test/train_full_8p.sh 调用）
#
# 约定：
#   - 本文件只放"入口逻辑"：参数解析、torchrun 启动、指标统计、仓库统一的输出格式；
#   - 模型适配（runtime Patcher）仍在 migrate_to_ascend/ 下，本文件不修改任何训练行为；
#   - 输出同时保留两套格式：
#       * 仓库统一格式（number of gpus / Final Performance images/sec / E2E / Accuracy mAP）
#       * 明细格式（Measured steps / Iteration time / FPS / Global batch size）
#
# 本文件不直接执行，请通过 test/train_*_8p.sh 调用。

set -uo pipefail

S4D_DEFAULT_WARMUP=${SPARSE4D_PERF_WARMUP_LOGS:-10}
S4D_PATCH_ARGS=()

s4d_die() { echo "[Sparse4D] $*" >&2; exit 2; }

# 定位适配目录：本文件可能在 <adapter>/test/（仓库内）或 <adapter>/Sparse4D/test/（安装后）
s4d_resolve_adapter() {
    local here cand
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    for cand in "$here/.." "$here/../.."; do
        if [[ -f "${cand}/migrate_to_ascend/train.py" ]]; then
            S4D_ADAPTER="$(cd "${cand}" && pwd -P)"
            return 0
        fi
    done
    echo "[Sparse4D] 找不到 migrate_to_ascend/train.py，请在 Sparse4D 模型适配目录下执行本脚本" >&2
    return 1
}

# 参数解析：调用前需已设置 S4D_NPU / S4D_BS / S4D_EPOCHS / S4D_WORKERS / S4D_PERF / S4D_EVAL
s4d_parse_args() {
    local arg
    for arg in "$@"; do
        case "${arg}" in
            --num-npu=*|--num_npu=*) S4D_NPU="${arg#*=}" ;;
            --batch-size=*)      S4D_BS="${arg#*=}" ;;
            --max-epochs=*)      S4D_EPOCHS="${arg#*=}" ;;
            --workers-per-gpu=*) S4D_WORKERS="${arg#*=}" ;;
            --config=*)          S4D_CONFIG="${arg#*=}" ;;
            --work-dir=*)        S4D_WORK_DIR="${arg#*=}" ;;
            --checkpoint=*)      S4D_CHECKPOINT="${arg#*=}" ;;
            --performance)       S4D_PERF=1 ;;
            --no-eval)           S4D_EVAL=0 ;;
            --no-sparse4d-patch|--no-legacy-optimizations|--disable-patch=*)
                                 S4D_PATCH_ARGS+=("${arg}") ;;
            -h|--help)           s4d_usage; exit 0 ;;
            *)
                if [[ "${arg}" =~ ^[0-9]+$ ]]; then
                    S4D_NPU="${arg}"          # 兼容历史调用：bash test/train_*_8p.sh 8
                else
                    echo "[Sparse4D] 未知参数: ${arg}" >&2
                    s4d_usage >&2
                    exit 2
                fi
                ;;
        esac
    done
}

s4d_check_nonnegative() { # name value
    [[ -z "$2" || "$2" =~ ^[0-9]+$ ]] || s4d_die "$1 必须是非负整数，当前为 '$2'"
}

s4d_check_positive() { # name value
    [[ "$2" =~ ^[0-9]+$ && "$2" -gt 0 ]] || s4d_die "$1 必须是正整数，当前为 '$2'"
}

# 主流程：$1 = performance|full
s4d_main() {
    local mode="$1"

    [[ -z "${S4D_BS}" ]] || s4d_check_positive "batch-size" "${S4D_BS}"
    [[ -z "${S4D_EPOCHS}" ]] || s4d_check_positive "max-epochs" "${S4D_EPOCHS}"
    s4d_check_nonnegative "workers-per-gpu" "${S4D_WORKERS}"
    s4d_check_nonnegative "SPARSE4D_PERF_WARMUP_LOGS" "${S4D_DEFAULT_WARMUP}"

    # shellcheck disable=SC1091
    source "${S4D_ADAPTER}/migrate_to_ascend/env_npu.sh"

    local visible_npu_count
    visible_npu_count=$(python -c 'import torch_npu; print(torch_npu.npu.device_count())') \
        || s4d_die "无法探测 NPU 设备，请先激活 Python / CANN 环境"
    [[ "${visible_npu_count}" =~ ^[0-9]+$ && "${visible_npu_count}" -gt 0 ]] \
        || s4d_die "当前环境看不到 NPU 设备"
    # 未指定 --num-npu 时使用全部可见设备（与 README 描述一致）
    S4D_NPU="${S4D_NPU:-${visible_npu_count}}"
    s4d_check_positive "num-npu" "${S4D_NPU}"
    (( S4D_NPU <= visible_npu_count )) \
        || s4d_die "请求 ${S4D_NPU} 张卡，但只可见 ${visible_npu_count} 张"

    local nnodes="${NNODES:-1}" node_rank="${NODE_RANK:-0}"
    local master_addr="${MASTER_ADDR:-127.0.0.1}" master_port="${MASTER_PORT:-29501}"
    [[ "${nnodes}" =~ ^[0-9]+$ && "${nnodes}" -gt 0 ]] \
        || s4d_die "NNODES 必须是正整数，当前为 '${nnodes}'"
    [[ "${node_rank}" =~ ^[0-9]+$ ]] && (( node_rank < nnodes )) \
        || s4d_die "NODE_RANK 必须是小于 NNODES 的非负整数，当前为 '${node_rank}'"

    export SPARSE4D_SOURCE_DIR="${SPARSE4D_SOURCE_DIR:-${S4D_ADAPTER}/Sparse4D}"
    export SPARSE4D_NUM_NPU="${S4D_NPU}"
    # 仅在显式指定时覆盖模型配置（与旧 train.sh 一致）
    [[ -n "${S4D_BS}" ]] && export SPARSE4D_BATCH_SIZE="${S4D_BS}"
    [[ -n "${S4D_EPOCHS}" ]] && export SPARSE4D_MAX_EPOCHS="${S4D_EPOCHS}"
    [[ -n "${S4D_WORKERS}" ]] && export SPARSE4D_WORKERS_PER_GPU="${S4D_WORKERS}"

    local config="${S4D_CONFIG}"
    [[ "${config}" = /* ]] || config="${SPARSE4D_SOURCE_DIR}/${config}"
    [[ -f "${config}" ]] || s4d_die "找不到配置文件: ${config}"

    local batch_size="${S4D_BS}"
    if [[ -z "${batch_size}" ]]; then
        batch_size=$(python - "${config}" <<'PYCONFIG'
import sys
from mmcv import Config
cfg = Config.fromfile(sys.argv[1])
print(cfg.get("batch_size", cfg.data.get("samples_per_gpu", 6)))
PYCONFIG
        ) || s4d_die "无法从配置推导 batch size"
    fi

    local work_dir="${S4D_WORK_DIR}"
    mkdir -p "${work_dir}/logs"
    work_dir="$(cd "${work_dir}" && pwd -P)"
    local run_id log_file legacy_log report_file
    run_id="$(date +%Y%m%d_%H%M%S)"
    log_file="${work_dir}/logs/${run_id}_${mode}.log"
    report_file="${work_dir}/logs/${run_id}_${mode}_perf_report.log"

    # 仓库统一格式要求的日志文件名（落在调用者的 CWD，与历史脚本一致）
    if [[ "${mode}" == "performance" ]]; then
        legacy_log="${PWD}/train_performance.log"
    else
        legacy_log="${PWD}/train_full.log"
    fi
    : > "${legacy_log}"

    # 性能模式：mode 为 performance，或显式传了 --performance
    local perf=0
    [[ "${mode}" == "performance" || "${S4D_PERF:-0}" == "1" ]] && perf=1

    local -a args=("${S4D_ADAPTER}/migrate_to_ascend/train.py" "${config}" --work-dir "${work_dir}")
    (( perf == 1 )) && args+=(--performance)
    (( ${#S4D_PATCH_ARGS[@]} )) && args+=("${S4D_PATCH_ARGS[@]}")

    echo "Sparse4D log: ${log_file}"
    local start_time end_time train_status
    start_time=$(date +%s)
    "${TORCHRUN_BIN:-torchrun}" \
        --nproc_per_node="${S4D_NPU}" --nnodes="${nnodes}" --node_rank="${node_rank}" \
        --master_addr="${master_addr}" --master_port="${master_port}" \
        "${args[@]}" --launcher pytorch > "${log_file}" 2>&1
    train_status=$?
    end_time=$(date +%s)
    cat "${log_file}" 2>/dev/null || true
    cp -f "${log_file}" "${legacy_log}" 2>/dev/null \
        || echo "[Sparse4D] 警告：无法写入 ${legacy_log}" >&2

    if (( train_status != 0 )); then
        echo "Sparse4D training failed (status ${train_status}); see ${log_file}" >&2
        s4d_print_summary "${S4D_NPU}" "" "" "$((end_time - start_time))" ""
        exit "${train_status}"
    fi

    local map_score="" step_time="" fps="" measured="" global_bs=""

    # 统计与报告仅 rank0 输出（与旧 train.sh 一致）
    if (( node_rank == 0 )); then
        local stats
        stats=$(awk -v warmup="${S4D_DEFAULT_WARMUP}" '
            /mmdet - INFO - (Iter|Epoch)/ && match($0, /[ ,]time: [0-9]+(\.[0-9]+)?/) {
                value = substr($0, RSTART, RLENGTH)
                sub(/^.*time: /, "", value)
                if (++n > warmup) { sum += value; count++ }
            }
            END { if (count > 0) printf "%d %.6f", count, sum / count }
        ' "${log_file}")
        if [[ -z "${stats}" ]]; then
            echo "No post-warmup iteration timings found in ${log_file}" >&2
            s4d_print_summary "${S4D_NPU}" "" "" "$((end_time - start_time))" ""
            exit 1
        fi
        read -r measured step_time <<< "${stats}"
        global_bs=$(( S4D_NPU * nnodes * batch_size ))
        fps=$(awk -v batch="${global_bs}" -v step="${step_time}" 'BEGIN { printf "%.3f", batch / step }')

        {
            echo "Measured steps (after ${S4D_DEFAULT_WARMUP} warmup logs) = ${measured}"
            echo "Iteration time (s) = ${step_time}"
            echo "FPS = ${fps}"
            echo "E2ETrainingTime (s) = $((end_time - start_time))"
            echo "Global batch size = ${global_bs}"
        } | tee "${report_file}"
        echo "Sparse4D report: ${report_file}"
    fi

    # 评估由所有节点共同参与 rendezvous（与旧 train.sh 一致），仅 rank0 提取 mAP
    if (( perf == 0 )) && (( S4D_EVAL == 1 )); then
        local ckpt="${S4D_CHECKPOINT:-${work_dir}/latest.pth}"
        [[ "${ckpt}" = /* ]] || ckpt="$(pwd -P)/${ckpt}"
        [[ -f "${ckpt}" ]] || s4d_die "找不到用于评估的权重: ${ckpt}"
        local eval_log="${work_dir}/logs/${run_id}_eval.log"
        echo "Sparse4D evaluation log: ${eval_log}"
        local -a eval_args=("${S4D_ADAPTER}/migrate_to_ascend/test.py" "${config}" "${ckpt}" --eval bbox --launcher pytorch)
        (( ${#S4D_PATCH_ARGS[@]} )) && eval_args+=("${S4D_PATCH_ARGS[@]}")
        local eval_status=0
        "${TORCHRUN_BIN:-torchrun}" \
            --nproc_per_node="${S4D_NPU}" --nnodes="${nnodes}" --node_rank="${node_rank}" \
            --master_addr="${master_addr}" --master_port="${master_port}" \
            "${eval_args[@]}" > "${eval_log}" 2>&1 || eval_status=$?
        cat "${eval_log}" 2>/dev/null || true
        (( eval_status == 0 )) || s4d_die "Sparse4D 评估失败（status ${eval_status}），详见 ${eval_log}"
        if (( node_rank == 0 )); then
            map_score=$(awk '/mAP:/ { for (i = 1; i <= NF; i++) if ($i == "mAP:") value = $(i + 1) } END { print value }' "${eval_log}")
            [[ -n "${map_score}" ]] || s4d_die "评估未输出 mAP，详见 ${eval_log}"
            echo "mAP = ${map_score}" | tee -a "${report_file}"
        fi
    fi

    # 仓库统一格式收尾，仅 rank0 输出
    if (( node_rank == 0 )); then
        s4d_print_summary "${S4D_NPU}" "${step_time}" "${fps}" "$((end_time - start_time))" "${map_score}"
    fi
}

# 仓库统一格式的收尾输出（CI 的结果提取依赖这几行）
s4d_print_summary() { # npu step fps e2e map
    echo "number of gpus: $1"
    echo "Step time per iteration sec : ${2:-0}"
    echo "Final Performance images/sec : ${3:-0}"
    echo "E2E Training Duration sec : ${4:-0}"
    if [[ -n "${5:-}" ]]; then
        echo "Accuracy mAP: $5"
    fi
}
