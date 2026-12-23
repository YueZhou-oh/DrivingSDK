#!/usr/bin/env bash

set -e

export ASCEND_SLOG_PRINT_TO_STDOUT=${ASCEND_SLOG_PRINT_TO_STDOUT:-0}
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-3}
export ASCEND_GLOBAL_EVENT_ENABLE=${ASCEND_GLOBAL_EVENT_ENABLE:-0}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
export HCCL_WHITELIST_DISABLE=${HCCL_WHITELIST_DISABLE:-1}
export HCCL_ASYNC_ERROR_HANDLING=${HCCL_ASYNC_ERROR_HANDLING:-0}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-9000}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1200}
export HCCL_OP_BASE_FFTS_MODE_ENABLE=${HCCL_OP_BASE_FFTS_MODE_ENABLE:-TRUE}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-20000-21000}
export MASTER_PORT=${MASTER_PORT:-29501}
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export ACL_OP_INIT_MODE=${ACL_OP_INIT_MODE:-0}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}

# Select the Python environment supplied by the host image.  The official
# DrivingSDK images use /opt/conda, while source-built DevEnv instances may
# expose a standalone Python installation instead.
if [[ -n "${BEVDET4D_PYTHON:-}" ]]; then
    BEVDET4D_PYTHON_DIR=$(dirname "${BEVDET4D_PYTHON}")
elif [[ -x /opt/conda/envs/torch2.1/bin/python ]]; then
    BEVDET4D_PYTHON_DIR=/opt/conda/envs/torch2.1/bin
elif [[ -x /opt/conda/envs/torch2.7.1/bin/python ]]; then
    BEVDET4D_PYTHON_DIR=/opt/conda/envs/torch2.7.1/bin
elif [[ -x /usr/local/python3.12.13/bin/python ]]; then
    BEVDET4D_PYTHON_DIR=/usr/local/python3.12.13/bin
fi
if [[ -n "${BEVDET4D_PYTHON_DIR:-}" ]]; then
    export PATH="${BEVDET4D_PYTHON_DIR}:${PATH}"
fi
