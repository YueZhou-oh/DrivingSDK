#!/usr/bin/env bash

# Activate the intended Python and CANN environments before running train.sh.

# Disable HCCL whitelist checks for the migration runtime.
export HCCL_WHITELIST_DISABLE=${HCCL_WHITELIST_DISABLE:-1}
# Reserve the HCCL socket port range for distributed runs.
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-20000-21000}
# Rendezvous port used by torchrun.
export MASTER_PORT=${MASTER_PORT:-29501}
# Enable the Ascend task queue.
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
# Set the global Ascend runtime log level.
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-3}
# Match the runtime settings used by the former invasive training scripts.
# Keep each setting overridable so the same entry can be used on other hosts.
# Control whether Ascend slog is printed to stdout.
export ASCEND_SLOG_PRINT_TO_STDOUT=${ASCEND_SLOG_PRINT_TO_STDOUT:-0}
# Control global Ascend event collection.
export ASCEND_GLOBAL_EVENT_ENABLE=${ASCEND_GLOBAL_EVENT_ENABLE:-0}
# Enable PTCOPY optimization.
export PTCOPY_ENABLE=${PTCOPY_ENABLE:-1}
# Enable combined operator execution.
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
# Select dynamic operator fusion candidates.
export DYNAMIC_OP=${DYNAMIC_OP:-ADD#MUL}
# Configure CPU affinity for worker processes.
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
# Bound the ACLNN compilation/cache entries.
export ACLNN_CACHE_LIMIT=${ACLNN_CACHE_LIMIT:-100000}
# Enable the HCCL FFTS execution mode.
export HCCL_OP_BASE_FFTS_MODE_ENABLE=${HCCL_OP_BASE_FFTS_MODE_ENABLE:-TRUE}
# Enable memory reuse across streams.
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
# Set OpenMP worker threads.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
# Set MKL worker threads.
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
# Point runtime patches to the clean upstream Sparse4D checkout.
export SPARSE4D_SOURCE_DIR=${SPARSE4D_SOURCE_DIR:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/Sparse4D"}
