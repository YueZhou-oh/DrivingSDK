#!/usr/bin/env bash
# Sparse4D 8 卡精度入口（仓库统一布局：test/train_full_8p.sh）
#
# 用法：
#   bash test/train_full_8p.sh [--num-npu=N] [--batch-size=N] [--max-epochs=N]
#   bash test/train_full_8p.sh 8                # 兼容历史调用：裸数字表示卡数
#
# 默认：8 卡、每卡 batch 6、100 个 epoch，训练结束后自动评估并输出 mAP
# 训练逻辑仍在 migrate_to_ascend/（runtime Patcher），本脚本只做入口与指标统计。
set -uo pipefail

_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
s4d_usage() {
    cat <<'EOF'
usage: bash test/train_full_8p.sh [--num-npu=N] [--batch-size=N] [--max-epochs=N]
       [--workers-per-gpu=N] [--config=PATH] [--work-dir=PATH] [--no-eval]
  默认 --num-npu=8 --batch-size=6 --max-epochs=100；裸数字参数视为 --num-npu
EOF
}

# shellcheck disable=SC1091
source "${_here}/_common.sh"

# 默认值：命令行 > SPARSE4D_* 环境变量 > 脚本内置默认
S4D_NPU="${SPARSE4D_NUM_NPU:-}"   # 未指定时使用当前可见 NPU 数
S4D_BS="${SPARSE4D_BATCH_SIZE:-}"   # 默认沿用模型配置（标准配置为 6）
S4D_EPOCHS="${SPARSE4D_MAX_EPOCHS:-}"   # 默认沿用模型配置（标准配置为 100）
S4D_WORKERS="${SPARSE4D_WORKERS_PER_GPU:-}"
S4D_CONFIG="${SPARSE4D_CONFIG:-projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704.py}"
S4D_WORK_DIR="${SPARSE4D_WORK_DIR:-${_here}/../output/sparse4d}"
S4D_CHECKPOINT=""
S4D_PERF=0
S4D_EVAL=1

s4d_resolve_adapter || exit 1
s4d_parse_args "$@"
s4d_main full
