#!/usr/bin/env bash
# Sparse4D 环境变量入口（仓库统一布局：source test/env_npu.sh）
#
# 该文件需要被 source 才生效：
#   source test/env_npu.sh
# 实际内容转发到 migrate_to_ascend/env_npu.sh（与训练入口同源）。
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_adapter=""
for _cand in "${_here}/.." "${_here}/../.."; do
    if [[ -f "${_cand}/migrate_to_ascend/env_npu.sh" ]]; then
        _adapter="$(cd "${_cand}" && pwd)"
        break
    fi
done
if [[ -z "${_adapter}" ]]; then
    echo "[Sparse4D] 找不到 migrate_to_ascend/env_npu.sh，请在 Sparse4D 模型适配目录下 source" >&2
    return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
source "${_adapter}/migrate_to_ascend/env_npu.sh"
unset _cand _adapter _here
