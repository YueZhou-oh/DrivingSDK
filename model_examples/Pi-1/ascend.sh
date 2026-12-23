#!/usr/bin/env bash
set -euo pipefail
# Run from any directory. Keep paths relative to the caller.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode=${1:-smoke}
if (( $# )); then shift; fi
ranks=${NPROC_PER_NODE:-1}
python - "$ranks" <<'PY'
import sys
import torch
import torch_npu
if not torch.npu.is_available() or not 1 <= int(sys.argv[1]) <= torch.npu.device_count():
    raise SystemExit("Check CANN, torch_npu and the requested number of visible dies")
print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
PY
exec python -m torch.distributed.run --standalone --nproc_per_node="$ranks" \
    "$here/run.py" "$mode" --device npu --bf16 "$@"
