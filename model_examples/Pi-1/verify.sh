#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
case "${1:-cpu}" in
    cpu)
        python -c 'from diffusers import AutoencoderKLWan'
        python -m pytest -q -s test_policy.py
        python run.py smoke --bf16 --save "$tmp/smoke.pt"
        python run.py eval --bf16 --tokens 3 --load "$tmp/smoke.pt"
        ;;
    npu)
        NPROC_PER_NODE=1 bash ascend.sh smoke --save "$tmp/smoke.pt"
        NPROC_PER_NODE=1 bash ascend.sh eval --tokens 3 --load "$tmp/smoke.pt"
        if (( ${NPROC_PER_NODE:-1} > 1 )); then
            bash ascend.sh smoke
        fi
        ;;
    *) echo "usage: bash verify.sh [cpu|npu]" >&2; exit 2 ;;
esac
