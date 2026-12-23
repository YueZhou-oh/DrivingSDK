#!/bin/bash

# ============================================================================
# BEVFusion Installation Script for Docker (thin wrapper)
# ============================================================================
# The model installation lives in model_examples/BEVFusion/install_BEVFusion.sh
# (hybrid: model-side git patch + runtime patcher).  This wrapper keeps the
# historical docker entrypoint working: the Dockerfiles copy the model
# directory to /tmp/BEVFusion and call this script with an optional NPU type.
#
# Usage:
#   bash install_bevfusion.sh [a2|a5]
#   (910b/910c/a3/950 are accepted as aliases)
# ============================================================================

set -e

MODEL_DIR=${BEVFUSION_MODEL_DIR:-/tmp/BEVFusion}

if [[ ! -f "${MODEL_DIR}/install_BEVFusion.sh" ]]; then
    echo "Error: ${MODEL_DIR}/install_BEVFusion.sh not found." >&2
    exit 1
fi

cd "${MODEL_DIR}"
bash install_BEVFusion.sh "$@"
