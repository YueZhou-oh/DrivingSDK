#!/usr/bin/env bash

# ============================================================================
# BEVFusion installation script
# Usage:
#   bash install_BEVFusion.sh [a2|a5]
#   (910b/910c/a3/950 are accepted as aliases)
# ============================================================================

set -e

NPU_TYPE=${1:-${NPU_TYPE:-a2}}
case "${NPU_TYPE}" in
    a5|950) MODEL_PATCH=bevfusion_a5.patch ;;
    a2|910b|910c|a3) MODEL_PATCH=bevfusion.patch ;;
    *) echo "Error: Unsupported NPU_TYPE: ${NPU_TYPE}" >&2; exit 1 ;;
esac
echo "BEVFusion install target: NPU_TYPE=${NPU_TYPE} (model patch: ${MODEL_PATCH})"

MMCV_REPO=https://github.com/open-mmlab/mmcv.git
MMCV_COMMIT=a8073c74bf83d62ec36a103f835faa4837fb6585
MMDET3D_REPO=https://github.com/open-mmlab/mmdetection3d.git
MMDET3D_TAG=v1.2.0

# ----------------------------------------------------------------------------
# 1. mmcv (source build with NPU ops, unpatched)
# ----------------------------------------------------------------------------
if python -c "import mmcv" >/dev/null 2>&1 && [[ ! -d mmcv ]]; then
    echo "mmcv already installed, skipping..."
else
    echo "Installing mmcv from source..."
    if [[ ! -d mmcv ]]; then
        git clone "${MMCV_REPO}" mmcv
        git -C mmcv checkout "${MMCV_COMMIT}"
    fi
    (
        cd mmcv
        pip install -r requirements/runtime.txt
        pip install ninja
        pip install "setuptools<=78.1.1"
        MMCV_WITH_OPS=1 MAX_JOBS=8 FORCE_NPU=1 python setup.py build_ext
        MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py develop
    )
    echo "mmcv installed"
fi

# ----------------------------------------------------------------------------
# 2. mmdetection3d v1.2.0 (editable) + model-side git patch
# ----------------------------------------------------------------------------
if python -c "import mmdet3d" >/dev/null 2>&1 && [[ ! -d mmdetection3d ]]; then
    echo "mmdetection3d already installed, skipping..."
else
    echo "Installing mmdetection3d ${MMDET3D_TAG}..."
    if [[ ! -d mmdetection3d ]]; then
        git clone -b "${MMDET3D_TAG}" --depth 1 "${MMDET3D_REPO}" mmdetection3d
    fi
    (
        cd mmdetection3d
        if git apply --reverse --check "../${MODEL_PATCH}" >/dev/null 2>&1; then
            echo "Model patch ${MODEL_PATCH} already applied, skipping"
        else
            git apply "../${MODEL_PATCH}"
        fi
        pip install mmengine==0.10.7 mmdet==3.1.0 numpy==1.23.5 yapf
        pip install -e . --no-build-isolation numpy==1.23.5
    )
    echo "mmdetection3d installed"
fi

echo "========================================"
echo "BEVFusion installation summary"
echo "========================================"
echo "mmcv          : ${MMCV_COMMIT}"
echo "mmdetection3d : ${MMDET3D_TAG} + ${MODEL_PATCH}"
echo "Next: prepare nuScenes data and pretrained checkpoints (see README.md)"
