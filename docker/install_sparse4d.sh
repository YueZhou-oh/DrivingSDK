#!/bin/bash

# ============================================================================
# Sparse4D Installation Script for Docker
# ============================================================================
# This script installs Sparse4D and its dependencies in a Python environment
#
# Usage:
#   bash install_sparse4d.sh [910b|a3|950]
#   INSTALL_TCMALLOC=1 bash install_sparse4d.sh 950  # Optional memory library
#
# Prerequisites:
#   - Python environment with PyTorch 2.7.1
#   - Driving SDK already installed
# ============================================================================

set -e

NPU_TYPE=${1:-${NPU_TYPE:-910b}}
case "$NPU_TYPE" in
    950) REQUIREMENTS=requirements_pytorch2.7.1_a5.txt
         MMCV_PATCH=mmcv_a5.patch ;;
    910b|a3) REQUIREMENTS=requirements_pytorch2.7.1.txt
             MMCV_PATCH=mmcv.patch ;;
    *) echo "Error: Unsupported NPU_TYPE: $NPU_TYPE" >&2; exit 1 ;;
esac

echo "Sparse4D target: NPU_TYPE=$NPU_TYPE, requirements=$REQUIREMENTS, mmcv_patch=$MMCV_PATCH"

echo "========================================"
echo "Sparse4D Installation"
echo "========================================"
echo ""

# Create workspace directory for Sparse4D
WORK_DIR=/workspace/sparse4d
mkdir -p $WORK_DIR
cd $WORK_DIR

# Copy Sparse4D installation files from model_examples
echo "1. Copying Sparse4D installation files..."
SPARSE4D_SRC="/tmp/Sparse4D"
if [ -d "$SPARSE4D_SRC" ]; then
    cp -r $SPARSE4D_SRC/* $WORK_DIR/
    echo "✓ Files copied from $SPARSE4D_SRC"
else
    echo "Error: Sparse4D directory not found at $SPARSE4D_SRC"
    echo "Please ensure Driving SDK source code is copied to /workspace/DrivingSDK"
    exit 1
fi

# Install basic dependencies
echo ""
echo "2. Installing basic dependencies..."
pip install -r "$REQUIREMENTS"
echo "✓ Basic dependencies installed"

# Install mmcv
echo ""
echo "3. Installing mmcv..."
if [ ! -d "mmcv" ]; then
    git clone -b 1.x https://gitcode.com/open-mmlab/mmcv.git
    cp "$MMCV_PATCH" mmcv
    cd mmcv
    git apply "$MMCV_PATCH"
    MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py install
    cd ..
    echo "✓ mmcv installed"
else
    echo "mmcv already exists, skipping..."
fi

# Install mmdetection
echo ""
echo "4. Installing mmdetection..."
if [ ! -d "mmdetection" ]; then
    echo "mmdet开始安装"
    git clone -b v2.28.2 https://gitcode.com/open-mmlab/mmdetection.git
    cp mmdet.patch mmdetection
    cd mmdetection
    git apply mmdet.patch
    pip install -e . --no-build-isolation
    cd ..
    echo "✓ mmdetection installed"
else
    echo "mmdetection already exists, skipping..."
fi

# Install Sparse4D
echo ""
echo "5. Installing Sparse4D..."
if [ ! -d "Sparse4D" ]; then
    git clone https://gitcode.com/HorizonRobotics/Sparse4D.git
fi
if [ ! -d "Sparse4D/.git" ] || [ -n "$(git -C Sparse4D status --porcelain --untracked-files=no)" ]; then
    echo "Sparse4D is not a clean Git checkout; refusing to overwrite it" >&2
    exit 1
fi
SPARSE4D_COMMIT=c41df4bbf7bc82490f11ff55173abfcb3fb91425
# Existing or shallow checkouts may not contain the pinned model revision.
if ! git -C Sparse4D cat-file -e "${SPARSE4D_COMMIT}^{commit}" 2>/dev/null; then
    git -C Sparse4D fetch origin "${SPARSE4D_COMMIT}"
fi
git -C Sparse4D checkout --detach "${SPARSE4D_COMMIT}"

# Compatibility entry points: CI and the docs still call Sparse4D/test/*.sh
if [ ! -d test ]; then
    echo "ERROR: test/ not found; cannot install training entry scripts" >&2
    exit 1
fi
cp -rf test Sparse4D/

echo "✓ Clean upstream Sparse4D installed; entry point is test/train_*_8p.sh"
echo "  (NPU adaptation lives in migrate_to_ascend/)"

# Match the final NumPy version in model_examples/Sparse4D/install_Sparse4D.sh.
pip install numpy==1.26.4

# The README documents tcmalloc as optional. Build it only when requested.
if [ "${INSTALL_TCMALLOC:-0}" = "1" ]; then
    cd "$WORK_DIR"
    if grep -q 'openEuler' /etc/os-release; then
        yum install -y autoconf automake libtool
    else
        apt-get update
        apt-get install -y autoconf automake libtool
        git clone https://gitcode.com/libunwind/libunwind.git
        cd libunwind
        autoreconf -i
        ./configure --prefix=/usr/local
        make -j8
        make install
        cd ..
    fi
    git clone -b gperftools-2.16 https://gitcode.com/gperftools/gperftools.git
    cd gperftools
    autoreconf -i
    ./configure --prefix=/usr/local/lib --with-tcmalloc-pagesize=64
    make -j8
    make install
    echo '/usr/local/lib/lib/' >> /etc/ld.so.conf
    ldconfig
    cd "$WORK_DIR"
    echo 'To use tcmalloc for training, export LD_PRELOAD=/usr/local/lib/lib/libtcmalloc.so.4'
fi

echo ""
echo "========================================"
echo "Sparse4D Installation Summary"
echo "========================================"
echo "Installation directory: $WORK_DIR"
echo "Installed components:"
echo "  - mmcv (with NPU support)"
echo "  - mmdetection"
echo "========================================"
