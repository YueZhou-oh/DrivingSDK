#!/usr/bin/env bash

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BEVDET_REPO=${BEVDET_REPO:-https://github.com/HuangJunJie2017/BEVDet.git}
BEVDET_COMMIT=${BEVDET_COMMIT:-58c2587a8f89a1927926f0bdb6cde2917c91a9a5}
SOURCE_DIR=${BEVDET4D_SOURCE_DIR:-"${ROOT}/BEVDet"}

if [[ "${BEVDET4D_SKIP_DEPENDENCIES:-0}" != "1" ]]; then
    TORCH_VERSION=$(python -c 'import torch; print(torch.__version__.split("+")[0])')
    case "${TORCH_VERSION}" in
        2.1.*)
            REQUIREMENTS_FILE="${ROOT}/requirements.txt"
            ;;
        2.7.*)
            REQUIREMENTS_FILE="${ROOT}/requirements_pytorch2.7.1.txt"
            ;;
        *)
            echo "Unsupported PyTorch version ${TORCH_VERSION}; use 2.1.x or 2.7.x." >&2
            exit 2
            ;;
    esac
    python -m pip install -r "${REQUIREMENTS_FILE}"
    # lyft_dataset_sdk pulls the GUI OpenCV wheel, which requires libGL even
    # though BEVDet only needs the headless API.
    python -m pip uninstall -y opencv-python || true
    python -m pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
    bash "${ROOT}/install_mmcv.sh"
fi

if [[ ! -d "${SOURCE_DIR}/.git" ]]; then
    mkdir -p "${SOURCE_DIR}"
    git -C "${SOURCE_DIR}" init
    git -C "${SOURCE_DIR}" remote add origin "${BEVDET_REPO}"
fi

# Never overwrite a user's local model changes.  The runtime patcher is only
# valid against the pinned upstream revision and must leave that checkout
# clean before and after training.
if [[ -n "$(git -C "${SOURCE_DIR}" status --porcelain)" ]]; then
    echo "BEVDet source must be clean before checkout; found local modifications:" >&2
    git -C "${SOURCE_DIR}" status --short >&2
    exit 1
fi

git -C "${SOURCE_DIR}" fetch --depth=1 origin "${BEVDET_COMMIT}"
git -C "${SOURCE_DIR}" checkout --detach FETCH_HEAD

if [[ -n "$(git -C "${SOURCE_DIR}" status --porcelain)" ]]; then
    echo "BEVDet source must remain clean; found local modifications:" >&2
    git -C "${SOURCE_DIR}" status --short >&2
    exit 1
fi

if [[ "${BEVDET4D_SKIP_DEPENDENCIES:-0}" != "1" ]]; then
    python - <<'PY'
import importlib

modules = (
    "mmcv",
    "mmdet",
    "mmseg",
    "nuscenes",
    "cv2",
)
for name in modules:
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "imported")
    print(f"dependency check: {name} {version}")
print("BEVDet4D dependency self-check passed.")
PY
else
    echo "Dependency installation and self-check were skipped (BEVDET4D_SKIP_DEPENDENCIES=1)."
fi

echo "BEVDet is ready at ${SOURCE_DIR} (${BEVDET_COMMIT})."
echo "The BEVDet source is unmodified; model adaptations are registered by migrate_to_ascend at runtime."
