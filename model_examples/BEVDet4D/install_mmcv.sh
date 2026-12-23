#!/usr/bin/env bash

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MMCV_REPO=${MMCV_REPO:-https://github.com/open-mmlab/mmcv.git}
MMCV_TAG=${MMCV_TAG:-v1.7.0}
MMCV_DIR=${MMCV_DIR:-"${ROOT}/mmcv"}

if [[ ! -d "${MMCV_DIR}/.git" ]]; then
    mkdir -p "${MMCV_DIR}"
    git -C "${MMCV_DIR}" init
    git -C "${MMCV_DIR}" remote add origin "${MMCV_REPO}"
fi

git -C "${MMCV_DIR}" fetch --depth=1 origin "refs/tags/${MMCV_TAG}"
git -C "${MMCV_DIR}" checkout --detach FETCH_HEAD

if git -C "${MMCV_DIR}" apply --check "${ROOT}/mmcv.patch"; then
    git -C "${MMCV_DIR}" apply "${ROOT}/mmcv.patch"
elif ! git -C "${MMCV_DIR}" apply --reverse --check "${ROOT}/mmcv.patch"; then
    echo "mmcv.patch does not apply cleanly to ${MMCV_TAG}." >&2
    exit 1
fi

# PyTorch 2.7 headers require C++17. mmcv 1.7.0 hard-codes C++14.
python - "${MMCV_DIR}" <<'PY'
import pathlib
import sys

mmcv_dir = pathlib.Path(sys.argv[1])
setup_path = mmcv_dir / "setup.py"
source = setup_path.read_text(encoding="utf-8")
old = "extra_compile_args['cxx'] = ['-std=c++14']"
new = "extra_compile_args['cxx'] = ['-std=c++17']"
if old not in source and new not in source:
    raise RuntimeError(f"Cannot find the expected C++ standard setting in {setup_path}")
setup_path.write_text(source.replace(old, new), encoding="utf-8")

focal_path = mmcv_dir / "mmcv/ops/csrc/pytorch/npu/focal_loss_npu.cpp"
source = focal_path.read_text(encoding="utf-8")
replacements = {
    "at_npu::native::NPUNativeFunctions::npu_dtype_cast(target_y, at::kInt)": "target_y.to(at::kInt)",
    "at_npu::native::NPUNativeFunctions::npu_broadcast(weight,\n"
    "                                                                 input.sizes())": "weight.expand(input.sizes())",
    "at_npu::native::NPUNativeFunctions::one_hot(target, n_class)": "at::one_hot(target, n_class)",
}
for old, new in replacements.items():
    if old not in source and new not in source:
        raise RuntimeError(f"Cannot find the expected TorchNPU call in {focal_path}: {old}")
    source = source.replace(old, new)
focal_path.write_text(source, encoding="utf-8")
PY

pushd "${MMCV_DIR}" >/dev/null
MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py bdist_wheel
python -m pip install --force-reinstall --no-deps dist/mmcv_full-1.7.0-*.whl
popd >/dev/null

python - <<'PY'
import mmcv
from mmcv.device.npu import NPUDataParallel

assert mmcv.__version__ == "1.7.0"
print(f"mmcv {mmcv.__version__} is ready: {NPUDataParallel.__name__}")
PY
