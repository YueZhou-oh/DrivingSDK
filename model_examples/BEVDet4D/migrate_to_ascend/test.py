# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""BEVDet4D NPU evaluation entry that leaves the upstream source untouched."""
# pylint: disable=duplicate-code

from __future__ import annotations

import argparse
import os
import runpy
import sys

import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.environ.get("BEVDET4D_SOURCE_DIR", os.path.join(ROOT, "BEVDet"))

for path in (ROOT, SOURCE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from migrate_to_ascend.patch import configure_patcher  # noqa: E402
from mx_driving.patcher import default_patcher  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--no-bevdet4d-patch",
        action="store_true",
        help="disable every BEVDet4D/DrivingSDK runtime patch",
    )
    parser.add_argument(
        "--disable-patch",
        action="append",
        default=[],
        help="disable a named runtime patch; may be specified multiple times",
    )
    args, upstream_args = parser.parse_known_args()

    entry = os.path.join(SOURCE_DIR, "tools", "test.py")
    if not os.path.isfile(entry):
        raise FileNotFoundError(
            f"BEVDet source not found at {SOURCE_DIR}. Run install_BEVDet4D.sh first or set BEVDET4D_SOURCE_DIR."
        )

    import mmcv

    if not args.no_bevdet4d_patch:
        mmcv_version = mmcv.__version__
        mmcv.__version__ = "1.7.0"
        try:
            configure_patcher(
                default_patcher,
                fp16=args.fp16,
                disable_patches=args.disable_patch,
            )
            default_patcher.apply()
        finally:
            mmcv.__version__ = mmcv_version
    os.chdir(SOURCE_DIR)
    sys.argv = [entry] + [argument.replace("--local-rank", "--local_rank", 1) for argument in upstream_args]
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    main()
