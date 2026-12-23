# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""BEVDet4D NPU training entry that leaves the upstream source untouched."""

from __future__ import annotations

import argparse
import os
import random
import runpy
import sys

import numpy as np
import torch
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.environ.get("BEVDET4D_SOURCE_DIR", os.path.join(ROOT, "BEVDet"))

for path in (ROOT, SOURCE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from migrate_to_ascend.patch import configure_patcher  # noqa: E402
from mx_driving.patcher import default_patcher  # noqa: E402


def _normalize_local_rank_args(arguments):
    return [argument.replace("--local-rank", "--local_rank", 1) for argument in arguments]


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--performance", action="store_true")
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

    if not os.path.isfile(os.path.join(SOURCE_DIR, "tools", "train.py")):
        raise FileNotFoundError(
            f"BEVDet source not found at {SOURCE_DIR}. Run install_BEVDet4D.sh first or set BEVDET4D_SOURCE_DIR."
        )

    seed = int(os.environ.get("BEVDET4D_SEED", "1234"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # The model's mmdet3d package rejects mmcv 1.7.2 even though the APIs it
    # uses are compatible.  The one-click installer pins mmcv 1.7.0; retain a
    # narrow import-time shim for pre-existing 1.7.2 environments.
    import mmcv

    if not args.no_bevdet4d_patch:
        mmcv_version = mmcv.__version__
        mmcv.__version__ = "1.7.0"
        try:
            configure_patcher(
                default_patcher,
                performance=args.performance,
                fp16=args.fp16,
                disable_patches=args.disable_patch,
            )
            default_patcher.apply()
        finally:
            mmcv.__version__ = mmcv_version

    entry = os.path.join(SOURCE_DIR, "tools", "train.py")
    os.chdir(SOURCE_DIR)
    sys.argv = [entry] + _normalize_local_rank_args(upstream_args)
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    main()
