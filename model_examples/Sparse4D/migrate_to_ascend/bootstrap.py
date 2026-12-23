# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared bootstrap for Sparse4D training and evaluation."""

from __future__ import annotations

import argparse
import os
import runpy
import sys

import torch
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.environ.get("SPARSE4D_SOURCE_DIR", os.path.join(ROOT, "Sparse4D"))
for path in (ROOT, SOURCE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from migrate_to_ascend.patch import configure_patcher  # noqa: E402
from mx_driving.patcher import default_patcher  # noqa: E402


def run_entry(entry_name: str, *, training: bool = False) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    if training:
        parser.add_argument("--performance", action="store_true")
    parser.add_argument("--no-sparse4d-patch", action="store_true")
    parser.add_argument("--no-legacy-optimizations", action="store_true")
    parser.add_argument("--disable-patch", action="append", default=[])
    args, upstream_args = parser.parse_known_args()
    performance = training and args.performance
    entry = os.path.join(SOURCE_DIR, "tools", entry_name)
    if not os.path.isfile(entry):
        raise FileNotFoundError(
            f"Sparse4D source not found at {SOURCE_DIR}. Set SPARSE4D_SOURCE_DIR or run install_Sparse4D.sh."
        )

    # torchrun may initialize multiprocessing before the clean upstream entry
    # calls set_start_method("fork"). Keep that upstream call harmless without
    # editing the checked-out model source.
    set_start_method = torch.multiprocessing.set_start_method

    def _safe_set_start_method(method, force=False):
        try:
            set_start_method(method, force=force)
        except RuntimeError as exc:
            if "context has already been set" not in str(exc):
                raise

    torch.multiprocessing.set_start_method = _safe_set_start_method
    # Match the NPU runtime setup used by the upstream Ascend entry while
    # keeping it outside the checked-out model source.
    torch.npu.set_compile_mode(jit_compile=False)
    if performance and args.no_sparse4d_patch:
        parser.error("--performance requires the runtime Patcher for early stopping")
    if not args.no_sparse4d_patch:
        disabled = args.disable_patch + (["*"] if args.no_legacy_optimizations else [])
        configure_patcher(default_patcher, performance=performance, disabled_patches=disabled)
        default_patcher.apply()
    os.chdir(SOURCE_DIR)
    sys.argv = [entry] + [arg.replace("--local-rank", "--local_rank", 1) for arg in upstream_args]
    runpy.run_path(entry, run_name="__main__")
