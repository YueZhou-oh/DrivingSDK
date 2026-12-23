# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Sparse4D training entry."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from migrate_to_ascend.bootstrap import run_entry  # noqa: E402


if __name__ == "__main__":
    run_entry("train.py", training=True)
