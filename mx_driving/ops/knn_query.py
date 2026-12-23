"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

from typing import Optional

import torch
import torch_npu  # noqa: F401
from torch.autograd import Function

import mx_driving._C


class KnnQuery(Function):
    @staticmethod
    def forward(
        ctx,
        nsample: int,
        xyz: torch.Tensor,
        offset: torch.Tensor,
        new_xyz: Optional[torch.Tensor] = None,
        new_offset: Optional[torch.Tensor] = None,
    ):
        if new_xyz is None and new_offset is None:
            new_xyz = xyz
            new_offset = offset
        elif new_xyz is None or new_offset is None:
            raise ValueError("new_xyz and new_offset must be both None or both provided.")
        if not 0 < nsample <= 128:
            raise ValueError(f"nsample should be in range (0, 128], got {nsample}.")
        if not xyz.is_contiguous() or not new_xyz.is_contiguous():
            raise ValueError("xyz and new_xyz must be contiguous.")
        # Transpose to contiguous (3, n)/(3, m); the kernel copies each coord component as 1D.
        xyz_t = xyz.t().contiguous()
        new_xyz_t = new_xyz.t().contiguous()
        # Move offset/new_offset onto the xyz device and force int32.
        offset = offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
        new_offset = new_offset.to(device=xyz_t.device, dtype=torch.int32).contiguous()
        # _C.knn_query / kernel return squared distance dist2 (sentinel 1e10);
        # the Euclidean distance is finalized here by sqrt (sentinel becomes 1e5).
        idx, dist2 = mx_driving._C.knn_query(xyz_t, new_xyz_t, offset, new_offset, int(nsample))  # pylint: disable=unpacking-non-sequence
        return idx, torch.sqrt(dist2)


knn_query = KnnQuery.apply
