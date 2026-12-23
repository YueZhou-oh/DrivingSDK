# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) OpenMMLab. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Modification by: Huawei Developers
Modification date: 2024-06-04
Modification Description:
Modification 1. Add support for Ascend NPU
"""

from typing import Any, Optional, Tuple
import warnings

import torch
from torch.autograd import Function

import mx_driving._C


class DynamicScatterFunction(Function):
    @staticmethod
    # 'pylint: disable=too-many-arguments
    def forward(
        ctx: Any, feats: torch.Tensor, coors: torch.Tensor, reduce_type: str = "max"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if torch.numel(feats) == 0 or torch.numel(coors) == 0:
            raise Exception("Error! Input Tensor cannot be an empty tensor.\n")  # pylint: disable=broad-exception-raised

        if reduce_type not in ("max", "sum", "mean"):
            raise ValueError("reduce_type should be 'max', 'sum' or 'mean', but now is %s." % reduce_type)

        voxel_idx = mx_driving._C.point_to_voxel(coors, [], [], "XYZ")
        # Keep voxel boundaries and point order paired; both passes index voxels in this order.
        num_voxels, uniqued_voxel_idx, prefix_sum_point_per_voxel, argsort_coor, _ = mx_driving._C.unique_voxel(
            voxel_idx
        )
        voxel_coors = mx_driving._C.voxel_to_point(uniqued_voxel_idx, [], [], "XYZ")
        voxel_feats, compare_mask = mx_driving._C.npu_dynamic_scatter(
            feats, coors, prefix_sum_point_per_voxel, argsort_coor, num_voxels, reduce_type
        )

        ctx.reduce_type = reduce_type
        ctx.feats_shape = feats.shape
        ctx.save_for_backward(prefix_sum_point_per_voxel, argsort_coor, compare_mask)
        ctx.mark_non_differentiable(voxel_coors)
        return voxel_feats, voxel_coors

    @staticmethod
    # 'pylint: disable=too-many-arguments
    def backward(ctx: Any, grad_voxel_feats: torch.Tensor, grad_voxel_coors: Optional[torch.Tensor] = None) -> tuple:
        if torch.numel(grad_voxel_feats) == 0 or torch.numel(grad_voxel_coors) == 0:
            raise Exception("Error! Input Tensor cannot be an empty tensor.\n")  # pylint: disable=broad-exception-raised

        (prefix_sum_point_per_voxel, argsort_coor, compare_mask) = ctx.saved_tensors
        grad_point_feats = torch.zeros(ctx.feats_shape, dtype=grad_voxel_feats.dtype, device=grad_voxel_feats.device)
        mx_driving._C.npu_dynamic_scatter_grad(
            grad_point_feats,
            grad_voxel_feats.contiguous(),
            prefix_sum_point_per_voxel,
            argsort_coor,
            compare_mask,
            ctx.reduce_type,
        )
        return grad_point_feats, None, None


dynamic_scatter = DynamicScatterFunction.apply


def npu_dynamic_scatter(feats, coors, reduce_type='max'):
    warnings.warn(
        "`npu_dynamic_scatter` will be deprecated in future. Please use `dynamic_scatter` instead.",
        DeprecationWarning,
    )
    return DynamicScatterFunction.apply(feats, coors, reduce_type)
