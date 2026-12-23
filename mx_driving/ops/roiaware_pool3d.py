# Copyright 2026 Huawei Technologies Co., Ltd.
#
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
Modification date: 2024-10-16
Modification Description:
Modification 1. Add support for Ascend NPU
"""
# pylint: disable=unknown-option-value,broad-exception-raised

from typing import Any, Union

import torch
from torch.autograd import Function

import mx_driving._C


def is_tuple_of(input_tuple, expected_type=int):
    for item in input_tuple:
        if not isinstance(item, expected_type):
            return False
    return True


def parse_out_size(out_size):
    if isinstance(out_size, int):
        if out_size == 0:
            raise Exception("Error! out_size can not be 0.\n")  # pylint: disable=broad-exception-raised
        return out_size, out_size, out_size
    if len(out_size) == 3 and is_tuple_of(out_size, int):
        if any(size == 0 for size in out_size):
            raise Exception("Error! out_size can not be 0.\n")  # pylint: disable=broad-exception-raised
        return out_size
    raise Exception("outsize attr Error!\n")  # pylint: disable=broad-exception-raised


def allocate_forward_outputs(rois, pts_feature, out_size, max_pts_per_voxel):
    if max_pts_per_voxel == 0:
        raise Exception("Error! max_pts_per_voxel can not be 0.\n")  # pylint: disable=broad-exception-raised

    out_x, out_y, out_z = parse_out_size(out_size)
    num_rois = rois.shape[0]
    num_channels = pts_feature.shape[-1]

    pooled_features = pts_feature.new_zeros((num_rois, out_x, out_y, out_z, num_channels))
    argmax = pts_feature.new_zeros((num_rois, out_x, out_y, out_z, num_channels), dtype=torch.int32)
    pts_idx_of_voxels = pts_feature.new_zeros((num_rois, out_x, out_y, out_z, max_pts_per_voxel), dtype=torch.int32)
    return pooled_features, argmax, pts_idx_of_voxels


class RoIAwarePool3dFunction(Function):
    @staticmethod
    # pylint: disable=too-many-arguments
    def forward(
        ctx: Any,
        rois: torch.Tensor,
        pts: torch.Tensor,
        pts_feature: torch.Tensor,
        out_size: Union[int, tuple],
        max_pts_per_voxel: int,
        mode: int,
    ):
        num_pts = pts.shape[0]
        pooled_features, argmax, pts_idx_of_voxels = allocate_forward_outputs(
            rois, pts_feature, out_size, max_pts_per_voxel
        )

        mx_driving._C.npu_roiaware_pool3d_forward(
            rois, pts, pts_feature, argmax, pts_idx_of_voxels, pooled_features, mode
        )

        ctx.roiaware_pool3d_for_backward = (pts_idx_of_voxels, argmax, mode, num_pts)
        return pooled_features

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        if torch.numel(grad_out) == 0:
            raise Exception("Error! Input Tensor can not be a empty Tensor.\n")  # pylint: disable=broad-exception-raised

        pts_idx_of_voxels, argmax, mode, num_pts = ctx.roiaware_pool3d_for_backward
        grad_in = mx_driving._C.roiaware_pool3d_grad(pts_idx_of_voxels, argmax, grad_out.contiguous(), num_pts, mode)
        return None, None, grad_in, None, None, None


roiaware_pool3d = RoIAwarePool3dFunction.apply
