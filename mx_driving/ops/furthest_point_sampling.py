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

import warnings

import numpy as np
import torch
from torch.autograd import Function

import mx_driving._C


class AdsFurthestPointSampling(Function):
    @staticmethod
    def forward(ctx, point_xyz, num_points):
        if torch.numel(point_xyz) == 0:
            raise Exception("Error! Input Tensor can not be a empty Tensor.\n")  # pylint: disable=broad-exception-raised

        if num_points == 0:
            raise Exception("Error! num_points can not zero.\n")  # pylint: disable=broad-exception-raised

        B, N = point_xyz.size()[:2]
        point_xyz = point_xyz.permute(0, 2, 1).contiguous()

        nearest_dtype = point_xyz.dtype
        if point_xyz.dtype == torch.bfloat16:
            nearest_dtype = torch.float32

        # The kernel only decreases nearest distances with Min, so each point starts at the distance sentinel.
        nearest_dist = torch.tensor(np.ones((B, N)) * 1e10, dtype=nearest_dtype, device="npu").contiguous()
        output = mx_driving._C.npu_furthest_point_sampling(point_xyz, nearest_dist, num_points)

        return output


def furthest_point_sampling(point_xyz, num_points):
    return AdsFurthestPointSampling.apply(point_xyz, num_points)


def npu_furthest_point_sampling(point_xyz, num_points):
    warnings.warn(
        "`npu_furthest_point_sampling` will be deprecated in future. Please use `furthest_point_sampling` instead.",
        DeprecationWarning,
    )
    return AdsFurthestPointSampling.apply(point_xyz, num_points)
