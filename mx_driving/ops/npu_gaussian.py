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
Modification date: 2024-10-06
Modification Description:
Modification 1. Add support for Ascend NPU
"""

import torch
from torch.autograd import Function

import mx_driving._C


class GaussianFunction(Function):
    @staticmethod
    def forward(
        ctx,
        boxes: torch.Tensor,
        out_size_factor,
        gaussian_overlap,
        min_radius,
        voxel_size_x,
        voxel_size_y,
        pc_range_x,
        pc_range_y,
        feature_map_size_x,
        feature_map_size_y,
        norm_bbox=True,
        with_velocity=True,
        flip_angle=False,
        max_objs=500,
    ):
        if torch.numel(boxes) == 0:
            raise Exception("Error! Input Tensor can not be an empty Tensor.\n")  # pylint: disable=broad-exception-raised
        result = mx_driving._C.npu_gaussian(
            boxes,
            out_size_factor,
            gaussian_overlap,
            min_radius,
            voxel_size_x,
            voxel_size_y,
            pc_range_x,
            pc_range_y,
            feature_map_size_x,
            feature_map_size_y,
            norm_bbox,
            with_velocity,
            flip_angle,
            max_objs,
        )
        return result


npu_gaussian = GaussianFunction.apply
