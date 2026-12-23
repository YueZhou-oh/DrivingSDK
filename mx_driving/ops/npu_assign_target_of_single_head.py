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
Modification date: 2025-03-04
Modification Description:
Modification 1. Add support for Ascend NPU
"""

from torch.autograd import Function

import mx_driving._C


class AssignTargetOfSingleHead(Function):
    @staticmethod
    def forward(
        ctx,
        boxes,
        cur_class_id,
        num_classes,
        out_size_factor,
        gaussian_overlap,
        min_radius,
        voxel_size,
        pc_range,
        feature_map_size,
        norm_bbox=True,
        with_velocity=True,
        flip_angle=False,
        max_objs=500,
    ):
        output = mx_driving._C.npu_assign_target_of_single_head(
            boxes,
            cur_class_id,
            num_classes,
            out_size_factor,
            gaussian_overlap,
            min_radius,
            voxel_size,
            pc_range,
            feature_map_size,
            norm_bbox,
            with_velocity,
            flip_angle,
            max_objs,
        )
        return output


# pylint: disable=too-many-arguments
def npu_assign_target_of_single_head(
    boxes,
    cur_class_id,
    num_classes,
    out_size_factor,
    gaussian_overlap,
    min_radius,
    voxel_size,
    pc_range,
    feature_map_size,
    norm_bbox=True,
    with_velocity=True,
    flip_angle=False,
    max_objs=500,
):
    return AssignTargetOfSingleHead.apply(
        boxes,
        cur_class_id,
        num_classes,
        out_size_factor,
        gaussian_overlap,
        min_radius,
        voxel_size,
        pc_range,
        feature_map_size,
        norm_bbox,
        with_velocity,
        flip_angle,
        max_objs,
    )
