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

from torch.autograd import Function

import mx_driving._C


class RoipointPool3dFunction(Function):
    @staticmethod
    def forward(ctx, num_sampled_points, points, point_features, boxes3d):
        if num_sampled_points <= 0:
            raise Exception("Input num_sampled_points be more than 0")  # pylint: disable=broad-exception-raised
        if (points.size(0) != point_features.size(0)) or (points.size(0) != boxes3d.size(0)):
            raise Exception("Input points/point_features/boxes3d shape should be (B, x, x)")  # pylint: disable=broad-exception-raised
        if (len(points.shape) != 3) or (points.size(2) != 3):
            raise Exception("Input points shape should be (B, N, 3)")  # pylint: disable=broad-exception-raised
        if (len(point_features.shape) != 3) or (points.size(1) != point_features.size(1)):
            raise Exception("Input point_features shape should be (B, N, C)")  # pylint: disable=broad-exception-raised
        if (len(boxes3d.shape) != 3) or (boxes3d.size(2) != 7):
            raise Exception("Input boxes3d shape should be (B, M, 7)")  # pylint: disable=broad-exception-raised
        if (points.dtype != point_features.dtype) or (points.dtype != boxes3d.dtype):
            raise Exception("Input points/point_features/boxes3d dtype should be the same.")  # pylint: disable=broad-exception-raised
        if (points.device.type != "npu") or (point_features.device.type != "npu") or (boxes3d.device.type != "npu"):
            raise ValueError("The device is not npu!")
        # points: (B, N, 3) 输入点
        # point_features: (B, N, C) 输入点特征
        # boxes3d: (B, M, 7) 边界框
        # pooled_features: (B, M, num, 3+C) 特征汇聚
        # pooled_empty_flag: (B, M) 空标志
        # float精度1/2^((126-23)/2)=3e-16 ~~ 2^127/2=1.7e34
        # half精度1/2^30=1e-9 ~~ 2^31/2=1e9
        batch_size = points.size(0)  # noqa: F841
        boxes_num = boxes3d.size(1)  # noqa: F841
        feature_len = point_features.size(2)  # noqa: F841
        pooled_features, pooled_empty_flag = mx_driving._C.npu_roipoint_pool3d_forward(
            num_sampled_points, points, point_features, boxes3d
        )
        return pooled_features, pooled_empty_flag


roipoint_pool3d = RoipointPool3dFunction.apply
