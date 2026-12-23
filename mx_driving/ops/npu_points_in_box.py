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

from torch.autograd import Function

import mx_driving._C


class PointsInBoxFunction(Function):
    @staticmethod
    def forward(ctx, boxes, pts):
        result = mx_driving._C.npu_points_in_box(boxes, pts)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return None


points_in_box = PointsInBoxFunction.apply


def npu_points_in_box(boxes, pt):
    warnings.warn(
        "`npu_points_in_box` will be deprecated in future. Please use `points_in_box` instead.",
        DeprecationWarning,
    )
    return PointsInBoxFunction.apply(boxes, pt)
