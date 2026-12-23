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

from typing import Any, Tuple

import torch
from torch.autograd import Function

import mx_driving._C


class ThreeInterpolateFunction(Function):
    @staticmethod
    def forward(ctx: Any, features: torch.Tensor, indices: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        b, c, m = features.size()
        n = indices.size(1)
        ctx.three_interpolate_for_backward = (indices, weight, m)

        func = mx_driving._C.npu_three_interpolate
        out = func(b, c, m, n, features, indices, weight)

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, n = grad_out.size()
        idx, weight, m = ctx.three_interpolate_for_backward

        grad_out_dtype = grad_out.dtype
        grad_out_data = grad_out.data.contiguous().to(torch.float)
        weight = weight.to(torch.float)

        grad_features = mx_driving._C.npu_three_interpolate_backward(b, c, n, m, grad_out_data, idx, weight)

        if grad_out_dtype == torch.half:
            grad_features = grad_features.to(torch.half)

        return grad_features, None, None


three_interpolate = ThreeInterpolateFunction.apply
