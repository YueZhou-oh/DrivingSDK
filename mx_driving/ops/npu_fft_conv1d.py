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
Modification date: 2024-06-04
Modification Description:
Modification 1. Add support for Ascend NPU
"""

from typing import Tuple

import torch
from torch.autograd import Function

import mx_driving._C


class FftConv1dFunction(Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        allow_hf32: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.allow_hf32 = allow_hf32
        return mx_driving._C.npu_fft_conv1d(x, weight, allow_hf32)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, None]:
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        # pylint: disable=unpacking-non-sequence, too-many-function-args
        grad_x, grad_weight = mx_driving._C.npu_fft_conv1d_grad(grad, x, weight, ctx.allow_hf32)
        return grad_x, grad_weight, None


def npu_fft_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    allow_hf32: bool = False,
) -> torch.Tensor:
    return FftConv1dFunction.apply(x, weight, allow_hf32)
