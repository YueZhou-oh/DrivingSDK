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

import torch
from torch.autograd import Function

import mx_driving._C


class FusedBiasLeakyReLU(Function):
    @staticmethod
    def forward(ctx, x, bias, negative_slope=0.2, scale=2**0.5):
        # The kernel is flat elementwise and cannot broadcast channels, so materialize bias in x's layout.
        bias = torch.broadcast_to(
            bias.to(x.dtype).reshape([-1 if i == 1 else 1 for i in range(x.ndim)]), x.shape
        ).contiguous()
        out = mx_driving._C.fused_bias_leaky_relu(x, bias, negative_slope, scale)
        return out


npu_fused_bias_leaky_relu = FusedBiasLeakyReLU.apply
