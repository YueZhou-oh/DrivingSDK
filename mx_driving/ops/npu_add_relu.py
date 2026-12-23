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

import torch
import torch.nn.functional as F
from torch.autograd import Function

import mx_driving._C


class AddReluFunction(Function):
    @staticmethod
    def forward(ctx, x, y):
        if x.numel() >= 2000000:
            x = mx_driving._C.npu_add_relu(x, y)
        else:
            x = F.relu(x + y)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        result = torch.ops.aten.threshold_backward(grad_output, x, threshold=0)
        return result, result


npu_add_relu = AddReluFunction.apply
