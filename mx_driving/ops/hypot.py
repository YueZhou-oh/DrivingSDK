# Copyright 2026 Huawei Technologies Co., Ltd.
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
Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
"""

import torch
from torch.autograd import Function

import mx_driving._C


class Hypot(Function):
    @staticmethod
    def forward(ctx, x, y):
        x_broadcasted, y_broadcasted = torch.broadcast_tensors(x, y)
        out = mx_driving._C.npu_hypot(x_broadcasted.contiguous(), y_broadcasted.contiguous())
        ctx.save_for_backward(x, y, out)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        x, y, out = ctx.saved_tensors
        x_broadcasted, y_broadcasted = torch.broadcast_tensors(x, y)
        x_grad, y_grad = mx_driving._C.npu_hypot_grad(
            x_broadcasted.contiguous(), y_broadcasted.contiguous(), out, out_grad
        )

        # reshape the broadcasted tensors to origin tensors and sum the grad
        for dim, size in enumerate(x.shape):
            if size == 1:
                x_grad = x_grad.sum(dim, keepdim=True)
        for dim, size in enumerate(y.shape):
            if size == 1:
                y_grad = y_grad.sum(dim, keepdim=True)

        return x_grad, y_grad


hypot = Hypot.apply
