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


class ScatterMaxFunction(Function):
    @staticmethod
    def forward(ctx, updates, indices, out=None):
        func = mx_driving._C.scatter_max
        out, argmax = func(updates, indices, out)
        ctx.save_for_backward(argmax, updates)
        return out, argmax

    @staticmethod
    def backward(ctx, grad_output, grad_argmax):
        argmax, updates = ctx.saved_tensors

        device = argmax.device
        grad_updates_index0 = argmax.unsqueeze(-1)
        grad_updates_index1 = (
            torch.tile(torch.arange(0, argmax.shape[1]), argmax.shape[0:1:1])
            .reshape(argmax.shape)
            .unsqueeze(-1)
            .to(device)
        )
        grad_updates_indices = torch.concat((grad_updates_index0, grad_updates_index1), -1).to(device)
        grad_updates_indices_uss = (
            grad_updates_indices[..., 0] * grad_updates_indices.shape[1] + grad_updates_indices[..., 1]
        )
        num_segments = torch.tensor(updates.shape[0] * updates.shape[1]).to(device)

        grad = mx_driving._C.scatter_max_backward(grad_output, grad_updates_indices_uss, num_segments)

        return grad.reshape(updates.shape), None, None


scatter_max = ScatterMaxFunction.apply
