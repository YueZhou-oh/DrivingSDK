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
import torch_npu
from torch.autograd import Function
import mx_driving._C


class MaxPool2d(Function):
    @staticmethod
    def forward(ctx, x, kernel_size, stride, padding):
        y = mx_driving._C.npu_max_pool2d(x, kernel_size, stride, padding)
        return y


def npu_max_pool2d(x, kernel_size, stride, padding):
    DEVICE_NAME = torch_npu.npu.get_device_name(x.device.index)
    if "Ascend910" in DEVICE_NAME:
        return MaxPool2d.apply(x, kernel_size, stride, padding)
    elif "Ascend950" in DEVICE_NAME:
        return torch.nn.functional.max_pool2d(x, kernel_size, stride, padding)
    else:
        raise NotImplementedError("The npu_max_pool2d currently only supports Ascend910B, Ascend910C and Ascend950.")
