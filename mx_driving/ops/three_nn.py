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


class ThreeNN(Function):
    @staticmethod
    def forward(ctx: Any, target: torch.Tensor, source: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # target is center_xyz
        target = target.contiguous()
        source = source.transpose(2, 1).contiguous()
        # strict to fp32
        dtype_ = source.dtype
        if dtype_ == torch.float16:
            target = target.float()
            source = source.float()

        dist2, idx = mx_driving._C.knn(source, target, 3, False)
        dist2 = torch.sqrt(dist2)
        if dtype_ == torch.float16:
            dist2 = dist2.half()
        return dist2, idx.int()


three_nn = ThreeNN.apply
