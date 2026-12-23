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

import torch
import mx_driving._C


def npu_fake_tensor_quant(
    inputs: torch.Tensor, amax: torch.Tensor, num_bits: int = 8, is_unsigned: bool = False, narrow_range: bool = True
) -> torch.Tensor:
    return mx_driving._C.npu_fake_tensor_quant(inputs, amax, num_bits, is_unsigned, narrow_range)


def npu_fake_tensor_quant_inplace(
    inputs: torch.Tensor, amax: torch.Tensor, num_bits: int = 8, is_unsigned: bool = False, narrow_range: bool = True
) -> torch.Tensor:
    return mx_driving._C.npu_fake_tensor_quant_inplace(inputs, amax, num_bits, is_unsigned, narrow_range)


def npu_fake_tensor_quant_with_axis(
    inputs: torch.Tensor,
    amax: torch.Tensor,
    axis: int,
    num_bits: int = 8,
    is_unsigned: bool = False,
    narrow_range: bool = True,
) -> torch.Tensor:
    return mx_driving._C.npu_fake_tensor_quant_with_axis(inputs, amax, axis, num_bits, is_unsigned, narrow_range)
