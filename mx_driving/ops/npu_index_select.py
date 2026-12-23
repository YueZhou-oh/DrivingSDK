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
from torch.autograd import Function

import mx_driving._C


class IndexSelectFunction(Function):
    """Returns a new tensor which indexes the input tensor along dimension dim using the entries in index"""

    @staticmethod
    def forward(ctx, feature: torch.Tensor, dim: int, index: torch.Tensor):
        """
        Args:
            feature (Tensor): the input tensor.
            dim (int): the dimension in which we index
            index (IntTensor or LongTensor): the 1-D tensor containing the indices to index

        Returns:
            out (Tensor): the output tensor.
        """
        input_dim = feature.size()[0]
        output = mx_driving._C.index_select(feature, dim, index)

        ctx.for_backwards = (input_dim, dim, index)
        return output

    @staticmethod
    def backward(ctx, source: torch.Tensor):
        """
        Args:
            source (Tensor): tensor of the gradients of the output from forward.

        Returns:
            Tensor: gradient of the input.
        """
        if torch.numel(source) == 0:
            raise Exception("Error! tensor of the gradients can not be a empty Tensor.\n")  # pylint: disable=broad-exception-raised

        input_dim, dim, index = ctx.for_backwards
        grad_input = mx_driving._C.index_select_backward(input_dim, dim, index, source)

        return grad_input, None, None


def npu_index_select(feature: torch.Tensor, dim: int, index: torch.Tensor):
    return IndexSelectFunction.apply(feature, dim, index)
