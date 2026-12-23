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
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""

import torch
from torch.autograd import Function

import mx_driving._C  # noqa: F401  # pylint: disable=unused-import


def hungarian_match_meta(cost_matrix):
    num_matches = min(cost_matrix.size(0), cost_matrix.size(1))
    row_ind = cost_matrix.new_empty((num_matches,), dtype=torch.int32)
    col_ind = cost_matrix.new_empty((num_matches,), dtype=torch.int32)
    return row_ind, col_ind


_meta_lib = torch.library.Library("mx_driving", "IMPL", "Meta")
_meta_lib.impl("hungarian_match", hungarian_match_meta)


class HungarianMatch(Function):
    @staticmethod
    def forward(ctx, cost_matrix):
        row_ind, col_ind = torch.ops.mx_driving.hungarian_match.default(cost_matrix)
        return row_ind, col_ind


def hungarian_match(cost_matrix):
    """Match the rows and columns of cost_matrix with the Hungarian algorithm.

    Args:
        cost_matrix (Tensor): 2D float32 cost matrix with shape [n, m] on npu.

    Returns:
        tuple(Tensor, Tensor): row_ind and col_ind, both int32 tensors with
    """
    row_ind, col_ind = torch.ops.mx_driving.hungarian_match.default(cost_matrix)
    return row_ind, col_ind
