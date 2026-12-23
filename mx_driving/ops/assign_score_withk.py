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
Modification date: 2024-10-06
Modification Description:
Modification 1. Add support for Ascend NPU
"""

from torch.autograd import Function

import mx_driving._C


class AssignScoreWithkFunction(Function):
    # 'pylint: disable=too-many-arguments
    @staticmethod
    def forward(ctx, scores, point_features, center_features, knn_idx, aggregate):
        agg = {"sum": 0, "avg": 1, "max": 2}
        B, N, M, out_dim = point_features.size()
        _, npoint, K, _ = scores.size()
        # pylint: disable=too-many-boolean-expressions
        if B == 0 or N == 0 or M == 0 or K == 0 or npoint == 0 or out_dim == 0:
            raise Exception("Error! Input shape can not contain zero! \n")  # pylint: disable=broad-exception-raised
        agg_idx = 0 if aggregate not in agg.keys() else agg[aggregate]  # pylint: disable=consider-iterating-dictionary
        output = point_features.new_zeros((B, out_dim, npoint, K))
        mx_driving._C.assign_score_withk(
            point_features.contiguous(),
            center_features.contiguous(),
            scores.contiguous(),
            knn_idx.contiguous(),
            output,
            B,
            N,
            npoint,
            M,
            K,
            out_dim,
            agg_idx,
        )

        ctx.save_for_backward(output, point_features, center_features, scores, knn_idx)
        ctx.agg = agg_idx
        return output

    @staticmethod
    def backward(ctx, grad_out):
        _, point_features, center_features, scores, knn_idx = ctx.saved_tensors
        agg = ctx.agg
        B, N, M, out_dim = point_features.size()
        _, npoint, K, _ = scores.size()
        # pylint: disable=too-many-boolean-expressions
        if B == 0 or N == 0 or M == 0 or K == 0 or npoint == 0 or out_dim == 0:
            raise Exception("Error! Input shape can not contain zero! \n")  # pylint: disable=broad-exception-raised
        grad_point_features = point_features.new_zeros(point_features.shape)
        grad_center_features = center_features.new_zeros(center_features.shape)
        grad_scores = scores.new_zeros(scores.shape)
        # Repeated neighbor indices accumulate point and center gradients into these zeroed buffers.

        mx_driving._C.assign_score_withk_grad(
            grad_out.contiguous(),
            point_features.contiguous(),
            center_features.contiguous(),
            scores.contiguous(),
            knn_idx.contiguous(),
            grad_point_features,
            grad_center_features,
            grad_scores,
            B,
            N,
            npoint,
            M,
            K,
            out_dim,
            agg,
        )

        return grad_scores, grad_point_features, grad_center_features, None, None


assign_score_withk = AssignScoreWithkFunction.apply
