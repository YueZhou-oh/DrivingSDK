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

import warnings

import torch
from torch.autograd.function import Function, once_differentiable
from torch.npu.amp import custom_bwd, custom_fwd
import mx_driving._C  # noqa: F401  # pylint: disable=unused-import


def multi_scale_deformable_attn_meta(
    value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights
):
    num_heads = value.size(2)
    embed_dims = value.size(3)

    return value.new_empty((sampling_locations.size(0), sampling_locations.size(1), num_heads * embed_dims))


def multi_scale_deformable_attn_backward_meta(
    value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, grad_output
):
    grad_value = value.new_empty(value.shape)
    grad_sampling_locations = value.new_empty(sampling_locations.shape)
    grad_attention_weights = value.new_empty(attention_weights.shape)

    return grad_value, grad_sampling_locations, grad_attention_weights


_meta_lib = torch.library.Library("mx_driving", "IMPL", "Meta")
_meta_lib.impl("multi_scale_deformable_attn", multi_scale_deformable_attn_meta)
_meta_lib.impl("multi_scale_deformable_attn_backward", multi_scale_deformable_attn_backward_meta)


class MultiScaleDeformableAttnFunction(Function):
    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    # pylint: disable=too-many-arguments
    def forward(
        ctx,
        value: torch.Tensor,
        value_spatial_shapes: torch.Tensor,
        value_level_start_index: torch.Tensor,
        sampling_locations: torch.Tensor,
        attention_weights: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if torch.numel(value) == 0 or torch.numel(value_spatial_shapes) == 0 or torch.numel(attention_weights) == 0:
            raise Exception("Erorr! Input Tensor can not be a empty Tensor.\n")  # pylint: disable=broad-exception-raised
        value_spatial_shapes = value_spatial_shapes.int()
        value_level_start_index = value_level_start_index.int()
        sampling_locations = sampling_locations.type_as(value)
        attention_weights = attention_weights.type_as(value)

        output = torch.ops.mx_driving.multi_scale_deformable_attn.default(
            value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights
        )
        ctx.save_for_backward(
            value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights
        )
        return output

    @staticmethod
    @once_differentiable
    @custom_bwd
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights = ctx.saved_tensors
        grad_value, grad_sampling_loc, grad_attn_weight = (
            torch.ops.mx_driving.multi_scale_deformable_attn_backward.default(
                value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, grad_output
            )
        )
        return grad_value, None, None, grad_sampling_loc, grad_attn_weight

    @staticmethod
    # pylint: disable=too-many-arguments
    def symbolic(
        g,
        value: torch.Tensor,
        value_spatial_shapes: torch.Tensor,
        value_level_start_index: torch.Tensor,
        sampling_locations: torch.Tensor,
        attention_weights: torch.Tensor,
    ):
        value_spatial_shapes = g.op("Cast", value_spatial_shapes, to_i=torch._C._onnx.TensorProtoDataType.INT32)
        value_level_start_index = g.op("Cast", value_level_start_index, to_i=torch._C._onnx.TensorProtoDataType.INT32)
        return g.op(
            "npu::MultiScaleDeformableAttn",
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
        ).setType(value.type())


multi_scale_deformable_attn = MultiScaleDeformableAttnFunction.apply


def npu_multi_scale_deformable_attn_function(value, shape, offset, locations, weight):
    warnings.warn(
        "`npu_multi_scale_deformable_attn_function` will be deprecated in future. Please use `multi_scale_deformable_attn` instead.",
        DeprecationWarning,
    )
    return MultiScaleDeformableAttnFunction.apply(value, shape, offset, locations, weight)
