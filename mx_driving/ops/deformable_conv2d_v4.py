# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2022 OpenGVLab. All rights reserved.
# Copyright 2023 Hoang-Nhat Tran. All rights reserved.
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
Modification date: 2026-09-24
Modification Description:
Modification 1. Port DCNv4 interface to Ascend NPU
"""

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

import mx_driving._C


class DCNv4Function(Function):
    @staticmethod
    # pylint: disable=too-many-arguments
    def forward(
        ctx,
        value,
        offset_mask,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        group,
        group_channels,
        offset_scale,
        im2col_step,
        remove_center,
    ):
        value = value.contiguous()
        offset_mask = offset_mask.contiguous()

        # im2col_step is retained for API compatibility with the CUDA op;
        # the NPU kernel uses task scheduling rather than im2col blocks.
        output = mx_driving._C.deformable_conv2d_v4(
            value,
            offset_mask,
            (kernel_h, kernel_w),
            (stride_h, stride_w),
            (pad_h, pad_w),
            (dilation_h, dilation_w),
            group,
            group_channels,
            offset_scale,
            int(remove_center),
            False,
        )

        # 保存前向输入和参数，backward 需要重算采样坐标
        ctx.kernel_h = kernel_h
        ctx.kernel_w = kernel_w
        ctx.stride_h = stride_h
        ctx.stride_w = stride_w
        ctx.pad_h = pad_h
        ctx.pad_w = pad_w
        ctx.dilation_h = dilation_h
        ctx.dilation_w = dilation_w
        ctx.group = group
        ctx.group_channels = group_channels
        ctx.offset_scale = offset_scale
        ctx.im2col_step = im2col_step
        ctx.remove_center = int(remove_center)
        ctx.save_for_backward(value, offset_mask)
        return output

    @staticmethod
    @once_differentiable
    # pylint: disable=too-many-arguments
    def backward(ctx, grad_output: torch.Tensor):
        value, offset_mask = ctx.saved_tensors
        grad_output = grad_output.contiguous()

        grad_input, grad_offset = mx_driving._C.deformable_conv2d_grad_v4(
            value,
            offset_mask,
            grad_output,
            (ctx.kernel_h, ctx.kernel_w),
            (ctx.stride_h, ctx.stride_w),
            (ctx.pad_h, ctx.pad_w),
            (ctx.dilation_h, ctx.dilation_w),
            ctx.group,
            ctx.group_channels,
            ctx.offset_scale,
            ctx.remove_center,
            False,
        )

        # forward 除 ctx 外共 15 个参数：value, offset_mask + 13 个标量参数
        return (
            grad_input,
            grad_offset,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


deformable_conv2d_v4 = DCNv4Function.apply
