// Copyright 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int32_t INPUT_DIM = 4;
} // namespace

at::Tensor deformable_conv2d_v4_forward(const at::Tensor &value, const at::Tensor &offset_mask,
    at::IntArrayRef kernel_size, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation,
    int64_t group, int64_t group_channels, float offset_scale, bool remove_center, bool softmax) {
    TORCH_CHECK_NPU(value);
    TORCH_CHECK_NPU(offset_mask);
    TORCH_CHECK(value.dim() == INPUT_DIM, "value must be a 4D Tensor, but got: ", value.dim());
    TORCH_CHECK(offset_mask.dim() == INPUT_DIM, "offset_mask must be a 4D Tensor, but got: ", offset_mask.dim());
    TORCH_CHECK(kernel_size.size() == 2 && stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
        "kernel_size/stride/padding/dilation must be 2D");
    TORCH_CHECK(group > 0 && group_channels > 0, "group/group_channels must be greater than 0");
    TORCH_CHECK(value.size(3) == group * group_channels, "value channel must equal group * group_channels");

    int64_t n = value.size(0);
    int64_t h_out = offset_mask.size(1);
    int64_t w_out = offset_mask.size(2);
    int64_t c = value.size(3);

    // aclnn 的 float 标量属性按 double 传参，先转成 double 再进 EXEC_NPU_CMD
    double offset_scale_arg = offset_scale;
    at::Tensor output = at::empty({n, h_out, w_out, c}, value.options());
    EXEC_NPU_CMD(aclnnDeformableConv2dV4, value, offset_mask, kernel_size, stride, padding, dilation, group,
        group_channels, offset_scale_arg, remove_center, softmax, output);
    return output;
}

std::tuple<at::Tensor, at::Tensor> deformable_conv2d_v4_backward(const at::Tensor &value, const at::Tensor &offset_mask,
    const at::Tensor &grad_output, at::IntArrayRef kernel_size, at::IntArrayRef stride, at::IntArrayRef padding,
    at::IntArrayRef dilation, int64_t group, int64_t group_channels, float offset_scale, bool remove_center,
    bool softmax) {
    TORCH_CHECK_NPU(value);
    TORCH_CHECK_NPU(offset_mask);
    TORCH_CHECK_NPU(grad_output);
    TORCH_CHECK(value.dim() == INPUT_DIM, "value must be a 4D Tensor, but got: ", value.dim());
    TORCH_CHECK(offset_mask.dim() == INPUT_DIM, "offset_mask must be a 4D Tensor, but got: ", offset_mask.dim());
    TORCH_CHECK(grad_output.dim() == INPUT_DIM, "grad_output must be a 4D Tensor, but got: ", grad_output.dim());
    TORCH_CHECK(value.size(0) == offset_mask.size(0) && value.size(0) == grad_output.size(0),
        "value/offset_mask/grad_output batch must match");
    TORCH_CHECK(offset_mask.size(1) == grad_output.size(1) && offset_mask.size(2) == grad_output.size(2),
        "offset_mask/grad_output spatial dims must match");
    TORCH_CHECK(kernel_size.size() == 2 && stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
        "kernel_size/stride/padding/dilation must be 2D");
    TORCH_CHECK(group > 0 && group_channels > 0, "group/group_channels must be greater than 0");
    TORCH_CHECK(value.size(3) == group * group_channels, "value channel must equal group * group_channels");

    // aclnn 的 float 标量属性按 double 传参，先转成 double 再进 EXEC_NPU_CMD
    double offset_scale_arg = offset_scale;
    // The NPU caching allocator can reuse a previous output buffer. grad_input
    // is accumulated by GM atomics, and grad_offset alignment padding must stay
    // zero, so both outputs need explicit zero initialization.
    at::Tensor grad_input = at::zeros(value.sizes(), value.options());
    at::Tensor grad_offset = at::zeros(offset_mask.sizes(), offset_mask.options());
    EXEC_NPU_CMD(aclnnDeformableConv2dGradV4, value, offset_mask, grad_output, kernel_size, stride, padding, dilation,
        group, group_channels, offset_scale_arg, remove_center, softmax, grad_input, grad_offset);
    return std::make_tuple(grad_input, grad_offset);
}
