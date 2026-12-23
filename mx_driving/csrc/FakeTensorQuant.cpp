/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor npu_fake_tensor_quant(const at::Tensor &inputs, const at::Tensor &amax, const int num_bits,
    const bool is_unsigned, const bool narrow_range) {
    TORCH_CHECK_NPU(inputs);
    TORCH_CHECK_NPU(amax);
    at::Tensor out = at::empty_like(inputs);
    EXEC_NPU_CMD(aclnnFakeTensorQuant, inputs, amax, num_bits, is_unsigned, narrow_range, out);
    return out;
}

at::Tensor npu_fake_tensor_quant_inplace(const at::Tensor &inputs, const at::Tensor &amax, const int num_bits,
    const bool is_unsigned, const bool narrow_range) {
    TORCH_CHECK_NPU(inputs);
    TORCH_CHECK_NPU(amax);
    at::Tensor out = inputs;
    EXEC_NPU_CMD(aclnnFakeTensorQuant, inputs, amax, num_bits, is_unsigned, narrow_range, out);
    return out;
}

at::Tensor npu_fake_tensor_quant_with_axis(const at::Tensor &inputs, const at::Tensor &amax, const int axis,
    const int num_bits, const bool is_unsigned, const bool narrow_range) {
    TORCH_CHECK_NPU(inputs);
    TORCH_CHECK_NPU(amax);
    at::Tensor out = at::empty_like(inputs);
    EXEC_NPU_CMD(aclnnFakeTensorQuantWithAxis, inputs, amax, axis, num_bits, is_unsigned, narrow_range, out);
    return out;
}
