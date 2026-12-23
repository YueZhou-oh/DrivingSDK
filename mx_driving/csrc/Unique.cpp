// Copyright 2024 Huawei Technologies Co., Ltd.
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
int32_t SMALLEST_TENSOR_SIZE = 1;
}

at::Tensor npu_unique(const at::Tensor &input) {
    TORCH_CHECK_NPU(input);
    if (input.numel() <= SMALLEST_TENSOR_SIZE) {
        at::Tensor output = at::Tensor(input).clone();
        return output;
    } else {
        at::Tensor output = at::empty({input.numel()}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        at::Tensor uniqueCnt = at::empty({1}, at::TensorOptions().dtype(at::ScalarType::Int).device(input.device()));
        EXEC_NPU_CMD_SYNC(aclnnUniqueV2, input, output, uniqueCnt);
        int uniqueCount = uniqueCnt.item<int>();
        return output.narrow(0, 0, uniqueCount);
    }
}
