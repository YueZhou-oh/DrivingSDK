// Copyright 2019 Huawei Technologies Co., Ltd.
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
at::Tensor &rotated_overlaps_npu_nocheck(
    at::Tensor &overlaps, const at::Tensor &self, const at::Tensor &query_boxes, bool trans) {
    at_npu::native::OpCommand cmd;
    cmd.Name("RotatedOverlaps").Input(self).Input(query_boxes).Output(overlaps).Attr("trans", trans).Run();
    return overlaps;
}
} // namespace

at::Tensor npu_rotated_overlaps(const at::Tensor &self, const at::Tensor &query_boxes, bool trans) {
    TORCH_CHECK(self.ndimension() == 3 && query_boxes.ndimension() == 3,
        "boxes' dim should be equal to query_boxes' ndimension() ", "and equal to 3!");
    auto origin_dtype = self.scalar_type();
    // the Op only support fp32 currently!
    at::Tensor self_cp = self.to(at::kFloat).permute({0, 2, 1});
    at::Tensor query_boxes_cp = query_boxes.to(at::kFloat).permute({0, 2, 1});

    int64_t B = self_cp.size(0);
    int64_t N = self_cp.size(-1);
    int64_t K = query_boxes_cp.size(-1);

    c10::SmallVector<int64_t, 8U> output_size({B, N, K});
    at::Tensor overlaps = at::empty(output_size, self_cp.options());

    rotated_overlaps_npu_nocheck(overlaps, self_cp, query_boxes_cp, trans);
    overlaps = overlaps.to(origin_dtype);
    return overlaps;
}
