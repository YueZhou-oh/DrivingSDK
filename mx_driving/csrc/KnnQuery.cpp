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
constexpr int64_t KNN_QUERY_COORD_DIM = 3;
constexpr int64_t KNN_QUERY_MIN_NSAMPLE = 1;
constexpr int64_t KNN_QUERY_MAX_NSAMPLE = 128;
} // namespace

// knn_query standalone operator facade (aclnnKnnQuery). xyz/new_xyz are transposed (3,n)/(3,m).
// Arg order: inputs -> attrs(is_from_knn/k=nsample/pad_start) -> outputs.
// The kernel outputs dist,idx; this layer returns (idx, dist2). dist2 is SQUARED distance
// (sentinel 1e10) and is NOT sqrt'ed here; the Python facade applies sqrt -> Euclidean (1e5).
// pad_start: false=v1 (idx=-1) / true=v2 (idx=batch start; dist2 1e10 unchanged).
std::tuple<at::Tensor, at::Tensor> knn_query(const at::Tensor &xyz, const at::Tensor &new_xyz, const at::Tensor &offset,
    const at::Tensor &new_offset, int64_t nsample, bool pad_start) {
    TORCH_CHECK_NPU(xyz);
    TORCH_CHECK_NPU(new_xyz);
    TORCH_CHECK_NPU(offset);
    TORCH_CHECK_NPU(new_offset);
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(0) == KNN_QUERY_COORD_DIM && xyz.is_contiguous(),
        "xyz must be contiguous (3, n) float32 tensor.");
    TORCH_CHECK(new_xyz.dim() == 2 && new_xyz.size(0) == KNN_QUERY_COORD_DIM && new_xyz.is_contiguous(),
        "new_xyz must be contiguous (3, m) float32 tensor.");
    TORCH_CHECK(offset.scalar_type() == at::kInt && new_offset.scalar_type() == at::kInt,
        "offset/new_offset must be int32 cumulative boundaries.");
    // The query engine reads coords as fp32 (static_assert in the kernel), so reject fp16/fp64 here.
    TORCH_CHECK(xyz.scalar_type() == at::kFloat && new_xyz.scalar_type() == at::kFloat,
        "xyz/new_xyz must be float32, but got: ", xyz.scalar_type(), " / ", new_xyz.scalar_type());
    TORCH_CHECK(nsample >= KNN_QUERY_MIN_NSAMPLE && nsample <= KNN_QUERY_MAX_NSAMPLE, "nsample must be in [1, 128].");
    auto m = new_xyz.size(1);
    TORCH_CHECK(m > 0, "new_xyz must not be empty.");
    auto idx = at::empty({m, nsample}, xyz.options().dtype(at::kInt));
    auto dist2 = at::empty({m, nsample}, xyz.options());
    bool isFromKnn = true;
    EXEC_NPU_CMD(aclnnKnnQuery, xyz, new_xyz, offset, new_offset, isFromKnn, nsample, pad_start, dist2, idx);
    return {idx, dist2};
}
