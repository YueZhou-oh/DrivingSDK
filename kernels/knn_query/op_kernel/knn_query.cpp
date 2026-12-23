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
#include "knn_query.h"

using namespace AscendC;

// Standalone KnnQuery kernel entry (independent from the dense knn op).
// Arg order: inputs (xyz/new_xyz/offset/new_offset) -> outputs (dist/idx) -> workspace/tiling.
// TilingKey selects the sentinel convention:
//   key=1: query v1 (unfilled idx = -1)
//   key=2: query v2 (pad_start, unfilled idx = batch start)
extern "C" __global__ __aicore__ void knn_query(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR offset, GM_ADDR new_offset,
    GM_ADDR dist, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    TPipe tmpPipe;

    if (TILING_KEY_IS(1)) {
        KnnQueryKernel<float, int32_t, KnnQueryTilingData, 1> op(
            xyz, new_xyz, offset, new_offset, dist, idx, &tiling_data, &tmpPipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        KnnQueryKernel<float, int32_t, KnnQueryTilingData, 2> op(
            xyz, new_xyz, offset, new_offset, dist, idx, &tiling_data, &tmpPipe);
        op.Process();
    }
}
