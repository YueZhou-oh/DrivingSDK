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
#include "knn.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void knn(
    GM_ADDR xyz, GM_ADDR center_xyz, GM_ADDR dist, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    TPipe tmpPipe;
    GET_TILING_DATA(tiling_data, tiling);

    KnnKernel<float, int32_t> op(xyz, center_xyz, dist, idx, &tiling_data, &tmpPipe);
    op.Process();
}
