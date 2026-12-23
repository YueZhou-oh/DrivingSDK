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
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "scatter_mean_normal.h"
#include "scatter_mean_notail.h"
#include "scatter_mean_notail_bighead.h"

extern "C" __global__ __aicore__ void scatter_mean(
    GM_ADDR src, GM_ADDR indices, GM_ADDR var, GM_ADDR out, GM_ADDR count, GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);
    if (TILING_KEY_IS(2)) {
        ScatterMeanNoTail op;
        op.Init(src, indices, var, out, count, &tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        KernelScatterMeanFix op;
        op.Init(src, indices, var, out, count, &tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        ScatterMeanNoTailBigHead op;
        op.Init(src, indices, var, out, count, &tiling_data, &pipe);
        op.Process();
    }
}

#ifndef __CCE_KT_TEST__
// call of kernel function
void scatter_mean_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *src, uint8_t *indices, uint8_t *var,
    uint8_t *out, uint8_t *count, uint8_t *workspace, uint8_t *tiling) {
    scatter_mean<<<blockDim, l2ctrl, stream>>>(src, indices, var, out, count, workspace, tiling);
}
#endif
