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
#include "scatter_add_grad_base.h"
#include "scatter_add_grad.h"
#include "scatter_add_grad_line.h"
#include "scatter_add_grad_large.h"

using namespace ScatterAddGradNS;

extern "C" __global__ __aicore__ void scatter_add_grad_v1(
    GM_ADDR grad_out, GM_ADDR index, GM_ADDR grad_in, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(2)) {
        ScatterAddGradNS::ScatterAddGradLine<float> op;
        op.InitLine(grad_out, index, grad_in, &tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(1)) {
        ScatterAddGradNS::ScatterAddGradV1<float> op;
        op.Init(grad_out, index, grad_in, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        ScatterAddGradNS::ScatterAddGradLarge<float> op;
        op.Init(grad_out, index, grad_in, &tilingData);
        op.Process();
    }
}
