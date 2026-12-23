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

#ifndef DEFORMABLE_CONV2D_GRAD_V4_TILING_H
#define DEFORMABLE_CONV2D_GRAD_V4_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DeformableConv2dGradV4TilingData)
TILING_DATA_FIELD_DEF(uint64_t, n)
TILING_DATA_FIELD_DEF(uint64_t, c)
TILING_DATA_FIELD_DEF(uint64_t, hIn)
TILING_DATA_FIELD_DEF(uint64_t, wIn)
TILING_DATA_FIELD_DEF(uint64_t, hOut)
TILING_DATA_FIELD_DEF(uint64_t, wOut)
TILING_DATA_FIELD_DEF(uint64_t, paddedOffsetDim)
TILING_DATA_FIELD_DEF(uint64_t, kH)
TILING_DATA_FIELD_DEF(uint64_t, kW)
TILING_DATA_FIELD_DEF(int64_t, padH)
TILING_DATA_FIELD_DEF(int64_t, padW)
TILING_DATA_FIELD_DEF(int64_t, strideH)
TILING_DATA_FIELD_DEF(int64_t, strideW)
TILING_DATA_FIELD_DEF(int64_t, dilationH)
TILING_DATA_FIELD_DEF(int64_t, dilationW)
TILING_DATA_FIELD_DEF(int64_t, group)
TILING_DATA_FIELD_DEF(int64_t, groupChannels)
TILING_DATA_FIELD_DEF(float, offsetScale)
TILING_DATA_FIELD_DEF(bool, removeCenter)
TILING_DATA_FIELD_DEF(uint32_t, coreCount)
TILING_DATA_FIELD_DEF(uint32_t, avgTasks)
TILING_DATA_FIELD_DEF(uint32_t, bigCoreCount)
TILING_DATA_FIELD_DEF(uint32_t, taskTileNum)
TILING_DATA_FIELD_DEF(uint32_t, recordBatchNum)
TILING_DATA_FIELD_DEF(uint32_t, dotReduceTmpBytes)
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxTiling)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(DeformableConv2dGradV4, DeformableConv2dGradV4TilingData)
}

#endif
