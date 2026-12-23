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

#ifndef SUBM_SPARSE_CONV3D_V3_TILING_H
#define SUBM_SPARSE_CONV3D_V3_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SubmSparseConv3dV3TilingData)
TILING_DATA_FIELD_DEF(uint32_t, k0)
TILING_DATA_FIELD_DEF(uint32_t, k1)
TILING_DATA_FIELD_DEF(uint32_t, k2)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, withKey)
TILING_DATA_FIELD_DEF(uint32_t, inChannels)
TILING_DATA_FIELD_DEF(uint32_t, outChannels)
TILING_DATA_FIELD_DEF(uint32_t, spatialShape0)
TILING_DATA_FIELD_DEF(uint32_t, spatialShape1)
TILING_DATA_FIELD_DEF(uint32_t, spatialShape2)
TILING_DATA_FIELD_DEF(uint32_t, coreTaskCount)
TILING_DATA_FIELD_DEF(uint32_t, bigCoreCount)
TILING_DATA_FIELD_DEF(uint32_t, singleLoopTask)
TILING_DATA_FIELD_DEF(uint32_t, totalTaskCount)
TILING_DATA_FIELD_DEF(uint32_t, availableUBSize)
TILING_DATA_FIELD_DEF(uint32_t, gatherBufLen)
TILING_DATA_FIELD_DEF(uint32_t, scatterBufLen)
TILING_DATA_FIELD_DEF(uint32_t, stage2SingleLoopTask)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm0TilingData)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm1TilingData)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SubmSparseConv3dV3, SubmSparseConv3dV3TilingData)
}
#endif // ADD_CUSTOM_TILING_H
