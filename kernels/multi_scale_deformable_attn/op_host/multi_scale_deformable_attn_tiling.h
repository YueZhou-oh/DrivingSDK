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

#ifndef MULIT_SCALE_DEFOEMABLE_ATTN_TILING_H
#define MULIT_SCALE_DEFOEMABLE_ATTN_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MultiScaleDeformableAttnTilingData)
TILING_DATA_FIELD_DEF(uint64_t, batchSize)
TILING_DATA_FIELD_DEF(uint64_t, numKeys)
TILING_DATA_FIELD_DEF(uint64_t, numHeads)
TILING_DATA_FIELD_DEF(uint64_t, embedDims)
TILING_DATA_FIELD_DEF(uint64_t, numLevels)
TILING_DATA_FIELD_DEF(uint64_t, numQueries)
TILING_DATA_FIELD_DEF(uint64_t, numPoints)
TILING_DATA_FIELD_DEF(uint32_t, coreNum)
TILING_DATA_FIELD_DEF(uint64_t, realLevels)

TILING_DATA_FIELD_DEF(int64_t, assembleWorkSpaceOffset)
TILING_DATA_FIELD_DEF(int64_t, locationWorkSpaceOffset)
TILING_DATA_FIELD_DEF(int64_t, validFlagWorkSpaceOffset)
TILING_DATA_FIELD_DEF(int64_t, checkWorkSpaceOffset)
TILING_DATA_FIELD_DEF(int64_t, zeroWorkSpaceOffset)
TILING_DATA_FIELD_DEF(uint64_t, aicNum)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(MultiScaleDeformableAttn, MultiScaleDeformableAttnTilingData)
REGISTER_TILING_DATA_CLASS(MultiScaleDeformableAttnGrad, MultiScaleDeformableAttnTilingData)
} // namespace optiling
#endif // MULIT_SCALE_DEFOEMABLE_ATTN_TILING_H
