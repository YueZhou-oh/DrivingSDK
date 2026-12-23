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

#ifndef RADIUS_TILING_H
#define RADIUS_TILING_H

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"

namespace optiling {
/****************TilingData definition*****************/
BEGIN_TILING_DATA_DEF(RadiusTilingData)
TILING_DATA_FIELD_DEF(uint32_t, coordinateDim);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, numPointsX);
TILING_DATA_FIELD_DEF(uint32_t, numPointsY);
TILING_DATA_FIELD_DEF(uint32_t, maxNumNeighbors);
TILING_DATA_FIELD_DEF(uint32_t, coreOutputOffsetSlots);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, headCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, batchPerCore);
TILING_DATA_FIELD_DEF(uint32_t, batchPerCoreTail);
TILING_DATA_FIELD_DEF(uint32_t, coreIndexSize);
TILING_DATA_FIELD_DEF(uint32_t, batchPointsSize);
TILING_DATA_FIELD_DEF(uint32_t, coreIndexCount);
TILING_DATA_FIELD_DEF(uint32_t, batchPointsCount);

TILING_DATA_FIELD_DEF(float, rSquare);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Radius, RadiusTilingData)
}

#endif // RADIUS_TILING_H
