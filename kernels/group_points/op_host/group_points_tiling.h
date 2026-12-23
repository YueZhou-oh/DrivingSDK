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

#ifndef GROUP_POINTS_TILING_H
#define GROUP_POINTS_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GroupPointsTilingData)

TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, cSize);
TILING_DATA_FIELD_DEF(uint32_t, nSize);
TILING_DATA_FIELD_DEF(uint32_t, npoints);
TILING_DATA_FIELD_DEF(uint32_t, nsample);
TILING_DATA_FIELD_DEF(uint32_t, cAligned);
TILING_DATA_FIELD_DEF(uint32_t, maxUbTaskNum);
TILING_DATA_FIELD_DEF(uint32_t, coreTaskNum);
TILING_DATA_FIELD_DEF(uint32_t, lastCoreTaskNum);
TILING_DATA_FIELD_DEF(uint32_t, mainCoreLoop);
TILING_DATA_FIELD_DEF(uint32_t, mainCoreTail);
TILING_DATA_FIELD_DEF(uint32_t, lastCoreLoop);
TILING_DATA_FIELD_DEF(uint32_t, lastCoreTail);
TILING_DATA_FIELD_DEF(uint32_t, lastCoreTailAligned);
TILING_DATA_FIELD_DEF(uint32_t, useCoreNum);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupPoints, GroupPointsTilingData)
} // namespace optiling
#endif // GROUP_POINTS_GRAD_TILING_H
