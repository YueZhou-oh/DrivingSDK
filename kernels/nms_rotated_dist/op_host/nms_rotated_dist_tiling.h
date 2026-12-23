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

#ifndef NMS_ROTATED_DIST_TILING_H
#define NMS_ROTATED_DIST_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NmsRotatedDistTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum) // used cores
TILING_DATA_FIELD_DEF(uint32_t, boxNum) // count of boxes
TILING_DATA_FIELD_DEF(uint32_t, headCoreNum) // loop times
TILING_DATA_FIELD_DEF(uint32_t, boxNumPerHeadCore) // count of each core, = loop_time * 8
TILING_DATA_FIELD_DEF(uint32_t, boxNumPerTailCore) // count of tail core
TILING_DATA_FIELD_DEF(uint32_t, maskNum) // mask align 32bit
TILING_DATA_FIELD_DEF(float, threshold)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NmsRotatedDist, NmsRotatedDistTilingData)
} // namespace optiling

#endif // NMS_ROTATED_DIST_TILING_H
