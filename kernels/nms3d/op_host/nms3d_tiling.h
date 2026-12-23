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

#ifndef NMS3D_TILING_H
#define NMS3D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Nms3dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum) // used cores
TILING_DATA_FIELD_DEF(uint32_t, boxNum) // count of boxes
TILING_DATA_FIELD_DEF(uint32_t, loopTime) // loop times
TILING_DATA_FIELD_DEF(uint32_t, eachSum) // count of each core, = loopTime * 16
TILING_DATA_FIELD_DEF(uint32_t, maskNum) // mask align 32bit
TILING_DATA_FIELD_DEF(float, overlapThresh)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Nms3d, Nms3dTilingData)
} // namespace optiling

#endif // NMS3D_TILING_H
