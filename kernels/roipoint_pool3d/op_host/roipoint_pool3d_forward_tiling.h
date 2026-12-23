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

#ifndef ROIPOINT_POOL3D_FORWARD_TILING_H
#define ROIPOINT_POOL3D_FORWARD_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RoipointPool3dForwardTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numSampledPoints);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, pointNum);
TILING_DATA_FIELD_DEF(uint32_t, featureLen);
TILING_DATA_FIELD_DEF(uint32_t, boxesNum);
TILING_DATA_FIELD_DEF(uint32_t, eachCoreBoxes);
TILING_DATA_FIELD_DEF(uint32_t, ubSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoipointPool3dForward, RoipointPool3dForwardTilingData)
}
#endif // ROIPOINT_POOL3D_FORWARD_TILING_H
