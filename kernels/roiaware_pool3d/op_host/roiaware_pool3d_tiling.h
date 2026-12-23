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

#ifndef ROIAWARE_POOL3D_TILING_H
#define ROIAWARE_POOL3D_TILING_H
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(RoiawarePool3dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, coreBoxNums);
TILING_DATA_FIELD_DEF(uint32_t, coreBoxTail);
TILING_DATA_FIELD_DEF(uint32_t, boxNum);
TILING_DATA_FIELD_DEF(uint32_t, ptsNum);
TILING_DATA_FIELD_DEF(uint32_t, channelNum);
TILING_DATA_FIELD_DEF(uint32_t, maxPtsPerVoxel);
TILING_DATA_FIELD_DEF(uint32_t, outx);
TILING_DATA_FIELD_DEF(uint32_t, outy);
TILING_DATA_FIELD_DEF(uint32_t, outz);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, mode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiawarePool3d, RoiawarePool3dTilingData)
}
#endif
