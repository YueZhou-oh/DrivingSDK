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

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RoiawareAvgpool3dGradTilingData)
TILING_DATA_FIELD_DEF(uint32_t, singleCoreTask);
TILING_DATA_FIELD_DEF(uint32_t, singleLoopTask);
TILING_DATA_FIELD_DEF(uint32_t, outputLoopTask);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, channelAligned);
TILING_DATA_FIELD_DEF(uint32_t, maxPtsPerVoxel);
TILING_DATA_FIELD_DEF(uint32_t, maxPtsPerVoxelAligned);
TILING_DATA_FIELD_DEF(uint32_t, ptsRowElements);
TILING_DATA_FIELD_DEF(uint32_t, ptsRowAligned);
TILING_DATA_FIELD_DEF(uint32_t, bigCoreCount);
TILING_DATA_FIELD_DEF(uint32_t, totalTask);
TILING_DATA_FIELD_DEF(uint32_t, npoints);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiawareAvgpool3dGrad, RoiawareAvgpool3dGradTilingData)
}
