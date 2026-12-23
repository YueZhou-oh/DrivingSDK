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

#ifndef DRAW_GAUSSIAN_TO_HEATMAP_TILING_H
#define DRAW_GAUSSIAN_TO_HEATMAP_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DrawGaussianToHeatmapTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, numClasses)
TILING_DATA_FIELD_DEF(uint32_t, coreTaskLen)
TILING_DATA_FIELD_DEF(uint32_t, taskObj)
TILING_DATA_FIELD_DEF(uint32_t, taskRepeatTimes)
TILING_DATA_FIELD_DEF(uint32_t, singleProcessCopyLen)
TILING_DATA_FIELD_DEF(uint32_t, featureMapSizeX)
TILING_DATA_FIELD_DEF(uint32_t, featureMapSizeY)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DrawGaussianToHeatmap, DrawGaussianToHeatmapTilingData)
} // namespace optiling

#endif // DRAW_GAUSSIAN_TO_HEATMAP_TILING_H
