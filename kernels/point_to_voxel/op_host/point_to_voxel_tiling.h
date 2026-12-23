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

#ifndef POINT_TO_VOXEL_TILING_H
#define POINT_TO_VOXEL_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(PointToVoxelTilingData)
TILING_DATA_FIELD_DEF(int32_t, gridX)
TILING_DATA_FIELD_DEF(int32_t, gridY)
TILING_DATA_FIELD_DEF(int32_t, gridZ)
TILING_DATA_FIELD_DEF(float, voxelSizeX)
TILING_DATA_FIELD_DEF(float, voxelSizeY)
TILING_DATA_FIELD_DEF(float, voxelSizeZ)
TILING_DATA_FIELD_DEF(float, coorXMin)
TILING_DATA_FIELD_DEF(float, coorYMin)
TILING_DATA_FIELD_DEF(float, coorZMin)
TILING_DATA_FIELD_DEF(int32_t, avgTasks)
TILING_DATA_FIELD_DEF(int32_t, tailTasks)
TILING_DATA_FIELD_DEF(int32_t, totalTasks)
TILING_DATA_FIELD_DEF(int32_t, avgPts)
TILING_DATA_FIELD_DEF(int32_t, tailPts)
TILING_DATA_FIELD_DEF(int32_t, totalPts)
TILING_DATA_FIELD_DEF(int32_t, usedBlkNum)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(PointToVoxel, PointToVoxelTilingData)
REGISTER_TILING_DATA_CLASS(VoxelToPoint, PointToVoxelTilingData)
} // namespace optiling
#endif // POINT_TO_VOXEL_TILING_H
