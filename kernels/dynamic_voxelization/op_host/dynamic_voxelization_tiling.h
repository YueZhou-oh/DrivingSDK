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

#ifndef DYNAMIC_VOXELIZATION_TILING_H
#define DYNAMIC_VOXELIZATION_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DynamicVoxTilingData)
TILING_DATA_FIELD_DEF(uint32_t, core_num)
TILING_DATA_FIELD_DEF(uint32_t, points_num_in_core)
TILING_DATA_FIELD_DEF(uint32_t, points_num_in_last_core)
TILING_DATA_FIELD_DEF(uint32_t, pts_num)
TILING_DATA_FIELD_DEF(uint32_t, pts_feature)
TILING_DATA_FIELD_DEF(float, coors_min_x)
TILING_DATA_FIELD_DEF(float, coors_min_y)
TILING_DATA_FIELD_DEF(float, coors_min_z)
TILING_DATA_FIELD_DEF(float, voxel_x)
TILING_DATA_FIELD_DEF(float, voxel_y)
TILING_DATA_FIELD_DEF(float, voxel_z)
TILING_DATA_FIELD_DEF(int32_t, grid_x)
TILING_DATA_FIELD_DEF(int32_t, grid_y)
TILING_DATA_FIELD_DEF(int32_t, grid_z)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(DynamicVoxelization, DynamicVoxTilingData)
} // namespace optiling

#endif // DYNAMIC_VOXELIZATION_TILING_H
