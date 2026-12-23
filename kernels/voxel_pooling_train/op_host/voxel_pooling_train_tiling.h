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

#ifndef VOXEL_POOLING_TRAIN_TILING_H
#define VOXEL_POOLING_TRAIN_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(VoxelPoolingTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, numPoints);
TILING_DATA_FIELD_DEF(uint32_t, numChannels);
TILING_DATA_FIELD_DEF(uint32_t, cAligned);
TILING_DATA_FIELD_DEF(uint32_t, numVoxelX)
TILING_DATA_FIELD_DEF(uint32_t, numVoxelY)
TILING_DATA_FIELD_DEF(uint32_t, numVoxelZ)
TILING_DATA_FIELD_DEF(uint32_t, indicesAligned);
TILING_DATA_FIELD_DEF(uint32_t, average);
TILING_DATA_FIELD_DEF(uint32_t, taskLast);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(VoxelPoolingTrain, VoxelPoolingTilingData)
} // namespace optiling

#endif // VOXEL_POOLING_TRAIN_TILING_H
