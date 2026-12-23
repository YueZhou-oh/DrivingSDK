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

#ifndef ROI_ALIGN_ROTATED_GRAD_TILING_H
#define ROI_ALIGN_ROTATED_GRAD_TILING_H
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(RoiAlignRotatedGradV2TilingData)
TILING_DATA_FIELD_DEF(uint32_t, coreRoisNums);
TILING_DATA_FIELD_DEF(uint32_t, coreRoisTail);
TILING_DATA_FIELD_DEF(uint32_t, boxSize);
TILING_DATA_FIELD_DEF(int32_t, pooledHeight);
TILING_DATA_FIELD_DEF(int32_t, pooledWidth);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, channelNum);
TILING_DATA_FIELD_DEF(uint32_t, width);
TILING_DATA_FIELD_DEF(uint32_t, height);
TILING_DATA_FIELD_DEF(bool, aligned);
TILING_DATA_FIELD_DEF(bool, clockwise);
TILING_DATA_FIELD_DEF(int32_t, samplingRatio);
TILING_DATA_FIELD_DEF(float, spatialScale);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, parallelMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiAlignRotatedGradV2, RoiAlignRotatedGradV2TilingData)
} // namespace optiling
#endif // ROI_ALIGN_ROTATED_GRAD_TILING_H
