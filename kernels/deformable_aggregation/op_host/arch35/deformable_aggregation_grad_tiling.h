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

#ifndef DEFORMABLE_AGGREGATION_GRAD_TILING_H
#define DEFORMABLE_AGGREGATION_GRAD_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DeformableAggregationGradTilingData)

TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, avgWeightNum);
TILING_DATA_FIELD_DEF(uint32_t, tailWeightNum);
TILING_DATA_FIELD_DEF(uint32_t, singleProcessTaskNum);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, numAnchors);
TILING_DATA_FIELD_DEF(uint32_t, numPoints);
TILING_DATA_FIELD_DEF(uint32_t, numCams);
TILING_DATA_FIELD_DEF(uint32_t, numScale);
TILING_DATA_FIELD_DEF(uint32_t, numEmbeds);
TILING_DATA_FIELD_DEF(uint32_t, numGroups);
TILING_DATA_FIELD_DEF(uint32_t, numFeat);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DeformableAggregationGrad, DeformableAggregationGradTilingData)
} // namespace optiling
#endif // DEFORMABLE_AGGREGATION_GRAD_TILING_H
