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

#ifndef ASSIGN_SCORE_WITHK_TILING_H
#define ASSIGN_SCORE_WITHK_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
/****************TilingData definition*****************/
BEGIN_TILING_DATA_DEF(AssignScoreWithkTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numCore);
TILING_DATA_FIELD_DEF(uint64_t, npointPerCore);
TILING_DATA_FIELD_DEF(uint64_t, npointRemained);
TILING_DATA_FIELD_DEF(uint32_t, aggregate);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, nsource);
TILING_DATA_FIELD_DEF(uint32_t, npoint);
TILING_DATA_FIELD_DEF(uint32_t, numWeights);
TILING_DATA_FIELD_DEF(uint32_t, numNeighbors);
TILING_DATA_FIELD_DEF(uint32_t, numFeatures);
TILING_DATA_FIELD_DEF_STRUCT(UnPadTiling, unpadTilingData)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AssignScoreWithk, AssignScoreWithkTilingData)
REGISTER_TILING_DATA_CLASS(AssignScoreWithkGrad, AssignScoreWithkTilingData)
}

#endif // ASSIGN_SCORE_WITHK_TILING_H
