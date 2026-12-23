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

#ifndef SIGMOID_FOCAL_LOSS_TILING_H
#define SIGMOID_FOCAL_LOSS_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SigmoidFocalLossTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numSamples);
TILING_DATA_FIELD_DEF(uint32_t, numClasses);
TILING_DATA_FIELD_DEF(uint32_t, numClassesAlign);

TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, numHeadCores);
TILING_DATA_FIELD_DEF(uint32_t, numTailCores);
TILING_DATA_FIELD_DEF(uint32_t, numTaskOnHeadCore);
TILING_DATA_FIELD_DEF(uint32_t, numTaskOnTailCore);

TILING_DATA_FIELD_DEF(uint32_t, numLoopOnHeadCore);
TILING_DATA_FIELD_DEF(uint32_t, numTaskPerLoopOnHeadCore);
TILING_DATA_FIELD_DEF(uint32_t, numTaskTailOnHeadCore);
TILING_DATA_FIELD_DEF(uint32_t, numLoopOnTailCore);
TILING_DATA_FIELD_DEF(uint32_t, numTaskPerLoopOnTailCore);
TILING_DATA_FIELD_DEF(uint32_t, numTaskTailOnTailCore);

TILING_DATA_FIELD_DEF(float, gamma);
TILING_DATA_FIELD_DEF(float, alpha);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SigmoidFocalLossV1, SigmoidFocalLossTilingData)
REGISTER_TILING_DATA_CLASS(SigmoidFocalLossGradV1, SigmoidFocalLossTilingData)
}
#endif
