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

#ifndef GEOMETRIC_KERNEL_ATTN_GRAD_TILING_H
#define GEOMETRIC_KERNEL_ATTN_GRAD_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GeometricKernelAttnGradTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, numHeads)
TILING_DATA_FIELD_DEF(uint32_t, embedDims)
TILING_DATA_FIELD_DEF(uint32_t, numKeys)
TILING_DATA_FIELD_DEF(uint32_t, numQueries)
TILING_DATA_FIELD_DEF(uint32_t, numLevels)
TILING_DATA_FIELD_DEF(uint32_t, numPoints)
TILING_DATA_FIELD_DEF(uint32_t, coreNum)
TILING_DATA_FIELD_DEF(uint32_t, taskPerCore)
TILING_DATA_FIELD_DEF(uint32_t, taskCoreTail)
TILING_DATA_FIELD_DEF(uint32_t, taskCompNum)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GeometricKernelAttnGrad, GeometricKernelAttnGradTilingData)
} // namespace optiling
#endif // GEOMETRIC_KERNEL_ATTN_GRAD_TILING_H
