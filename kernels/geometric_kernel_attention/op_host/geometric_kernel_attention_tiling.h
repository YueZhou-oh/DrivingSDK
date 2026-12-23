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

#ifndef geometric_kernel_attention_tiling_h
#define geometric_kernel_attention_tiling_h
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GeometricKernelAttentionTilingData)
TILING_DATA_FIELD_DEF(int32_t, batchSize);
TILING_DATA_FIELD_DEF(int32_t, numKeys);
TILING_DATA_FIELD_DEF(int32_t, numHeads);
TILING_DATA_FIELD_DEF(int32_t, numQueries);
TILING_DATA_FIELD_DEF(int32_t, numLevels);
TILING_DATA_FIELD_DEF(int32_t, numPoints);
TILING_DATA_FIELD_DEF(int32_t, dim);
TILING_DATA_FIELD_DEF(int32_t, alignLevels);
TILING_DATA_FIELD_DEF(int32_t, alignDim);
TILING_DATA_FIELD_DEF(int32_t, totalTaskNum);
TILING_DATA_FIELD_DEF(int32_t, alignTaskNum);
TILING_DATA_FIELD_DEF(int32_t, tailNum);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, taskNumPerScore);
TILING_DATA_FIELD_DEF(uint32_t, taskNumPerLcore);
TILING_DATA_FIELD_DEF(uint32_t, scoreNum);
TILING_DATA_FIELD_DEF(uint32_t, lcoreNum);
TILING_DATA_FIELD_DEF(uint64_t, ubTotalSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GeometricKernelAttention, GeometricKernelAttentionTilingData)
}
#endif
