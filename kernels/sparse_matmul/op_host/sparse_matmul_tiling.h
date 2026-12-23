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

#ifndef SPARSE_MATMUL_TILING_H
#define SPARSE_MATMUL_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SparseMatmulTilingData)
TILING_DATA_FIELD_DEF(uint32_t, k0)
TILING_DATA_FIELD_DEF(uint32_t, k1)
TILING_DATA_FIELD_DEF(uint32_t, k2)
TILING_DATA_FIELD_DEF(uint32_t, inChannels)
TILING_DATA_FIELD_DEF(uint32_t, outChannels)

TILING_DATA_FIELD_DEF(uint32_t, outputCoreTaskCount)
TILING_DATA_FIELD_DEF(uint32_t, outputBigCoreCount)
TILING_DATA_FIELD_DEF(uint32_t, outputSingleLoopTask)
TILING_DATA_FIELD_DEF(uint32_t, outputTaskCount)
TILING_DATA_FIELD_DEF(uint32_t, matmulTaskPerIter)

TILING_DATA_FIELD_DEF(uint32_t, availableUBSize)
TILING_DATA_FIELD_DEF(uint32_t, aivNum)
TILING_DATA_FIELD_DEF(uint32_t, featureBufLen)

TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm0TilingData)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SparseMatmul, SparseMatmulTilingData)
}
#endif // ADD_CUSTOM_TILING_H
