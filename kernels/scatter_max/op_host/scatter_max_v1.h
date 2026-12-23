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

#ifndef SCATTER_MAX_TILING_V1_H
#define SCATTER_MAX_TILING_V1_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ScatterMaxTilingDataV1)
TILING_DATA_FIELD_DEF(uint64_t, srcElemNum);
TILING_DATA_FIELD_DEF(uint64_t, idxElemNum);
TILING_DATA_FIELD_DEF(uint64_t, resElemNum);
TILING_DATA_FIELD_DEF(uint64_t, tailElemNum);
TILING_DATA_FIELD_DEF(uint64_t, tailSize);
TILING_DATA_FIELD_DEF(uint64_t, elemNumPerBlock);
TILING_DATA_FIELD_DEF(uint64_t, idxNumPerCore);
TILING_DATA_FIELD_DEF(uint64_t, idxBatchNum);
TILING_DATA_FIELD_DEF(uint64_t, tailBatchNum);
TILING_DATA_FIELD_DEF(uint64_t, srcBatchNum);
TILING_DATA_FIELD_DEF(uint64_t, coreNumPerTail);
TILING_DATA_FIELD_DEF(uint64_t, leftSrcNumBigCore);
TILING_DATA_FIELD_DEF(uint64_t, leftSrcBigCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, leftSrcBatchNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ScatterMaxV1, ScatterMaxTilingDataV1)
REGISTER_TILING_DATA_CLASS(ScatterMaxArgmaxV1, ScatterMaxTilingDataV1)
}

#endif // SCATTER_MAX_TILING_V1_H
