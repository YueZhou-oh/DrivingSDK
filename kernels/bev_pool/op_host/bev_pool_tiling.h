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

#ifndef BEV_POOL_TILING_H
#define BEV_POOL_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BEVPoolTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, stride0)
TILING_DATA_FIELD_DEF(uint64_t, stride1)
TILING_DATA_FIELD_DEF(uint64_t, stride2)
TILING_DATA_FIELD_DEF(uint64_t, stride3)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(BEVPool, BEVPoolTilingData)
REGISTER_TILING_DATA_CLASS(BEVPoolGrad, BEVPoolTilingData)
REGISTER_TILING_DATA_CLASS(BEVPoolV2, BEVPoolTilingData)
REGISTER_TILING_DATA_CLASS(BEVPoolV2Grad, BEVPoolTilingData)
} // namespace optiling
#endif // BEV_POOL_TILING_H
