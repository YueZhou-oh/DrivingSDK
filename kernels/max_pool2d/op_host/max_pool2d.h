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

#ifndef MAX_POOL2D_TILING_H
#define MAX_POOL2D_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MaxPool2dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, channel)
TILING_DATA_FIELD_DEF(uint32_t, inHeight)
TILING_DATA_FIELD_DEF(uint32_t, inWidth)
TILING_DATA_FIELD_DEF(uint32_t, outHeight)
TILING_DATA_FIELD_DEF(uint32_t, outWidth)
TILING_DATA_FIELD_DEF(uint32_t, coreNum)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaxPool2d, MaxPool2dTilingData)
} // namespace optiling
#endif // MAX_POOL2D_TILING_H
