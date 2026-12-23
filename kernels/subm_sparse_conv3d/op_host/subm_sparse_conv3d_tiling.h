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

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SubmSparseConv3dTilingData)
TILING_DATA_FIELD_DEF(uint64_t, core_used);
TILING_DATA_FIELD_DEF(uint64_t, core_data);
TILING_DATA_FIELD_DEF(uint64_t, copy_loop);
TILING_DATA_FIELD_DEF(uint64_t, copy_tail);
TILING_DATA_FIELD_DEF(uint64_t, last_copy_loop);
TILING_DATA_FIELD_DEF(uint64_t, last_copy_tail);
TILING_DATA_FIELD_DEF(uint64_t, inchannel);
TILING_DATA_FIELD_DEF(uint64_t, outchannel);
TILING_DATA_FIELD_DEF(uint64_t, indices_number);
TILING_DATA_FIELD_DEF(uint64_t, feature_map_size);
TILING_DATA_FIELD_DEF(uint64_t, available_ub_size);
TILING_DATA_FIELD_DEF(uint64_t, batch_size);
TILING_DATA_FIELD_DEF(uint64_t, K0);
TILING_DATA_FIELD_DEF(uint64_t, K1);
TILING_DATA_FIELD_DEF(uint64_t, K2);
TILING_DATA_FIELD_DEF(float, H);
TILING_DATA_FIELD_DEF(float, W);
TILING_DATA_FIELD_DEF(float, D);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SubmSparseConv3d, SubmSparseConv3dTilingData)
}
#endif // ADD_CUSTOM_TILING_H
