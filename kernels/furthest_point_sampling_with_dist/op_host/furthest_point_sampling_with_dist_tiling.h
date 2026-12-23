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

#ifndef FURTHEST_POINT_SAMPLING_WITH_DIST_TILING_H
#define FURTHEST_POINT_SAMPLING_WITH_DIST_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FurthestPointSamplingWithDistTilingData)

TILING_DATA_FIELD_DEF(uint32_t, used_core_num)
TILING_DATA_FIELD_DEF(uint32_t, points_num)
TILING_DATA_FIELD_DEF(uint32_t, task_num)
TILING_DATA_FIELD_DEF(uint32_t, task_num_tail)
TILING_DATA_FIELD_DEF(uint32_t, n)
TILING_DATA_FIELD_DEF(uint32_t, batch_dist_offset)
TILING_DATA_FIELD_DEF(uint32_t, batch_idx_offset)
TILING_DATA_FIELD_DEF(uint32_t, part_ub)
TILING_DATA_FIELD_DEF(uint32_t, move_n_times)
TILING_DATA_FIELD_DEF(uint32_t, n_tail)
TILING_DATA_FIELD_DEF(uint32_t, id_move_len)
TILING_DATA_FIELD_DEF(uint32_t, repeat_id_times)
TILING_DATA_FIELD_DEF(uint32_t, id_tail)
TILING_DATA_FIELD_DEF(uint32_t, work_size)

END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(FurthestPointSamplingWithDist, FurthestPointSamplingWithDistTilingData)
} // namespace optiling

#endif // FURTHEST_POINT_SAMPLING_WITH_DIST_TILING_H
