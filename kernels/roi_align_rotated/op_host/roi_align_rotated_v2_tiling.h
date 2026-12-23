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

#ifndef roi_align_rotated_v2_tiling_h
#define roi_align_rotated_v2_tiling_h
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RoiAlignRotatedV2TilingData)
TILING_DATA_FIELD_DEF(bool, aligned);
TILING_DATA_FIELD_DEF(bool, clockwise);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, rois_num_per_Lcore);
TILING_DATA_FIELD_DEF(uint32_t, rois_num_per_Score);
TILING_DATA_FIELD_DEF(uint32_t, Lcore_num);
TILING_DATA_FIELD_DEF(uint32_t, Score_num);
TILING_DATA_FIELD_DEF(uint32_t, input_buffer_size);
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
TILING_DATA_FIELD_DEF(uint32_t, batch_size);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, channels_aligned);
TILING_DATA_FIELD_DEF(uint32_t, input_h);
TILING_DATA_FIELD_DEF(uint32_t, input_w);
TILING_DATA_FIELD_DEF(uint32_t, rois_num_aligned);
TILING_DATA_FIELD_DEF(uint32_t, tail_num);
TILING_DATA_FIELD_DEF(float, spatial_scale);
TILING_DATA_FIELD_DEF(int32_t, sampling_ratio);
TILING_DATA_FIELD_DEF(int32_t, pooled_height);
TILING_DATA_FIELD_DEF(int32_t, pooled_width);
TILING_DATA_FIELD_DEF(uint64_t, ub_total_size);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiAlignRotatedV2, RoiAlignRotatedV2TilingData)
}
#endif
