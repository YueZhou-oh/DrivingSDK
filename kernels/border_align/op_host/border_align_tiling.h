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

#ifndef border_align_tiling_h
#define border_align_tiling_h
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BorderAlignTilingData)
TILING_DATA_FIELD_DEF(uint32_t, roisNumPerLcore);
TILING_DATA_FIELD_DEF(uint32_t, roisNumPerScore);
TILING_DATA_FIELD_DEF(uint32_t, lcoreNum);
TILING_DATA_FIELD_DEF(uint32_t, scoreNum);
TILING_DATA_FIELD_DEF(uint32_t, inputBufferSize);
TILING_DATA_FIELD_DEF(uint32_t, roisBufferSize);
TILING_DATA_FIELD_DEF(uint32_t, roisNumPerLoop);
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, inputH);
TILING_DATA_FIELD_DEF(uint32_t, inputW);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, moveInLength);
TILING_DATA_FIELD_DEF(uint32_t, moveOutLength);
TILING_DATA_FIELD_DEF(uint32_t, roisNumAligned);
TILING_DATA_FIELD_DEF(uint32_t, tailNum);
TILING_DATA_FIELD_DEF(int32_t, pooledSize);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BorderAlign, BorderAlignTilingData)
}
#endif
