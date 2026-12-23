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

#ifndef TIK_TOOLS_TILING_H
#define TIK_TOOLS_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CalAnchorsHeadingTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, anchorsNum);
TILING_DATA_FIELD_DEF(uint32_t, seqLength);
TILING_DATA_FIELD_DEF(uint32_t, coreAnchorNumTask);
TILING_DATA_FIELD_DEF(uint32_t, taskMemAlignedByte);
TILING_DATA_FIELD_DEF(uint32_t, taskElemCountAligned);
TILING_DATA_FIELD_DEF(uint32_t, bigCoreCount);
TILING_DATA_FIELD_DEF(uint32_t, singleLoopTask);
TILING_DATA_FIELD_DEF(uint32_t, copyInDataBlockElemCountAligned);
TILING_DATA_FIELD_DEF(uint16_t, copyInLocalStride);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CalAnchorsHeading, CalAnchorsHeadingTilingData)
}
#endif // TIK_TOOLS_TILING_H
