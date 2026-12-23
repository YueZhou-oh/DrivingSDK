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

#ifndef SPARSE_CONV3D_TILING_H
#define SPARSE_CONV3D_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SparseConv3dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, coreTask)
TILING_DATA_FIELD_DEF(uint32_t, lastCoreTask)
TILING_DATA_FIELD_DEF(uint32_t, moveLen)
TILING_DATA_FIELD_DEF(uint32_t, repeatTimes)
TILING_DATA_FIELD_DEF(uint32_t, moveTail)
TILING_DATA_FIELD_DEF(uint32_t, lastRepeatTimes)
TILING_DATA_FIELD_DEF(uint32_t, lastMoveTail)
TILING_DATA_FIELD_DEF(uint32_t, kernelD)
TILING_DATA_FIELD_DEF(uint32_t, kernelH)
TILING_DATA_FIELD_DEF(uint32_t, kernelW)
TILING_DATA_FIELD_DEF(uint32_t, kernelSize)
TILING_DATA_FIELD_DEF(uint32_t, outfeatureB)
TILING_DATA_FIELD_DEF(uint32_t, outputDepth)
TILING_DATA_FIELD_DEF(uint32_t, outputHeight)
TILING_DATA_FIELD_DEF(uint32_t, outputWidth)
TILING_DATA_FIELD_DEF(uint32_t, strideDepth)
TILING_DATA_FIELD_DEF(uint32_t, strideHeight)
TILING_DATA_FIELD_DEF(uint32_t, strideWidth)
TILING_DATA_FIELD_DEF(uint32_t, paddingDepth)
TILING_DATA_FIELD_DEF(uint32_t, paddingHeight)
TILING_DATA_FIELD_DEF(uint32_t, paddingWidth)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(SparseConv3d, SparseConv3dTilingData)
}
#endif // SPARSE_CONV3D_TILING_H
