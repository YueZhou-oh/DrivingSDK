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

#ifndef SPARSE_INVERSE_CONV3D_TILING_H
#define SPARSE_INVERSE_CONV3D_TILING_H

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SparseInverseConv3dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, inChannel)
TILING_DATA_FIELD_DEF(uint32_t, kernelSize)
TILING_DATA_FIELD_DEF(uint32_t, moveLen)
TILING_DATA_FIELD_DEF(uint32_t, vectorCoreTask)
TILING_DATA_FIELD_DEF(uint32_t, vectorLastCoreTask)
TILING_DATA_FIELD_DEF(uint32_t, coreRepeatTimes)
TILING_DATA_FIELD_DEF(uint32_t, coreMoveLenTail)
TILING_DATA_FIELD_DEF(uint32_t, lastCoreRepeatTimes)
TILING_DATA_FIELD_DEF(uint32_t, lastCoreMoveLenTail)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SparseInverseConv3d, SparseInverseConv3dTilingData)

} // namespace optiling
#endif // SPARSE_INVERSE_CONV3D_TILING_H
