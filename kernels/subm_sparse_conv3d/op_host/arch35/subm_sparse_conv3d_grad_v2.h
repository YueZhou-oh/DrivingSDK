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

#ifndef SUMB_SPARSE_CONV3D_GRAD_V2_TILING_H
#define SUMB_SPARSE_CONV3D_GRAD_V2_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SubmConv3dGradV2TillingData)
TILING_DATA_FIELD_DEF(bool, allowHf32);
TILING_DATA_FIELD_DEF(int32_t, k0);
TILING_DATA_FIELD_DEF(int32_t, k1);
TILING_DATA_FIELD_DEF(int32_t, k2);
TILING_DATA_FIELD_DEF(int32_t, inChannels);
TILING_DATA_FIELD_DEF(int32_t, outChannels);
TILING_DATA_FIELD_DEF(int32_t, coreTaskCount);
TILING_DATA_FIELD_DEF(int32_t, bigCoreCount);
TILING_DATA_FIELD_DEF(int32_t, singleLoopTask);
TILING_DATA_FIELD_DEF(int64_t, totalTaskCount);
TILING_DATA_FIELD_DEF(int32_t, intSpaceNum);
TILING_DATA_FIELD_DEF(int32_t, processNumPerStep);
TILING_DATA_FIELD_DEF(int32_t, innerLoopTask);
TILING_DATA_FIELD_DEF(int32_t, bufferNum);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, featureMatmulTilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, weightMatmulTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SubmSparseConv3dGradV2, SubmConv3dGradV2TillingData)
} // namespace optiling
#endif
