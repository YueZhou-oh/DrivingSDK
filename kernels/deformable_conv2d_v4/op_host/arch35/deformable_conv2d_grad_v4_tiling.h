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

#ifndef DEFORMABLE_CONV2D_GRAD_V4_ARCH35_TILING_H
#define DEFORMABLE_CONV2D_GRAD_V4_ARCH35_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DeformableConv2dGradV4TilingData)
TILING_DATA_FIELD_DEF(uint32_t, c)
TILING_DATA_FIELD_DEF(uint32_t, hIn)
TILING_DATA_FIELD_DEF(uint32_t, wIn)
TILING_DATA_FIELD_DEF(uint32_t, wOut)
TILING_DATA_FIELD_DEF(uint32_t, paddedOffsetDim)
TILING_DATA_FIELD_DEF(uint32_t, kH)
TILING_DATA_FIELD_DEF(uint32_t, kW)
TILING_DATA_FIELD_DEF(int32_t, padH)
TILING_DATA_FIELD_DEF(int32_t, padW)
TILING_DATA_FIELD_DEF(int32_t, strideH)
TILING_DATA_FIELD_DEF(int32_t, strideW)
TILING_DATA_FIELD_DEF(int32_t, dilationH)
TILING_DATA_FIELD_DEF(int32_t, dilationW)
TILING_DATA_FIELD_DEF(uint32_t, group)
TILING_DATA_FIELD_DEF(uint32_t, groupChannels)
TILING_DATA_FIELD_DEF(float, offsetScale)
TILING_DATA_FIELD_DEF(bool, removeCenter)
TILING_DATA_FIELD_DEF(uint32_t, effectiveK)
TILING_DATA_FIELD_DEF(uint32_t, centerIndex)
TILING_DATA_FIELD_DEF(int32_t, halfW)
TILING_DATA_FIELD_DEF(int32_t, halfH)
TILING_DATA_FIELD_DEF(uint32_t, featureMapSize)
TILING_DATA_FIELD_DEF(uint32_t, batchImageSize)
TILING_DATA_FIELD_DEF(uint32_t, rowStride)
TILING_DATA_FIELD_DEF(uint32_t, offsetValidLength)
TILING_DATA_FIELD_DEF(uint32_t, recordCount)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(DeformableConv2dGradV4, DeformableConv2dGradV4TilingData)
}

#endif
