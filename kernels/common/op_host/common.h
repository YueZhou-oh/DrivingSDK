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

#ifndef COMMON_H
#define COMMON_H

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"

inline std::map<ge::DataType, uint64_t> kDataSizeMap = {
    {ge::DT_FLOAT, sizeof(float)}, {ge::DT_INT32, sizeof(int32_t)}, {ge::DT_INT64, sizeof(int64_t)}};

/**
 * if b is 0, return a
 */
template <typename T> inline T DivCeil(T a, T b) {
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

/**
 * if b is 0, return 0
 */
template <typename T> inline T CeilAlign(T a, T b) {
    if (b == 0) {
        return 0;
    }
    return DivCeil(a, b) * b;
}

/**
 * if b is 0, return a
 */
template <typename T> inline T DivFloor(T a, T b) { return b == 0 ? a : a / b; }

/**
 * if b is 0, return 0
 */
template <typename T> inline T FloorAlign(T a, T b) { return b == 0 ? 0 : a / b * b; }

#endif // COMMON_H
