/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef KNN_QUERY_TILING_H
#define KNN_QUERY_TILING_H

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"

namespace optiling {
/****************TilingData definition*****************/
BEGIN_TILING_DATA_DEF(KnnQueryTilingData)
TILING_DATA_FIELD_DEF(uint64_t, mTotal); // total query points m
TILING_DATA_FIELD_DEF(uint64_t, nTotal); // total source points n
TILING_DATA_FIELD_DEF(uint64_t, mPerCore); // query points per core: DivCeil(m, coreNum)
TILING_DATA_FIELD_DEF(uint64_t, batchNum); // number of batches b (<=512)
TILING_DATA_FIELD_DEF(uint64_t, nsample); // query k (<=128, heap capacity)
TILING_DATA_FIELD_DEF(uint64_t, queryGroupSize); // source-reuse group size: 1=per-point, >1=share loads (<=8)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(KnnQuery, KnnQueryTilingData)
} // namespace optiling

#endif // KNN_QUERY_TILING_H
