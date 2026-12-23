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

#include "knn_query_tiling.h"
#include "common/op_host/common.h"

#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
// Limits for the query engine; must match kernel-side capacities.
constexpr int64_t KNN_QUERY_COORD_DIM = 3; // xyz/new_xyz coord dim: (3, n)/(3, m)
constexpr uint64_t KNN_QUERY_MAX_NSAMPLE = 128;
constexpr uint64_t KNN_QUERY_MAX_BATCH_NUM = 512; // kernel offBuf single-slot capacity (512 int32)
constexpr uint64_t KNN_QUERY_MAX_INDEXABLE_POINTS = 0x7FFFFFFF; // int32 index limit 2^31-1
// (batch, query_group) source-reuse heuristic thresholds.
constexpr uint64_t KNN_QUERY_GROUP_MAX = 8; // max group size, bounded by 8KB UB heap budget
constexpr uint64_t KNN_QUERY_GROUP_MIN_QUERIES = 4; // require >=4 queries per batch on average
constexpr uint64_t KNN_QUERY_GROUP_MIN_POINTS = 2048; // require >=2048 points per batch on average
} // namespace

namespace optiling {
// Input/attr indices follow the standalone KnnQuery OpDef:
// xyz(0)=(3,n) source / new_xyz(1)=(3,m) query / offset(2)=(b,) source tail / new_offset(3)=(b,) query tail;
// attrs: is_from_knn(0) / k(1)=nsample / pad_start(2).
ge::graphStatus TilingForKnnQuery(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    const gert::RuntimeAttrs *attr = context->GetAttrs();
    CHECK_NULLPTR(attr);
    const int32_t *nsamplePtr = attr->GetAttrPointer<int32_t>(1);
    CHECK_NULLPTR(nsamplePtr);
    const bool *padStartPtr = attr->GetAttrPointer<bool>(2);
    const bool padStart = (padStartPtr == nullptr) ? false : *padStartPtr;
    const int32_t nsample = *nsamplePtr;

    auto xyzShape = context->GetInputShape(0); // (3, n)
    auto newXyzShape = context->GetInputShape(1); // (3, m)
    auto offsetShape = context->GetInputShape(2); // (b,)
    auto newOffsetShape = context->GetInputShape(3); // (b,)
    if (xyzShape == nullptr || newXyzShape == nullptr || offsetShape == nullptr || newOffsetShape == nullptr) {
        MX_DRIVING_LOGE("KnnQuery tiling: xyz/new_xyz/offset/new_offset must be all present.");
        return ge::GRAPH_FAILED;
    }
    const auto xyzOriginShape = xyzShape->GetOriginShape();
    const auto newXyzOriginShape = newXyzShape->GetOriginShape();
    const auto offsetOriginShape = offsetShape->GetOriginShape();
    const auto newOffsetOriginShape = newOffsetShape->GetOriginShape();
    if (xyzOriginShape.GetDimNum() != 2 || xyzOriginShape.GetDim(0) != KNN_QUERY_COORD_DIM ||
        newXyzOriginShape.GetDimNum() != 2 || newXyzOriginShape.GetDim(0) != KNN_QUERY_COORD_DIM) {
        MX_DRIVING_LOGE("KnnQuery tiling: xyz/new_xyz must be 2D (3, n)/(3, m).");
        return ge::GRAPH_FAILED;
    }
    if (offsetOriginShape.GetDimNum() != 1 || newOffsetOriginShape.GetDimNum() != 1) {
        MX_DRIVING_LOGE("KnnQuery tiling: offset/new_offset must be 1D.");
        return ge::GRAPH_FAILED;
    }
    // Point count is Dim(1): inputs are transposed-contiguous (3, n)/(3, m).
    // The Python facade accepts [N,3]/[M,3] and converts via t().contiguous() before tiling.
    uint64_t n = xyzOriginShape.GetDim(1);
    uint64_t m = newXyzOriginShape.GetDim(1);
    uint64_t b = offsetOriginShape.GetDim(0);
    if (newOffsetOriginShape.GetDim(0) != b) {
        MX_DRIVING_LOGE("KnnQuery tiling: offset and new_offset must have the same length.");
        return ge::GRAPH_FAILED;
    }
    // Hard contract for the query engine (kernel heap capacity / int32 indices): reject early.
    if (nsample < 1 || nsample > static_cast<int32_t>(KNN_QUERY_MAX_NSAMPLE)) {
        MX_DRIVING_LOGE("KnnQuery tiling: attr nsample must be in [1, 128], got %d.", nsample);
        return ge::GRAPH_FAILED;
    }
    if (m == 0) {
        MX_DRIVING_LOGE("KnnQuery tiling: empty new_xyz is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (b == 0) {
        MX_DRIVING_LOGE("KnnQuery tiling: empty offset is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (b > KNN_QUERY_MAX_BATCH_NUM) {
        MX_DRIVING_LOGE("KnnQuery tiling: batch num %lu exceeds limit %lu.", b, KNN_QUERY_MAX_BATCH_NUM);
        return ge::GRAPH_FAILED;
    }
    if (n > KNN_QUERY_MAX_INDEXABLE_POINTS) {
        MX_DRIVING_LOGE("KnnQuery tiling: point num %lu exceeds int32-indexable limit %lu (2^31-1).", n,
            KNN_QUERY_MAX_INDEXABLE_POINTS);
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        MX_DRIVING_LOGE("KnnQuery tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    // mPerCore uses plain ceil-division (no AlignUp8): each core runs a scalar point loop.
    uint64_t mPerCore = (m + coreNum - 1) / coreNum;
    uint64_t usedCoreNum = (m + mPerCore - 1) / mPerCore;
    context->SetBlockDim(usedCoreNum);
    // TilingKey: 1=query v1 (sentinel idx=-1) / 2=query v2 (pad_start, idx=batch start)
    context->SetTilingKey(padStart ? 2 : 1);

    // (batch, query_group) source reuse: consecutive queries in one batch share chunk loads.
    // Require avg queries >= 4 and avg points >= 2048 per batch; otherwise use G=1 (per-point path).
    uint64_t avgQueriesPerBatch = m / b;
    uint64_t avgPointsPerBatch = n / b;
    uint64_t queryGroupSize = 1;
    if (avgQueriesPerBatch >= KNN_QUERY_GROUP_MIN_QUERIES && avgPointsPerBatch >= KNN_QUERY_GROUP_MIN_POINTS) {
        queryGroupSize = KNN_QUERY_GROUP_MAX;
    }

    KnnQueryTilingData tilingData;
    tilingData.set_mTotal(m);
    tilingData.set_nTotal(n);
    tilingData.set_mPerCore(mPerCore);
    tilingData.set_batchNum(b);
    tilingData.set_nsample(static_cast<uint64_t>(nsample));
    tilingData.set_queryGroupSize(queryGroupSize);
    MX_DRIVING_LOGI(
        "KnnQuery tiling: m=%lu, n=%lu, b=%lu, nsample=%d, usedCoreNum=%lu, mPerCore=%lu, queryGroupSize=%lu.", m, n, b,
        nsample, usedCoreNum, mPerCore, queryGroupSize);

    ADD_TILING_DATA(context, tilingData);

    // Workspace: the query engine only needs the libapi size.
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InfershapeForKnnQuery(gert::InferShapeContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xyzShape = context->GetInputShape(0);
    const gert::Shape *newXyzShape = context->GetInputShape(1);
    gert::Shape *distShape = context->GetOutputShape(0);
    gert::Shape *idxShape = context->GetOutputShape(1);
    const gert::RuntimeAttrs *attr = context->GetAttrs();
    if ((xyzShape == nullptr) || (newXyzShape == nullptr) || (distShape == nullptr) || (idxShape == nullptr) ||
        (attr == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    const int32_t *kPtr = attr->GetAttrPointer<int32_t>(1);
    if (kPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Query inputs are 2D (3, n)/(3, m); outputs are (m, nsample) rows in ascending order.
    if ((xyzShape->GetDimNum() != 2) || (xyzShape->GetDim(0) != KNN_QUERY_COORD_DIM) ||
        (newXyzShape->GetDimNum() != 2) || (newXyzShape->GetDim(0) != KNN_QUERY_COORD_DIM)) {
        return ge::GRAPH_FAILED;
    }
    const int32_t k = *kPtr;
    if ((k < 1) || (k > 128)) {
        return ge::GRAPH_FAILED;
    }
    idxShape->SetDimNum(2);
    idxShape->SetDim(0, newXyzShape->GetDim(1));
    idxShape->SetDim(1, k);
    *distShape = *idxShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForKnnQuery(gert::InferDataTypeContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class KnnQuery : public OpDef {
  public:
    explicit KnnQuery(const char *name) : OpDef(name) {
        this->Input("xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // new_xyz carries the (3, m) query points; offset/new_offset are cumulative tails (b,) int32.
        this->Input("new_xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("new_offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // Retained for facade/contract compatibility with the dense knn op; the query kernel always
        // uses the 1e10 squared-distance sentinel, so this flag is a no-op for KnnQuery.
        this->Attr("is_from_knn").AttrType(REQUIRED).Bool();
        this->Attr("k").AttrType(REQUIRED).Int();
        // pad_start selects v1 (idx=-1) or v2 (batch start) sentinel. OPTIONAL with default false.
        this->Attr("pad_start").AttrType(OPTIONAL).Bool(false);
        this->Output("dist")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InfershapeForKnnQuery).SetInferDataType(ge::InferDataTypeForKnnQuery);
        this->AICore().SetTiling(optiling::TilingForKnnQuery);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend910b", aicore_config);
        this->AICore().AddConfig("ascend910_93", aicore_config);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

OP_ADD(KnnQuery);
} // namespace ops
