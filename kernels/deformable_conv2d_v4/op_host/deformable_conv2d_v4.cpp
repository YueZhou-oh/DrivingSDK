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
#include "deformable_conv2d_v4_tiling.h"
#include <cstdint>
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint8_t INPUT_X_INDEX = 0;
constexpr uint8_t INPUT_OFFSET_INDEX = 1;
constexpr uint8_t OUTPUT_Y_INDEX = 0;
constexpr uint8_t DIM_ZERO = 0;
constexpr uint8_t DIM_ONE = 1;
constexpr uint8_t DIM_TWO = 2;
constexpr uint8_t DIM_THREE = 3;
constexpr uint8_t ND_DIM_SIZE = 4;

constexpr uint8_t ATTR_KERNEL_SIZE = 0;
constexpr uint8_t ATTR_STRIDE = 1;
constexpr uint8_t ATTR_PADDING = 2;
constexpr uint8_t ATTR_DILATION = 3;
constexpr uint8_t ATTR_GROUP = 4;
constexpr uint8_t ATTR_GROUP_CHANNELS = 5;
constexpr uint8_t ATTR_OFFSET_SCALE = 6;
constexpr uint8_t ATTR_REMOVE_CENTER = 7;
constexpr uint8_t ATTR_SOFTMAX = 8;

constexpr uint64_t FP32_ALIGN_ELEMENTS = 8;
constexpr uint64_t MAX_GROUP_CHANNELS = 512;
constexpr uint64_t MAX_KERNEL_POINTS = 225;
constexpr uint64_t UB_RESERVE_BYTES = 8 * 1024;
constexpr uint64_t CORNERS_PER_POINT = 4;
constexpr uint64_t VECTOR_ALIGN_ELEMENTS = 64;
constexpr uint64_t KERNEL_META_SLOTS = 2;
constexpr uint64_t RECORD_META_SLOTS = 15;
constexpr uint64_t COMPACT_META_SLOTS = 2;
constexpr uint64_t MAX_FP32_EXACT_INT = 1ULL << 24;
// tile 固定链（元数据/softmax/头尾搬运）与批固定开销（握手/权重广播/归约）的实测量级比
constexpr uint64_t TILE_COST_WEIGHT = 50;
constexpr uint64_t BATCH_COST_WEIGHT = 4;
}

namespace optiling {
ge::graphStatus TilingForDeformableConv2dV4(gert::TilingContext *context) {
    CHECK_NULLPTR(context);

    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aivNum = platformInfo.GetCoreNumAiv();
    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubBudgetBytes = 0;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBudgetBytes);
    if (ubBudgetBytes <= UB_RESERVE_BYTES) {
        return ge::GRAPH_FAILED;
    }

    const auto xShapePtr = context->GetInputShape(INPUT_X_INDEX);
    const auto offsetShapePtr = context->GetInputShape(INPUT_OFFSET_INDEX);
    CHECK_NULLPTR(xShapePtr);
    CHECK_NULLPTR(offsetShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    auto offsetShape = offsetShapePtr->GetStorageShape();

    if (xShape.GetDimNum() != ND_DIM_SIZE || offsetShape.GetDimNum() != ND_DIM_SIZE) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t n = xShape.GetDim(DIM_ZERO);
    const uint64_t hIn = xShape.GetDim(DIM_ONE);
    const uint64_t wIn = xShape.GetDim(DIM_TWO);
    if (hIn > MAX_FP32_EXACT_INT || wIn > MAX_FP32_EXACT_INT) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t c = xShape.GetDim(DIM_THREE);
    const uint64_t offsetBatch = offsetShape.GetDim(DIM_ZERO);
    const uint64_t hOut = offsetShape.GetDim(DIM_ONE);
    const uint64_t wOut = offsetShape.GetDim(DIM_TWO);
    const uint64_t paddedOffsetDim = offsetShape.GetDim(DIM_THREE);

    if (n == 0 || hIn == 0 || wIn == 0 || c == 0 || hOut == 0 || wOut == 0) {
        return ge::GRAPH_FAILED;
    }
    if (hIn > static_cast<uint64_t>(INT32_MAX) / wIn || hIn * wIn > static_cast<uint64_t>(INT32_MAX) / c) {
        return ge::GRAPH_FAILED;
    }
    if (n > static_cast<uint64_t>(INT32_MAX) / (hIn * wIn * c)) {
        return ge::GRAPH_FAILED;
    }
    if (n > UINT32_MAX || hIn > UINT32_MAX || wIn > UINT32_MAX || c > UINT32_MAX || hOut > UINT32_MAX ||
        wOut > UINT32_MAX || paddedOffsetDim > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (offsetBatch != n) {
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const auto *kernelSizePtr = attrsPtr->GetListInt(ATTR_KERNEL_SIZE);
    const auto *stridePtr = attrsPtr->GetListInt(ATTR_STRIDE);
    const auto *paddingPtr = attrsPtr->GetListInt(ATTR_PADDING);
    const auto *dilationPtr = attrsPtr->GetListInt(ATTR_DILATION);
    const auto *groupPtr = attrsPtr->GetInt(ATTR_GROUP);
    const auto *groupChannelsPtr = attrsPtr->GetInt(ATTR_GROUP_CHANNELS);
    const float *offsetScalePtr = attrsPtr->GetAttrPointer<float>(ATTR_OFFSET_SCALE);
    const auto *removeCenterPtr = attrsPtr->GetBool(ATTR_REMOVE_CENTER);
    const auto *softmaxPtr = attrsPtr->GetBool(ATTR_SOFTMAX);
    CHECK_NULLPTR(kernelSizePtr);
    CHECK_NULLPTR(stridePtr);
    CHECK_NULLPTR(paddingPtr);
    CHECK_NULLPTR(dilationPtr);
    CHECK_NULLPTR(groupPtr);
    CHECK_NULLPTR(groupChannelsPtr);
    CHECK_NULLPTR(offsetScalePtr);
    CHECK_NULLPTR(removeCenterPtr);
    CHECK_NULLPTR(softmaxPtr);

    if (kernelSizePtr->GetSize() != 2 || stridePtr->GetSize() != 2 || paddingPtr->GetSize() != 2 ||
        dilationPtr->GetSize() != 2) {
        return ge::GRAPH_FAILED;
    }
    auto kernelSize = kernelSizePtr->GetData();
    auto stride = stridePtr->GetData();
    auto padding = paddingPtr->GetData();
    auto dilation = dilationPtr->GetData();
    const int64_t group = *groupPtr;
    const int64_t groupChannels = *groupChannelsPtr;
    if (kernelSize[0] <= 0 || kernelSize[1] <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (kernelSize[0] > static_cast<int64_t>(MAX_KERNEL_POINTS) ||
        kernelSize[1] > static_cast<int64_t>(MAX_KERNEL_POINTS)) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t kH = static_cast<uint64_t>(kernelSize[0]);
    const uint64_t kW = static_cast<uint64_t>(kernelSize[1]);
    const uint64_t effectiveK = kH * kW - (*removeCenterPtr ? 1 : 0);

    if (effectiveK == 0) {
        return ge::GRAPH_FAILED;
    }

    if (kH * kW > MAX_KERNEL_POINTS) {
        return ge::GRAPH_FAILED;
    }
    if (group > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (stride[0] <= 0 || stride[1] <= 0 || dilation[0] <= 0 || dilation[1] <= 0 || stride[0] > INT32_MAX ||
        stride[1] > INT32_MAX || dilation[0] > INT32_MAX || dilation[1] > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (group <= 0 || groupChannels <= 0 || group > UINT32_MAX || groupChannels > MAX_GROUP_CHANNELS) {
        return ge::GRAPH_FAILED;
    }
    if (c != static_cast<uint64_t>(group) * static_cast<uint64_t>(groupChannels)) {
        return ge::GRAPH_FAILED;
    }
    if (padding[0] < INT32_MIN || padding[0] > INT32_MAX || padding[1] < INT32_MIN || padding[1] > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    const int64_t availableH =
        static_cast<int64_t>(hIn) + 2 * padding[0] - (dilation[0] * static_cast<int64_t>(kH - 1) + 1);
    const int64_t availableW =
        static_cast<int64_t>(wIn) + 2 * padding[1] - (dilation[1] * static_cast<int64_t>(kW - 1) + 1);
    if (availableH < 0 || availableW < 0) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t requiredOffsetDim =
        ((static_cast<uint64_t>(group) * effectiveK * 3 + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) *
        FP32_ALIGN_ELEMENTS;
    if (paddedOffsetDim != requiredOffsetDim) {
        return ge::GRAPH_FAILED;
    }

    const int64_t expectedH = availableH / stride[0] + 1;
    const int64_t expectedW = availableW / stride[1] + 1;
    if (expectedH <= 0 || expectedW <= 0 || hOut != static_cast<uint64_t>(expectedH) ||
        wOut != static_cast<uint64_t>(expectedW)) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t dAlign =
        ((static_cast<uint64_t>(groupChannels) + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    const uint64_t maskAligned = ((effectiveK + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    if (group * maskAligned / FP32_ALIGN_ELEMENTS > UINT8_MAX) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t rawOffsetStride = paddedOffsetDim + FP32_ALIGN_ELEMENTS;

    DeformableConv2dV4TilingData tilingData;
    if (n > UINT32_MAX / hOut) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t taskBatchProduct = n * hOut;
    if (taskBatchProduct > UINT32_MAX / wOut) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalTasks64 = taskBatchProduct * wOut;
    if (totalTasks64 > UINT32_MAX || totalTasks64 > MAX_FP32_EXACT_INT) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t vecAligned =
        ((maskAligned + VECTOR_ALIGN_ELEMENTS - 1) / VECTOR_ALIGN_ELEMENTS) * VECTOR_ALIGN_ELEMENTS;
    const uint64_t metaBytes = KERNEL_META_SLOTS * vecAligned * sizeof(float);
    const uint64_t availableBytes = ubBudgetBytes - UB_RESERVE_BYTES;

    const auto alignUp = [](uint64_t value, uint64_t alignment) {
        return (value + alignment - 1) / alignment * alignment;
    };
    const uint64_t minimumBytesPerTask =
        (rawOffsetStride + group * (2 * maskAligned + (RECORD_META_SLOTS + 4) * effectiveK + dAlign)) * sizeof(float);

    // 精确模拟 kernel InitBuffer 的 UB 占用;T 是 taskTileNum,N 是采样批宽
    // fwdBatchNum(8 的倍数,广播源对齐由它保证)。无双平面守卫,双维单调。
    // mask 平面/rc·mA 索引表仅 softmax 形态分配(非 softmax 走紧凑 mask 直采)。
    const uint64_t maskPlaneElems = *softmaxPtr ? 1 : 0;
    const auto tileBytes = [&](uint64_t taskTile, uint64_t fwdBatchNum, uint64_t softmaxTmpBytes) {
        const uint64_t recordCount = taskTile * group;
        const uint64_t recordMetaStride = alignUp(recordCount * effectiveK, VECTOR_ALIGN_ELEMENTS);
        const uint64_t maskPlane = maskPlaneElems * recordCount * maskAligned;

        return softmaxTmpBytes + taskTile * rawOffsetStride * sizeof(float) +
            (maskPlane + 2 * recordMetaStride) * sizeof(uint32_t) + (2 * recordMetaStride + maskPlane) * sizeof(float) +
            2 * fwdBatchNum * CORNERS_PER_POINT * dAlign * sizeof(float) + metaBytes +
            RECORD_META_SLOTS * recordMetaStride * sizeof(float) + recordCount * dAlign * sizeof(float);
    };

    // N_s(采样批宽)可行 ⟺ tileBytes(ceil(N_s/(G·eK)), N_s) ≤ avail(批内样本须有任务可装)。
    // N_s ≤ 255·eK:批内完整 record 数受 uint8 repeatTimes 限制。
    const uint64_t samplesPerTask = group * effectiveK;
    const auto maxFwdBatchNum = [&](uint64_t softmaxTmpBytes) {
        uint64_t low = 0;
        uint64_t high = 255 * effectiveK / FP32_ALIGN_ELEMENTS * FP32_ALIGN_ELEMENTS;
        while (low < high) {
            const uint64_t middle8 = (low + high + 8) / 16 * 8;
            const uint64_t taskMin = (middle8 + samplesPerTask - 1) / samplesPerTask;
            if (middle8 <= 255 * effectiveK && tileBytes(taskMin, middle8, softmaxTmpBytes) <= availableBytes) {
                low = middle8;
            } else {
                high = middle8 - 8;
            }
        }
        return low;
    };

    const auto maxTaskTile = [&](uint64_t fwdBatchNum, uint64_t softmaxTmpBytes) {
        uint64_t low = 0;
        uint64_t high = totalTasks64;
        while (low < high) {
            const uint64_t middle = low + (high - low + 1) / 2;
            if (tileBytes(middle, fwdBatchNum, softmaxTmpBytes) <= availableBytes) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        return low;
    };

    uint64_t softmaxTmpBytes = 0;
    if (*softmaxPtr) {
        const uint64_t linearTaskLimit = availableBytes / minimumBytesPerTask;
        const uint64_t softmaxUpperTile = totalTasks64 < linearTaskLimit ? totalTasks64 : linearTaskLimit;
        if (softmaxUpperTile == 0 || softmaxUpperTile > UINT64_MAX / group) {
            return ge::GRAPH_FAILED;
        }
        ge::Shape softmaxUpperShape(
            {static_cast<int64_t>(softmaxUpperTile * group), static_cast<int64_t>(maskAligned)});
        softmaxTmpBytes = AscendC::GetSoftMaxMaxTmpSize(softmaxUpperShape, sizeof(float), false);
    }

    // 采样域联合选型:8 步进全档扫描 N_s,每档 T 取 UB 内最大,按 tile 数与
    // 批数的成本权重取谷(N 优先最大化会把 T 挤到个位数,tile 固定链被放大)。
    // 无整除约束——批切 record 由 kernel 归约的跨界累加处理。
    const uint32_t blockDim =
        totalTasks64 < static_cast<uint64_t>(aivNum) ? static_cast<uint32_t>(totalTasks64) : aivNum;
    const uint32_t avgTasks = static_cast<uint32_t>(totalTasks64) / blockDim;
    const uint32_t remainTasks = static_cast<uint32_t>(totalTasks64) % blockDim;
    const uint64_t maxTasksPerCore = avgTasks + (remainTasks > 0 ? 1 : 0);
    const uint64_t minTileForBatch = (8 + samplesPerTask - 1) / samplesPerTask;
    const uint64_t taskTileCap = maxTasksPerCore > minTileForBatch ? maxTasksPerCore : minTileForBatch;
    const auto tileCountOf = [&](uint64_t tile) {
        const uint64_t bigTiles = (static_cast<uint64_t>(avgTasks) + 1 + tile - 1) / tile;
        const uint64_t smallTiles = (static_cast<uint64_t>(avgTasks) + tile - 1) / tile;
        return remainTasks * bigTiles + (blockDim - remainTasks) * smallTiles;
    };
    const uint64_t fwdBatchLimit = maxFwdBatchNum(softmaxTmpBytes);
    if (fwdBatchLimit == 0 || totalTasks64 > UINT64_MAX / samplesPerTask) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalSamples = totalTasks64 * samplesPerTask;
    uint64_t fwdBatchNum64 = 0;
    uint64_t bestCost = UINT64_MAX;
    for (uint64_t candidate = 8; candidate <= fwdBatchLimit; candidate += 8) {
        uint64_t tile = maxTaskTile(candidate, softmaxTmpBytes);
        if (tile > taskTileCap) {
            tile = taskTileCap;
        }
        if (tile == 0 || tile * samplesPerTask < candidate) {
            continue;
        }
        const uint64_t cost =
            tileCountOf(tile) * TILE_COST_WEIGHT + (totalSamples + candidate - 1) / candidate * BATCH_COST_WEIGHT;
        if (cost < bestCost) {
            bestCost = cost;
            fwdBatchNum64 = candidate;
        }
    }
    if (fwdBatchNum64 == 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t taskTile64 = maxTaskTile(fwdBatchNum64, softmaxTmpBytes);
    if (taskTile64 == 0 || taskTile64 > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (taskTile64 > taskTileCap) {
        taskTile64 = taskTileCap;
    }
    if (*softmaxPtr) {
        const uint64_t recordCount = taskTile64 * group;
        ge::Shape softmaxShape({static_cast<int64_t>(recordCount), static_cast<int64_t>(maskAligned)});
        AscendC::SoftMaxTilingFunc(
            softmaxShape, sizeof(float), static_cast<uint32_t>(softmaxTmpBytes), tilingData.softmaxTiling);
    }
    const uint32_t taskTileNum = static_cast<uint32_t>(taskTile64);
    const uint32_t sampleBatchNum = static_cast<uint32_t>(fwdBatchNum64);

    context->SetBlockDim(blockDim);

    context->SetTilingKey(*softmaxPtr ? 1 : 0);
    tilingData.set_n(n);
    tilingData.set_c(c);
    tilingData.set_hIn(hIn);
    tilingData.set_wIn(wIn);
    tilingData.set_hOut(hOut);
    tilingData.set_wOut(wOut);
    tilingData.set_paddedOffsetDim(paddedOffsetDim);
    tilingData.set_kH(kH);
    tilingData.set_kW(kW);
    tilingData.set_padH(padding[0]);
    tilingData.set_padW(padding[1]);
    tilingData.set_strideH(stride[0]);
    tilingData.set_strideW(stride[1]);
    tilingData.set_dilationH(dilation[0]);
    tilingData.set_dilationW(dilation[1]);
    tilingData.set_group(group);
    tilingData.set_groupChannels(groupChannels);
    tilingData.set_offsetScale(*offsetScalePtr);
    tilingData.set_removeCenter(*removeCenterPtr);
    tilingData.set_coreCount(blockDim);
    tilingData.set_avgTasks(avgTasks);
    tilingData.set_bigCoreCount(remainTasks);
    tilingData.set_taskTileNum(taskTileNum);
    tilingData.set_sampleBatchNum(sampleBatchNum);
    ADD_TILING_DATA(context, tilingData);

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(workspaceSizes);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShapeForDeformableConv2dV4(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    const gert::Shape *xShape = context->GetInputShape(INPUT_X_INDEX);
    const gert::Shape *offsetShape = context->GetInputShape(INPUT_OFFSET_INDEX);
    if (xShape == nullptr || offsetShape == nullptr || xShape->GetDimNum() != ND_DIM_SIZE ||
        offsetShape->GetDimNum() != ND_DIM_SIZE) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDim(DIM_ZERO) != offsetShape->GetDim(DIM_ZERO)) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = {xShape->GetDim(DIM_ZERO), offsetShape->GetDim(DIM_ONE), offsetShape->GetDim(DIM_TWO),
        xShape->GetDim(DIM_THREE)};
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDeformableConv2dV4(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(OUTPUT_Y_INDEX, context->GetInputDataType(INPUT_X_INDEX));
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class DeformableConv2dV4 : public OpDef { // 保持图内类名/算子名不变，便于替换原文件。
  public:
    explicit DeformableConv2dV4(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("kernel_size").ListInt(); // 属性注册顺序不可改变。
        this->Attr("stride").ListInt();
        this->Attr("padding").ListInt();
        this->Attr("dilation").ListInt();
        this->Attr("group").Int();
        this->Attr("group_channels").Int();
        this->Attr("offset_scale").AttrType(REQUIRED).Float();
        this->Attr("remove_center").AttrType(REQUIRED).Bool();
        this->Attr("softmax").AttrType(REQUIRED).Bool();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeForDeformableConv2dV4)
            .SetInferDataType(ge::InferDataTypeForDeformableConv2dV4);
        this->AICore().SetTiling(optiling::TilingForDeformableConv2dV4);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(DeformableConv2dV4); // 注册修复版。不要与原 host 同时构建。
}
