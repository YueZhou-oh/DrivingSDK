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
constexpr uint64_t UB_RESERVE_BYTES = 16 * 1024;
constexpr uint64_t VECTOR_ALIGN_ELEMENTS = 64;
constexpr uint64_t KERNEL_META_SLOTS = 3;
constexpr uint64_t TASK_META_SLOTS = 3;
constexpr uint64_t COMPACT_META_SLOTS = 2;
constexpr uint64_t MAX_EXACT_VECTOR_TASKS = 1ULL << 24;
constexpr uint64_t SIMT_DCACHE_BYTES = 128 * 1024;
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
    if (ubBudgetBytes <= UB_RESERVE_BYTES + SIMT_DCACHE_BYTES) {
        return ge::GRAPH_FAILED;
    }
    ubBudgetBytes -= SIMT_DCACHE_BYTES;
    context->SetLocalMemorySize(ubBudgetBytes);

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
    const uint64_t c = xShape.GetDim(DIM_THREE);
    const uint64_t offsetBatch = offsetShape.GetDim(DIM_ZERO);
    const uint64_t hOut = offsetShape.GetDim(DIM_ONE);
    const uint64_t wOut = offsetShape.GetDim(DIM_TWO);
    const uint64_t paddedOffsetDim = offsetShape.GetDim(DIM_THREE);

    if (n == 0 || hIn == 0 || wIn == 0 || c == 0) {
        return ge::GRAPH_FAILED;
    }
    if (hIn > static_cast<uint64_t>(INT32_MAX) / wIn || hIn * wIn > static_cast<uint64_t>(INT32_MAX) / c) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t batchImageElements = hIn * wIn * c;
    if (n > static_cast<uint64_t>(INT32_MAX) / batchImageElements) {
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

    if (kH * kW > MAX_KERNEL_POINTS) {
        return ge::GRAPH_FAILED;
    }
    if (effectiveK == 0) {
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

    const uint64_t maskAligned = ((effectiveK + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    const uint64_t rawOffsetStride = paddedOffsetDim;

    DeformableConv2dV4TilingData tilingData;
    if (n > UINT32_MAX / hOut) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t taskBatchProduct = n * hOut;
    if (taskBatchProduct > UINT32_MAX / wOut) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalTasks64 = taskBatchProduct * wOut;
    if (totalTasks64 > UINT32_MAX || totalTasks64 > MAX_EXACT_VECTOR_TASKS) {
        return ge::GRAPH_FAILED;
    }
    if (totalTasks64 > static_cast<uint64_t>(INT32_MAX) / c) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t splitBytesPerRecord = (3 + COMPACT_META_SLOTS) * maskAligned * sizeof(float);
    const uint64_t vecAligned =
        ((maskAligned + VECTOR_ALIGN_ELEMENTS - 1) / VECTOR_ALIGN_ELEMENTS) * VECTOR_ALIGN_ELEMENTS;
    const uint64_t metaBytes = KERNEL_META_SLOTS * vecAligned * sizeof(float);
    const uint64_t taskMetaBytes = TASK_META_SLOTS * vecAligned * sizeof(float);
    const uint64_t availableBytes = ubBudgetBytes - UB_RESERVE_BYTES;

    const uint64_t splitBytesPerTask = group * splitBytesPerRecord + rawOffsetStride * sizeof(float);

    const uint64_t metadataTailBytes = (3 + COMPACT_META_SLOTS) * VECTOR_ALIGN_ELEMENTS * sizeof(float);
    const uint64_t fixedBytes = metaBytes + taskMetaBytes + metadataTailBytes;

    const auto maxTileByBudget = [&](uint64_t fixedBytes, uint64_t linearBytesPerTask) {
        if (fixedBytes >= availableBytes || linearBytesPerTask == 0) {
            return uint64_t{0};
        }
        const uint64_t remainBytes = availableBytes - fixedBytes;
        if (linearBytesPerTask > remainBytes) {
            return uint64_t{0};
        }
        const uint64_t linearLimit = remainBytes / linearBytesPerTask;
        const uint64_t tileLimit = totalTasks64 < linearLimit ? totalTasks64 : linearLimit;
        return tileLimit;
    };

    const uint64_t softmaxUpperTile = maxTileByBudget(fixedBytes, splitBytesPerTask);
    if (softmaxUpperTile == 0) {
        return ge::GRAPH_FAILED;
    }
    if (softmaxUpperTile > UINT64_MAX / group) {
        return ge::GRAPH_FAILED;
    }
    uint64_t softmaxTmpBytes = 0;
    if (*softmaxPtr) {
        ge::Shape softmaxUpperShape(
            {static_cast<int64_t>(softmaxUpperTile * group), static_cast<int64_t>(maskAligned)});
        softmaxTmpBytes = AscendC::GetSoftMaxMaxTmpSize(softmaxUpperShape, sizeof(float), false);
    }

    const uint64_t batchIndependentBytes = metaBytes + taskMetaBytes + metadataTailBytes + softmaxTmpBytes;
    const uint64_t budgetTaskTile64 = maxTileByBudget(batchIndependentBytes, splitBytesPerTask);
    const uint64_t taskTile64 = budgetTaskTile64 < vecAligned ? budgetTaskTile64 : vecAligned;
    if (taskTile64 == 0 || taskTile64 > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (*softmaxPtr) {
        const uint64_t recordCount = taskTile64 * group;
        ge::Shape softmaxShape({static_cast<int64_t>(recordCount), static_cast<int64_t>(maskAligned)});
        AscendC::SoftMaxTilingFunc(
            softmaxShape, sizeof(float), static_cast<uint32_t>(softmaxTmpBytes), tilingData.softmaxTiling);
    }
    const uint32_t taskTileNum = static_cast<uint32_t>(taskTile64);

    const uint32_t totalTasks = static_cast<uint32_t>(totalTasks64);
    const uint32_t blockDim = totalTasks < aivNum ? totalTasks : aivNum;
    context->SetBlockDim(blockDim);
    const uint32_t avgTasks = totalTasks / blockDim;
    const uint32_t remainTasks = totalTasks % blockDim;

    context->SetTilingKey(*softmaxPtr ? 1 : 0);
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
    tilingData.set_avgTasks(avgTasks);
    tilingData.set_bigCoreCount(remainTasks);
    tilingData.set_taskTileNum(taskTileNum);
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
class DeformableConv2dV4 : public OpDef {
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
        this->Attr("kernel_size").ListInt();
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
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(DeformableConv2dV4);
}
