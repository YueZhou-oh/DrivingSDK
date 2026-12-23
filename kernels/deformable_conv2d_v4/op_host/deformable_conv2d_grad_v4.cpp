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
#include "deformable_conv2d_grad_v4_tiling.h"
#include <cstdint>

#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint8_t INPUT_X_INDEX = 0;
constexpr uint8_t INPUT_OFFSET_INDEX = 1;
constexpr uint8_t INPUT_GRAD_Y_INDEX = 2;

constexpr uint8_t OUTPUT_GRAD_X_INDEX = 0;
constexpr uint8_t OUTPUT_GRAD_OFFSET_INDEX = 1;

constexpr uint8_t DIM_ZERO = 0;
constexpr uint8_t DIM_ONE = 1;
constexpr uint8_t DIM_TWO = 2;
constexpr uint8_t DIM_THREE = 3;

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
constexpr uint64_t MAX_BATCH_TASKS = 255;
constexpr uint64_t VECTOR_ALIGN_ELEMENTS = 64;
constexpr uint64_t KERNEL_META_SLOTS = 2;
constexpr uint64_t RECORD_META_SLOTS = 10;
constexpr uint64_t TASK_CALC_SLOTS = 4;
constexpr uint64_t MAX_FP32_EXACT_INT = 1ULL << 24;
}

namespace optiling {
ge::graphStatus TilingForDeformableConv2dGradV4(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    context->SetNeedAtomic(true);
    auto ascendPlatformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aivNum = ascendPlatformInfo.GetCoreNumAiv();
    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubBudgetBytes = 0;
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBudgetBytes);
    if (ubBudgetBytes == 0 || ubBudgetBytes <= UB_RESERVE_BYTES) {
        return ge::GRAPH_FAILED;
    }

    const auto xShapePtr = context->GetInputShape(INPUT_X_INDEX);
    const auto offsetShapePtr = context->GetInputShape(INPUT_OFFSET_INDEX);
    const auto gradYShapePtr = context->GetInputShape(INPUT_GRAD_Y_INDEX);
    CHECK_NULLPTR(xShapePtr);
    CHECK_NULLPTR(offsetShapePtr);
    CHECK_NULLPTR(gradYShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    auto offsetShape = offsetShapePtr->GetStorageShape();
    auto gradYShape = gradYShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != 4 || offsetShape.GetDimNum() != 4 || gradYShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    uint64_t n = xShape.GetDim(DIM_ZERO);
    uint64_t hIn = xShape.GetDim(DIM_ONE);
    uint64_t wIn = xShape.GetDim(DIM_TWO);
    if (hIn > MAX_FP32_EXACT_INT || wIn > MAX_FP32_EXACT_INT) {
        return ge::GRAPH_FAILED;
    }
    uint64_t c = xShape.GetDim(DIM_THREE);
    uint64_t hOut = offsetShape.GetDim(DIM_ONE);
    uint64_t wOut = offsetShape.GetDim(DIM_TWO);
    uint64_t paddedOffsetDim = offsetShape.GetDim(DIM_THREE);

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
    int64_t group = *groupPtr;
    int64_t groupChannels = *groupChannelsPtr;
    uint64_t kH = kernelSize[0];
    uint64_t kW = kernelSize[1];

    if (kH == 0 || kW == 0 || kH * kW > MAX_KERNEL_POINTS) {
        return ge::GRAPH_FAILED;
    }
    if (stride[0] <= 0 || stride[1] <= 0 || dilation[0] <= 0 || dilation[1] <= 0 || stride[0] > INT32_MAX ||
        stride[1] > INT32_MAX || dilation[0] > INT32_MAX || dilation[1] > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (padding[0] < INT32_MIN || padding[0] > INT32_MAX || padding[1] < INT32_MIN || padding[1] > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (dilation[0] * (kH - 1) > static_cast<uint64_t>(INT32_MAX) ||
        dilation[1] * (kW - 1) > static_cast<uint64_t>(INT32_MAX)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t availableH =
        static_cast<int64_t>(hIn) + 2 * padding[0] - (dilation[0] * static_cast<int64_t>(kH - 1) + 1);
    const int64_t availableW =
        static_cast<int64_t>(wIn) + 2 * padding[1] - (dilation[1] * static_cast<int64_t>(kW - 1) + 1);
    if (availableH < 0 || availableW < 0) {
        return ge::GRAPH_FAILED;
    }
    if (hOut != static_cast<uint64_t>(availableH < 0 ? 0 : availableH / stride[0] + 1) ||
        wOut != static_cast<uint64_t>(availableW < 0 ? 0 : availableW / stride[1] + 1)) {
        return ge::GRAPH_FAILED;
    }
    if (hIn == 0 || wIn == 0 || c == 0) {
        return ge::GRAPH_FAILED;
    }
    if (wIn > UINT64_MAX / hIn || hIn * wIn > static_cast<uint64_t>(INT32_MAX) / c) {
        return ge::GRAPH_FAILED;
    }
    if (n > static_cast<uint64_t>(INT32_MAX) / (hIn * wIn * c)) {
        return ge::GRAPH_FAILED;
    }
    if (group <= 0 || group > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (c != static_cast<uint64_t>(group * groupChannels)) {
        return ge::GRAPH_FAILED;
    }
    if (gradYShape.GetDim(DIM_ZERO) != n || gradYShape.GetDim(DIM_ONE) != hOut || gradYShape.GetDim(DIM_TWO) != wOut ||
        gradYShape.GetDim(DIM_THREE) != c) {
        return ge::GRAPH_FAILED;
    }
    if (offsetShape.GetDim(DIM_ZERO) != n) {
        return ge::GRAPH_FAILED;
    }
    if (paddedOffsetDim % FP32_ALIGN_ELEMENTS != 0) {
        return ge::GRAPH_FAILED;
    }
    if (groupChannels <= 0 || static_cast<uint64_t>(groupChannels) > MAX_GROUP_CHANNELS) {
        return ge::GRAPH_FAILED;
    }

    uint64_t effectiveK = kH * kW - (*removeCenterPtr ? 1 : 0);
    const uint64_t requiredOffsetDim =
        ((static_cast<uint64_t>(group) * effectiveK * 3 + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) *
        FP32_ALIGN_ELEMENTS;
    if (paddedOffsetDim != requiredOffsetDim) {
        return ge::GRAPH_FAILED;
    }
    uint64_t dAlign =
        ((static_cast<uint64_t>(groupChannels) + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    uint64_t maskAligned = ((effectiveK + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    if (group * maskAligned / FP32_ALIGN_ELEMENTS > UINT8_MAX) {
        return ge::GRAPH_FAILED;
    }
    uint64_t vecAligned =
        ((2 * effectiveK + VECTOR_ALIGN_ELEMENTS - 1) / VECTOR_ALIGN_ELEMENTS) * VECTOR_ALIGN_ELEMENTS;
    // attention 段起始按 8 元素对齐，保证 softmax 修正的向量访问 32B 对齐。
    uint64_t attnRowOffset = ((2 * effectiveK + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    uint64_t gradOffsetRowAligned =
        ((attnRowOffset + effectiveK + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS) * FP32_ALIGN_ELEMENTS;
    uint64_t rawOffsetStride = paddedOffsetDim;
    uint64_t kernelMetaBytes = KERNEL_META_SLOTS * vecAligned * sizeof(float);
    uint64_t availableBytes = ubBudgetBytes - UB_RESERVE_BYTES;

    uint64_t totalTasks = n * hOut * wOut;
    if (totalTasks == 0 || totalTasks > MAX_FP32_EXACT_INT) {
        return ge::GRAPH_FAILED;
    }

    const auto alignUp = [](uint64_t value, uint64_t alignment) {
        return (value + alignment - 1) / alignment * alignment;
    };
    const auto reduceTmpBytesFor = [&](uint64_t recordBatchNum) {
        if (recordBatchNum == 0) {
            return UINT64_MAX;
        }
        const uint64_t rows = recordBatchNum * effectiveK;
        if (rows > UINT32_MAX || dAlign > UINT32_MAX) {
            return UINT64_MAX;
        }
        ge::Shape reduceShape({static_cast<uint32_t>(rows), static_cast<uint32_t>(dAlign)});
        uint32_t maxTmpBytes = 0;
        uint32_t minTmpBytes = 0;
        AscendC::GetReduceSumMaxMinTmpSize(
            reduceShape, ge::DT_FLOAT, AscendC::ReducePattern::AR, true, false, maxTmpBytes, minTmpBytes);
        return static_cast<uint64_t>(maxTmpBytes);
    };
    const auto fixedBytesFor = [&](uint64_t recordBatchNum) {
        const uint64_t cornerSamples = recordBatchNum * effectiveK;
        if (cornerSamples > UINT32_MAX / dAlign) {
            return UINT64_MAX;
        }
        const uint64_t dotSampleAligned = alignUp(cornerSamples, FP32_ALIGN_ELEMENTS);
        const uint64_t reduceTmpBytes = reduceTmpBytesFor(recordBatchNum);
        if (reduceTmpBytes > UINT32_MAX) {
            return UINT64_MAX;
        }
        const uint64_t dotSampleBytes = 18 * alignUp(cornerSamples, FP32_ALIGN_ELEMENTS) * sizeof(float);
        const uint64_t gradResultBytes = *softmaxPtr
            ? (2 * recordBatchNum * maskAligned + alignUp(recordBatchNum, FP32_ALIGN_ELEMENTS) + FP32_ALIGN_ELEMENTS) *
                sizeof(float)
            : 0;
        const uint64_t vectorBytes = (recordBatchNum + 9 * dotSampleAligned) * dAlign * sizeof(float);
        return vectorBytes + kernelMetaBytes + gradResultBytes + dotSampleBytes +
            (*softmaxPtr ? 2 : 1) * dotSampleAligned * sizeof(uint32_t) + reduceTmpBytes + 56;
    };
    const auto tileBytes = [&](uint64_t taskTile, uint64_t recordBatchNum, uint64_t softmaxTmpBytes) {
        const uint64_t fixedBytes = fixedBytesFor(recordBatchNum);
        if (fixedBytes == UINT64_MAX) {
            return UINT64_MAX;
        }
        const uint64_t recordCount = taskTile * group;
        const uint64_t recordMetaStride = alignUp(recordCount * effectiveK, VECTOR_ALIGN_ELEMENTS);
        return fixedBytes + softmaxTmpBytes + taskTile * group * gradOffsetRowAligned * sizeof(float) +
            taskTile * paddedOffsetDim * sizeof(float) +
            (recordBatchNum * gradOffsetRowAligned + paddedOffsetDim + recordBatchNum * maskAligned +
                taskTile * paddedOffsetDim) *
            sizeof(uint32_t) +
            (taskTile * rawOffsetStride > 2 * alignUp(recordBatchNum * effectiveK, FP32_ALIGN_ELEMENTS)
                    ? taskTile * rawOffsetStride
                    : 2 * alignUp(recordBatchNum * effectiveK, FP32_ALIGN_ELEMENTS)) *
            sizeof(float) +
            (*softmaxPtr ? recordMetaStride + recordCount * maskAligned
                         : recordMetaStride +
                        (recordCount + recordBatchNum - 1) / recordBatchNum *
                            alignUp(recordBatchNum * effectiveK, FP32_ALIGN_ELEMENTS)) *
            sizeof(uint32_t) +
            2 * recordMetaStride * sizeof(float) + 2 * recordMetaStride * sizeof(uint8_t) +
            (*softmaxPtr ? recordCount * maskAligned
                         : (recordCount + recordBatchNum - 1) / recordBatchNum *
                        alignUp(recordBatchNum * effectiveK, FP32_ALIGN_ELEMENTS)) *
            sizeof(float) +
            (RECORD_META_SLOTS + 5) * recordMetaStride * sizeof(float);
    };

    const auto maxRecordBatch = [&](uint64_t softmaxTmpBytes) {
        uint64_t high = totalTasks;
        uint64_t low = 0;
        while (low < high) {
            const uint64_t middle = low + (high - low + 1) / 2;
            if (tileBytes(middle, middle, softmaxTmpBytes) <= availableBytes) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        return low;
    };

    const auto maxTaskTile = [&](uint64_t recordBatchNum, uint64_t softmaxTmpBytes) {
        uint64_t high = totalTasks < MAX_BATCH_TASKS ? totalTasks : MAX_BATCH_TASKS;
        uint64_t low = 0;
        while (low < high) {
            const uint64_t middle = low + (high - low + 1) / 2;
            if (tileBytes(middle, recordBatchNum, softmaxTmpBytes) <= availableBytes) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        return low;
    };

    if (tileBytes(1, 1, 0) > availableBytes) {
        return ge::GRAPH_FAILED;
    }

    uint64_t softmaxTmpBytes = 0;
    if (*softmaxPtr) {
        const uint64_t softmaxUpperTile = maxTaskTile(1, 0);
        if (softmaxUpperTile == 0 || softmaxUpperTile * group > static_cast<uint64_t>(INT32_MAX)) {
            return ge::GRAPH_FAILED;
        }
        ge::Shape softmaxUpperShape(
            {static_cast<int64_t>(softmaxUpperTile * group), static_cast<int64_t>(maskAligned)});
        softmaxTmpBytes = AscendC::GetSoftMaxMaxTmpSize(softmaxUpperShape, sizeof(float), false);
    }

    uint64_t recordBatchNum64 = maxRecordBatch(softmaxTmpBytes);
    if (recordBatchNum64 == 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t taskTile64 = maxTaskTile(recordBatchNum64, softmaxTmpBytes);
    {
        const auto oldRssTileBytes = [&](uint64_t taskTile) {
            const uint64_t recordCount = taskTile * group;
            const uint64_t recordMetaStride = alignUp(recordCount * maskAligned, VECTOR_ALIGN_ELEMENTS);
            return tileBytes(taskTile, recordBatchNum64, softmaxTmpBytes) +
                (RECORD_META_SLOTS - 5) * recordMetaStride * sizeof(float) + 2 * recordMetaStride * sizeof(uint8_t);
        };
        uint64_t oldRssHigh = taskTile64;
        uint64_t oldRssLow = 0;
        while (oldRssLow < oldRssHigh) {
            const uint64_t middle = oldRssLow + (oldRssHigh - oldRssLow + 1) / 2;
            if (oldRssTileBytes(middle) <= availableBytes) {
                oldRssLow = middle;
            } else {
                oldRssHigh = middle - 1;
            }
        }
        if (oldRssLow == 0) {
            return ge::GRAPH_FAILED;
        }
        if (oldRssLow < taskTile64) {
            taskTile64 = oldRssLow;
        }
    }
    while (taskTile64 > 1 && (taskTile64 * group) % recordBatchNum64 != 0) {
        --taskTile64;
    }
    while (taskTile64 < recordBatchNum64 && recordBatchNum64 > 1) {
        recordBatchNum64 = taskTile64;
        taskTile64 = maxTaskTile(recordBatchNum64, softmaxTmpBytes);
    }
    if (taskTile64 > 1 && (taskTile64 * group) % recordBatchNum64 != 0) {
        taskTile64 = taskTile64 / recordBatchNum64 * recordBatchNum64;
    }
    if (taskTile64 == 0 || taskTile64 > UINT32_MAX || recordBatchNum64 > UINT32_MAX || softmaxTmpBytes > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t dotReduceTmpBytes = reduceTmpBytesFor(recordBatchNum64);
    if (dotReduceTmpBytes == UINT64_MAX || dotReduceTmpBytes > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (taskTile64 * static_cast<uint64_t>(group) > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (recordBatchNum64 * effectiveK * dAlign > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    uint32_t blockDim = aivNum;
    context->SetBlockDim(blockDim);

    uint32_t avgTasks = totalTasks / blockDim;
    uint32_t remainTasks = totalTasks % blockDim;

    context->SetTilingKey(*softmaxPtr ? 1 : 0);

    DeformableConv2dGradV4TilingData tilingData;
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
    tilingData.set_taskTileNum(static_cast<uint32_t>(taskTile64));
    tilingData.set_recordBatchNum(static_cast<uint32_t>(recordBatchNum64));
    tilingData.set_dotReduceTmpBytes(static_cast<uint32_t>(dotReduceTmpBytes));
    if (*softmaxPtr) {
        ge::Shape softmaxShape({static_cast<int64_t>(taskTile64 * group), static_cast<int64_t>(maskAligned)});
        AscendC::SoftMaxTilingFunc(
            softmaxShape, sizeof(float), static_cast<uint32_t>(softmaxTmpBytes), tilingData.softmaxTiling);
    }

    ADD_TILING_DATA(context, tilingData);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShapeForDeformableConv2dGradV4(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    const gert::Shape *xShape = context->GetInputShape(INPUT_X_INDEX);
    const gert::Shape *offsetShape = context->GetInputShape(INPUT_OFFSET_INDEX);
    if (xShape == nullptr || offsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *gradXShape = context->GetOutputShape(OUTPUT_GRAD_X_INDEX);
    gert::Shape *gradOffsetShape = context->GetOutputShape(OUTPUT_GRAD_OFFSET_INDEX);
    if (gradXShape == nullptr || gradOffsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *gradXShape = *xShape;
    *gradOffsetShape = *offsetShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDeformableConv2dGradV4(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const ge::DataType valueDtype = context->GetInputDataType(INPUT_X_INDEX);
    context->SetOutputDataType(OUTPUT_GRAD_X_INDEX, valueDtype);
    context->SetOutputDataType(OUTPUT_GRAD_OFFSET_INDEX, valueDtype);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class DeformableConv2dGradV4 : public OpDef {
  public:
    explicit DeformableConv2dGradV4(const char *name) : OpDef(name) {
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
        this->Input("grad_y")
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

        this->Output("grad_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .InitValue(0)
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .InitValue(0)
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeForDeformableConv2dGradV4)
            .SetInferDataType(ge::InferDataTypeForDeformableConv2dGradV4);
        this->AICore().SetTiling(optiling::TilingForDeformableConv2dGradV4);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(DeformableConv2dGradV4);
}
