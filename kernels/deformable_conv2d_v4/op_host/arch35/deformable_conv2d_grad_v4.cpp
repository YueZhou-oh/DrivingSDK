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
#include <limits>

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

bool CheckedMul(uint64_t left, uint64_t right, uint64_t &result) {
    if (right != 0 && left > std::numeric_limits<uint64_t>::max() / right) {
        return false;
    }
    result = left * right;
    return true;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }
}

namespace optiling {
ge::graphStatus TilingForDeformableConv2dGradV4(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aivNum = static_cast<uint32_t>(platformInfo.GetCoreNumAiv());
    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }

    context->SetNeedAtomic(true);

    const auto xShapePtr = context->GetInputShape(INPUT_X_INDEX);
    const auto offsetShapePtr = context->GetInputShape(INPUT_OFFSET_INDEX);
    const auto gradYShapePtr = context->GetInputShape(INPUT_GRAD_Y_INDEX);
    CHECK_NULLPTR(xShapePtr);
    CHECK_NULLPTR(offsetShapePtr);
    CHECK_NULLPTR(gradYShapePtr);
    const auto xShape = xShapePtr->GetStorageShape();
    const auto offsetShape = offsetShapePtr->GetStorageShape();
    const auto gradYShape = gradYShapePtr->GetStorageShape();

    const auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const auto *kernelSizePtr = attrsPtr->GetListInt(ATTR_KERNEL_SIZE);
    const auto *stridePtr = attrsPtr->GetListInt(ATTR_STRIDE);
    const auto *paddingPtr = attrsPtr->GetListInt(ATTR_PADDING);
    const auto *dilationPtr = attrsPtr->GetListInt(ATTR_DILATION);
    const auto *groupPtr = attrsPtr->GetInt(ATTR_GROUP);
    const auto *groupChannelsPtr = attrsPtr->GetInt(ATTR_GROUP_CHANNELS);
    const auto *offsetScalePtr = attrsPtr->GetAttrPointer<float>(ATTR_OFFSET_SCALE);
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
    const auto kernelSize = kernelSizePtr->GetData();
    const auto stride = stridePtr->GetData();
    const auto padding = paddingPtr->GetData();
    const auto dilation = dilationPtr->GetData();
    const int64_t group = *groupPtr;
    const int64_t groupChannels = *groupChannelsPtr;
    if (group <= 0 || groupChannels <= 0 || group > std::numeric_limits<uint32_t>::max() ||
        groupChannels > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t maxUint32 = std::numeric_limits<uint32_t>::max();
    const int64_t kH = kernelSize[0];
    const int64_t kW = kernelSize[1];
    if (kH <= 0 || kW <= 0 || kH > std::numeric_limits<uint32_t>::max() || kW > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    if (kH > std::numeric_limits<int64_t>::max() / kW) {
        return ge::GRAPH_FAILED;
    }
    const int64_t fullK = kH * kW;
    if (fullK > static_cast<int64_t>(maxUint32)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t effectiveK = fullK - (*removeCenterPtr ? 1 : 0);
    if (fullK <= 0 || effectiveK <= 0) {
        return ge::GRAPH_FAILED;
    }

    if (xShape.GetDimNum() != 4 || offsetShape.GetDimNum() != 4 || gradYShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    const int64_t nSigned = xShape.GetDim(DIM_ZERO);
    const int64_t hInSigned = xShape.GetDim(DIM_ONE);
    const int64_t wInSigned = xShape.GetDim(DIM_TWO);
    const int64_t cSigned = xShape.GetDim(DIM_THREE);
    const int64_t hOutSigned = offsetShape.GetDim(DIM_ONE);
    const int64_t wOutSigned = offsetShape.GetDim(DIM_TWO);
    const int64_t paddedOffsetDimSigned = offsetShape.GetDim(DIM_THREE);
    if (nSigned <= 0 || hInSigned <= 0 || wInSigned <= 0 || cSigned <= 0 || hOutSigned <= 0 || wOutSigned <= 0 ||
        paddedOffsetDimSigned <= 0 || static_cast<uint64_t>(nSigned) > maxUint32 ||
        static_cast<uint64_t>(hInSigned) > maxUint32 || static_cast<uint64_t>(wInSigned) > maxUint32 ||
        static_cast<uint64_t>(cSigned) > maxUint32 || static_cast<uint64_t>(hOutSigned) > maxUint32 ||
        static_cast<uint64_t>(wOutSigned) > maxUint32 || static_cast<uint64_t>(paddedOffsetDimSigned) > maxUint32) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t n = static_cast<uint32_t>(nSigned);
    const uint32_t hIn = static_cast<uint32_t>(hInSigned);
    const uint32_t wIn = static_cast<uint32_t>(wInSigned);
    const uint32_t c = static_cast<uint32_t>(cSigned);
    const uint32_t hOut = static_cast<uint32_t>(hOutSigned);
    const uint32_t wOut = static_cast<uint32_t>(wOutSigned);
    const uint32_t paddedOffsetDim = static_cast<uint32_t>(paddedOffsetDimSigned);
    if (offsetShape.GetDim(DIM_ZERO) != nSigned || cSigned != group * groupChannels ||
        gradYShape.GetDim(DIM_ZERO) != nSigned || gradYShape.GetDim(DIM_ONE) != hOutSigned ||
        gradYShape.GetDim(DIM_TWO) != wOutSigned || gradYShape.GetDim(DIM_THREE) != cSigned) {
        return ge::GRAPH_FAILED;
    }

    uint64_t offsetPayload = 0;
    if (!CheckedMul(static_cast<uint64_t>(group), static_cast<uint64_t>(effectiveK) * 3, offsetPayload) ||
        AlignUp(offsetPayload, FP32_ALIGN_ELEMENTS) != paddedOffsetDim) {
        return ge::GRAPH_FAILED;
    }

    if (stride[0] <= 0 || stride[1] <= 0 || dilation[0] <= 0 || dilation[1] <= 0 || stride[0] > INT32_MAX ||
        stride[1] > INT32_MAX || dilation[0] > INT32_MAX || dilation[1] > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (padding[0] < INT32_MIN || padding[0] > INT32_MAX || padding[1] < INT32_MIN || padding[1] > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (dilation[0] * (kH - 1) > static_cast<int64_t>(INT32_MAX) ||
        dilation[1] * (kW - 1) > static_cast<int64_t>(INT32_MAX)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t hNumerator = hInSigned + 2 * padding[0] - (dilation[0] * (kH - 1) + 1);
    const int64_t wNumerator = wInSigned + 2 * padding[1] - (dilation[1] * (kW - 1) + 1);
    const int64_t expectedHOut = hNumerator < 0 ? 0 : hNumerator / stride[0] + 1;
    const int64_t expectedWOut = wNumerator < 0 ? 0 : wNumerator / stride[1] + 1;
    if (hOutSigned != expectedHOut || wOutSigned != expectedWOut) {
        return ge::GRAPH_FAILED;
    }

    uint64_t spatialIn = 0;
    uint64_t batchImageSize = 0;
    uint64_t featureMapSize = 0;
    uint64_t xElements = 0;
    uint64_t gradYElements = 0;
    uint64_t totalTasks = 0;
    uint64_t recordCount = 0;
    uint64_t gradOffsetElements = 0;
    if (!CheckedMul(hIn, wIn, spatialIn) || !CheckedMul(spatialIn, c, batchImageSize) ||
        !CheckedMul(hOut, wOut, featureMapSize) || !CheckedMul(batchImageSize, n, xElements) ||
        !CheckedMul(featureMapSize, n, gradYElements) || !CheckedMul(gradYElements, c, gradYElements) ||
        !CheckedMul(featureMapSize, n, totalTasks) ||
        !CheckedMul(totalTasks, static_cast<uint64_t>(group), recordCount) ||
        !CheckedMul(totalTasks, paddedOffsetDim, gradOffsetElements)) {
        return ge::GRAPH_FAILED;
    }
    if (totalTasks == 0) {
        return ge::GRAPH_FAILED;
    }
    constexpr uint64_t INT32_INDEX_LIMIT = std::numeric_limits<int32_t>::max();
    if (xElements > INT32_INDEX_LIMIT || gradYElements > INT32_INDEX_LIMIT || gradOffsetElements > INT32_INDEX_LIMIT) {
        return ge::GRAPH_FAILED;
    }

    DeformableConv2dGradV4TilingData tilingData;
    tilingData.set_c(c);
    tilingData.set_hIn(hIn);
    tilingData.set_wIn(wIn);
    tilingData.set_wOut(wOut);
    tilingData.set_paddedOffsetDim(paddedOffsetDim);
    tilingData.set_kH(static_cast<uint32_t>(kH));
    tilingData.set_kW(static_cast<uint32_t>(kW));
    tilingData.set_padH(static_cast<int32_t>(padding[0]));
    tilingData.set_padW(static_cast<int32_t>(padding[1]));
    tilingData.set_strideH(static_cast<int32_t>(stride[0]));
    tilingData.set_strideW(static_cast<int32_t>(stride[1]));
    tilingData.set_dilationH(static_cast<int32_t>(dilation[0]));
    tilingData.set_dilationW(static_cast<int32_t>(dilation[1]));
    tilingData.set_group(static_cast<uint32_t>(group));
    tilingData.set_groupChannels(static_cast<uint32_t>(groupChannels));
    tilingData.set_offsetScale(*offsetScalePtr);
    tilingData.set_removeCenter(*removeCenterPtr);
    tilingData.set_effectiveK(static_cast<uint32_t>(effectiveK));
    tilingData.set_centerIndex(static_cast<uint32_t>((kW / 2) * kH + kH / 2));
    tilingData.set_halfW(static_cast<int32_t>((dilation[1] * (kW - 1)) >> 1));
    tilingData.set_halfH(static_cast<int32_t>((dilation[0] * (kH - 1)) >> 1));
    tilingData.set_featureMapSize(static_cast<uint32_t>(featureMapSize));
    tilingData.set_batchImageSize(static_cast<uint32_t>(batchImageSize));
    tilingData.set_rowStride(static_cast<uint32_t>(wIn * c));
    tilingData.set_offsetValidLength(static_cast<uint32_t>(effectiveK * 3));
    tilingData.set_recordCount(static_cast<uint32_t>(recordCount));

    context->SetBlockDim(aivNum);
    context->SetTilingKey(*softmaxPtr ? 1 : 0);
    ADD_TILING_DATA(context, tilingData);

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(workspaceSizes);
    workspaceSizes[0] = 0;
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
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDeformableConv2dGradV4(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(OUTPUT_GRAD_X_INDEX, context->GetInputDataType(INPUT_X_INDEX));
    context->SetOutputDataType(OUTPUT_GRAD_OFFSET_INDEX, context->GetInputDataType(INPUT_X_INDEX));
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class DeformableConv2dGradV4 : public OpDef {
  public:
    explicit DeformableConv2dGradV4(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("offset").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("grad_y").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).AutoContiguous();

        this->Attr("kernel_size").ListInt();
        this->Attr("stride").ListInt();
        this->Attr("padding").ListInt();
        this->Attr("dilation").ListInt();
        this->Attr("group").Int();
        this->Attr("group_channels").Int();
        this->Attr("offset_scale").AttrType(REQUIRED).Float();
        this->Attr("remove_center").Bool();
        this->Attr("softmax").Bool();

        this->Output("grad_x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).InitValue(0);
        this->Output("grad_offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .InitValue(0);

        this->SetInferShape(ge::InferShapeForDeformableConv2dGradV4)
            .SetInferDataType(ge::InferDataTypeForDeformableConv2dGradV4);
        this->AICore().SetTiling(optiling::TilingForDeformableConv2dGradV4);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(DeformableConv2dGradV4);
}
