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
#include "deformable_conv2d_v2_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "ge/utils.h"
#include <cstdint>

namespace {
constexpr uint8_t INPUT_FEATURES_INDEX = 0;
constexpr uint8_t INPUT_OFFSET_INDEX = 1;
constexpr uint8_t INPUT_MASK_INDEX = 2;
constexpr uint8_t INPUT_WEIGHT_INDEX = 3;
constexpr uint8_t INPUT_BIAS_INDEX = 4;
constexpr uint8_t OUTPUT_Y_INDEX = 0;
constexpr uint8_t OUTPUT_OFFSET_INDEX = 1;

constexpr uint8_t DIM_ZERO = 0;
constexpr uint8_t DIM_ONE = 1;
constexpr uint8_t DIM_TWO = 2;
constexpr uint8_t DIM_THREE = 3;

constexpr uint8_t ATTR_KERNEL_DIM = 0;
constexpr uint8_t ATTR_STRIDE_DIM = 1;
constexpr uint8_t ATTR_PADDING_DIM = 2;
constexpr uint8_t ATTR_DILATION_DIM = 3;
constexpr uint8_t ATTR_GROUPS_DIM = 4;
constexpr uint8_t ATTR_DEFORMABLE_GROUPS_DIM = 5;
constexpr uint8_t ATTR_MODULATED_DIM = 6;
constexpr uint8_t ATTR_WITH_BIAS_DIM = 7;
constexpr uint8_t ATTR_ALLOW_HF32_DIM = 8;

constexpr int32_t KERNEL_H = 3;
constexpr int32_t KERNEL_W = 3;
constexpr int32_t KERNEL_POINTS = KERNEL_H * KERNEL_W;
constexpr int32_t MASK_ELEMS = KERNEL_POINTS;
constexpr int32_t OFFSET_ELEMS = 2 * KERNEL_POINTS;
constexpr int32_t UB_CAPACITY_BYTES = 248 * 1024;

} // namespace

using namespace ge;
using namespace std;
using namespace AscendC;

namespace optiling {
ge::graphStatus TilingForDeformableConv2dV2(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto ascendPlatformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    auto aicNum = ascendPlatformInfo.GetCoreNumAic();
    auto aivNum = ascendPlatformInfo.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(aicNum);
    const auto xShapePtr = context->GetRequiredInputShape(INPUT_FEATURES_INDEX);
    const auto offsetShapePtr = context->GetRequiredInputShape(INPUT_OFFSET_INDEX);
    const auto weightShapePtr = context->GetRequiredInputShape(INPUT_WEIGHT_INDEX);
    const auto maskShapePtr = context->GetOptionalInputShape(INPUT_MASK_INDEX);
    auto inputFeatureDataTypePtr = context->GetInputDesc(INPUT_FEATURES_INDEX);

    CHECK_NULLPTR(xShapePtr);
    CHECK_NULLPTR(offsetShapePtr);
    CHECK_NULLPTR(weightShapePtr);
    CHECK_NULLPTR(maskShapePtr);
    CHECK_NULLPTR(inputFeatureDataTypePtr);

    auto xShape = xShapePtr->GetStorageShape();
    auto offsetShape = offsetShapePtr->GetStorageShape();
    auto weightShape = weightShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != 4 || weightShape.GetDimNum() != 4 || offsetShape.GetDimNum() != 4 ||
        offsetShape.GetDim(DIM_ZERO) != xShape.GetDim(DIM_ZERO) || offsetShape.GetDim(DIM_THREE) != OFFSET_ELEMS) {
        return ge::GRAPH_FAILED;
    }

    int64_t n = xShape.GetDim(DIM_ZERO);
    int64_t hIn = xShape.GetDim(DIM_ONE);
    int64_t wIn = xShape.GetDim(DIM_TWO);
    int64_t cIn = xShape.GetDim(DIM_THREE);
    int64_t hOut = offsetShape.GetDim(DIM_ONE);
    int64_t wOut = offsetShape.GetDim(DIM_TWO);
    int64_t cOut = weightShape.GetDim(DIM_ZERO);

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const auto *kernelSizePtr = attrsPtr->GetListInt(ATTR_KERNEL_DIM);
    const auto *stridePtr = attrsPtr->GetListInt(ATTR_STRIDE_DIM);
    const auto *paddingPtr = attrsPtr->GetListInt(ATTR_PADDING_DIM);
    const auto *dilationPtr = attrsPtr->GetListInt(ATTR_DILATION_DIM);
    const auto *groupsPtr = attrsPtr->GetInt(ATTR_GROUPS_DIM);
    const auto *deformableGroupsPtr = attrsPtr->GetInt(ATTR_DEFORMABLE_GROUPS_DIM);
    const auto *modulatedPtr = attrsPtr->GetBool(ATTR_MODULATED_DIM);
    const auto *withBiasPtr = attrsPtr->GetBool(ATTR_WITH_BIAS_DIM);
    const auto *allowHf32Ptr = attrsPtr->GetBool(ATTR_ALLOW_HF32_DIM);

    CHECK_NULLPTR(kernelSizePtr)
    CHECK_NULLPTR(stridePtr)
    CHECK_NULLPTR(paddingPtr)
    CHECK_NULLPTR(dilationPtr)
    CHECK_NULLPTR(groupsPtr)
    CHECK_NULLPTR(deformableGroupsPtr)
    CHECK_NULLPTR(modulatedPtr)
    CHECK_NULLPTR(withBiasPtr)
    CHECK_NULLPTR(allowHf32Ptr)

    auto kernelSize = kernelSizePtr->GetData();
    auto stride = stridePtr->GetData();
    auto padding = paddingPtr->GetData();
    auto dilation = dilationPtr->GetData();
    int64_t groups = *groupsPtr;
    int64_t kH = kernelSize[0];
    int64_t kW = kernelSize[1];

    const auto &maskShape = maskShapePtr->GetStorageShape();
    if (*deformableGroupsPtr != 1 || !*modulatedPtr || *withBiasPtr ||
        context->GetOptionalInputShape(INPUT_BIAS_INDEX) != nullptr || maskShape.GetDimNum() != 4 ||
        maskShape.GetDim(DIM_ZERO) != n || maskShape.GetDim(DIM_ONE) != hOut || maskShape.GetDim(DIM_TWO) != wOut ||
        maskShape.GetDim(DIM_THREE) != MASK_ELEMS) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // The sampler uses (oh + kh - 1, ow + kw - 1) as the base for each 3x3 sampling point.
    if (ubSize < UB_CAPACITY_BYTES || kH != KERNEL_H || kW != KERNEL_W || (cIn != 256 && cIn != 512) || cOut <= 0 ||
        cOut > INT32_MAX || cOut % 64 != 0 || groups != 1 || stride[0] != 1 || stride[1] != 1 || padding[0] != 1 ||
        padding[1] != 1 || dilation[0] != 1 || dilation[1] != 1 || hIn != hOut || wIn != wOut || n <= 0 || hOut <= 0 ||
        wOut <= 0 || n > INT32_MAX / cIn / hOut / wOut) {
        return ge::GRAPH_FAILED;
    }
    const int64_t totalTasks = n * hOut * wOut;
    int64_t coreTaskCount = totalTasks / aicNum;
    int64_t bigCoreCount = totalTasks % aicNum;
    context->SetTilingKey(0);
    DeformableConv2dV2TilingData tilingData;

    tilingData.set_n(n);
    tilingData.set_cIn(cIn);
    tilingData.set_hIn(hIn);
    tilingData.set_wIn(wIn);
    tilingData.set_cOut(cOut);
    tilingData.set_hOut(hOut);
    tilingData.set_wOut(wOut);
    tilingData.set_kH(kH);
    tilingData.set_kW(kW);
    tilingData.set_padH(padding[0]);
    tilingData.set_padW(padding[1]);
    tilingData.set_strideH(stride[0]);
    tilingData.set_strideW(stride[1]);
    tilingData.set_groups(groups);
    tilingData.set_coreCount(aivNum);
    tilingData.set_singleLoopTask(0);
    tilingData.set_coreTaskCount(coreTaskCount);
    tilingData.set_bigCoreCount(bigCoreCount);
    tilingData.set_cubeTileTaskCount(0);
    tilingData.set_allowHf32(*allowHf32Ptr);

    ADD_TILING_DATA(context, tilingData);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = ascendPlatformInfo.GetLibApiWorkSpaceSize();
    if (inputFeatureDataTypePtr->GetDataType() == ge::DT_FLOAT16 && (cIn == 512 && cOut > 256)) {
        // Shared NZ weights are prepared once before the mixed-core pipeline.
        currentWorkspace[0] += KERNEL_POINTS * cIn * cOut * sizeof(uint16_t);
        if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeForDeformableConv2dV2(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    const gert::Shape *xShape = context->GetRequiredInputShape(INPUT_FEATURES_INDEX);
    const gert::Shape *offsetShape = context->GetRequiredInputShape(INPUT_OFFSET_INDEX);
    const gert::Shape *weightShape = context->GetRequiredInputShape(INPUT_WEIGHT_INDEX);
    if (xShape == nullptr || offsetShape == nullptr || weightShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    gert::Shape *xOffsetShape = context->GetOutputShape(OUTPUT_OFFSET_INDEX);
    if (xOffsetShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const auto *kernelSizePtr = attrsPtr->GetListInt(ATTR_KERNEL_DIM);
    CHECK_NULLPTR(kernelSizePtr);
    auto kernelSize = kernelSizePtr->GetData();

    int64_t B = xShape->GetDim(DIM_ZERO);
    int64_t Cin = xShape->GetDim(DIM_THREE);
    int64_t Hout = offsetShape->GetDim(DIM_ONE);
    int64_t Wout = offsetShape->GetDim(DIM_TWO);
    int64_t kh = kernelSize[0];
    int64_t kw = kernelSize[1];
    int64_t Cout = weightShape->GetDim(DIM_ZERO);

    *xOffsetShape = {B, Hout * Wout, kh * kw, Cin};
    *yShape = {B, Hout, Wout, Cout};
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDeformableConv2dV2(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const ge::DataType value_dtype = context->GetInputDataType(INPUT_FEATURES_INDEX);
    context->SetOutputDataType(OUTPUT_Y_INDEX, value_dtype);
    context->SetOutputDataType(OUTPUT_OFFSET_INDEX, value_dtype);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class DeformableConv2dV2 : public OpDef {
  public:
    explicit DeformableConv2dV2(const char *name) : OpDef(name) {
        this->Input("inputFeatures")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("kernel_size").ListInt();
        this->Attr("stride").ListInt();
        this->Attr("padding").ListInt();
        this->Attr("dilation").ListInt();
        this->Attr("groups").Int();
        this->Attr("deformable_groups").Int();
        this->Attr("modulated").Bool();
        this->Attr("with_bias").Bool();
        this->Attr("allow_hf32").Bool();

        this->Output("outputFeatures")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("offsetOutput")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeForDeformableConv2dV2)
            .SetInferDataType(ge::InferDataTypeForDeformableConv2dV2);
        this->AICore().SetTiling(optiling::TilingForDeformableConv2dV2);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(DeformableConv2dV2);
} // namespace ops
