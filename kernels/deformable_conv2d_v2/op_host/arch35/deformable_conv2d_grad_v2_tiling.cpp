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

#include "deformable_conv2d_grad_v2_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "ge/utils.h"
#include <cstdint>

namespace {
constexpr uint8_t INPUT_FEATURES_IDX = 0;
constexpr uint8_t INPUT_WEIGHT_IDX = 1;
constexpr uint8_t INPUT_BIAS_IDX = 2;
constexpr uint8_t INPUT_OFFSET_IDX = 3;
constexpr uint8_t INPUT_MASK_IDX = 4;
constexpr uint8_t INPUT_GRAD_OUT_FEATURES_IDX = 5;

constexpr uint8_t OUTPUT_FEATURES_GRAD_IDX = 0;
constexpr uint8_t OUTPUT_WEIGHT_GRAD_IDX = 1;
constexpr uint8_t OUTPUT_OFFSET_GRAD_IDX = 3;
constexpr uint8_t OUTPUT_MASK_GRAD_IDX = 4;

constexpr uint8_t ATTR_DEFORMABLE_GROUPS_IDX = 5;
constexpr uint8_t ATTR_MODULATED_IDX = 6;
constexpr uint8_t ATTR_WITH_BIAS_IDX = 7;
constexpr uint8_t ATTR_ALLOW_HF32_IDX = 8;

constexpr int32_t KERNEL_H = 3;
constexpr int32_t KERNEL_W = 3;
constexpr int32_t MASK_ELEMS = KERNEL_H * KERNEL_W;
constexpr int32_t OFFSET_ELEMS = 2 * MASK_ELEMS;

constexpr int32_t UB_CAPACITY_BYTES = 248 * 1024;
constexpr int32_t L1_CAPACITY_BYTES = 512 * 1024;
constexpr int32_t L0A_CAPACITY_BYTES = 32 * 1024;
constexpr int32_t L0B_CAPACITY_BYTES = 64 * 1024;
constexpr int32_t L0C_CAPACITY_BYTES = 256 * 1024;

} // namespace

using namespace ge;
using namespace std;

namespace optiling {
ge::graphStatus TilingForDeformableConv2dGradV2(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto platformInfo = context->GetPlatformInfo();
    CHECK_NULLPTR(platformInfo);
    auto ascendPlatformInfo = platform_ascendc::PlatformAscendC(platformInfo);
    auto aicNum = ascendPlatformInfo.GetCoreNumAic();
    auto aivNum = ascendPlatformInfo.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(aicNum);
    const auto xShapePtr = context->GetRequiredInputShape(INPUT_FEATURES_IDX);
    const auto offsetShapePtr = context->GetRequiredInputShape(INPUT_OFFSET_IDX);
    const auto weightShapePtr = context->GetRequiredInputShape(INPUT_WEIGHT_IDX);
    const auto maskShapePtr = context->GetOptionalInputShape(INPUT_MASK_IDX);
    const auto gradOutShapePtr = context->GetRequiredInputShape(INPUT_GRAD_OUT_FEATURES_IDX);
    auto inputFeatureDataTypePtr = context->GetInputDesc(INPUT_FEATURES_IDX);

    CHECK_NULLPTR(xShapePtr);
    CHECK_NULLPTR(offsetShapePtr);
    CHECK_NULLPTR(weightShapePtr);
    CHECK_NULLPTR(maskShapePtr);
    CHECK_NULLPTR(gradOutShapePtr);
    CHECK_NULLPTR(inputFeatureDataTypePtr);

    auto xShape = xShapePtr->GetStorageShape();
    auto offsetShape = offsetShapePtr->GetStorageShape();
    auto weightShape = weightShapePtr->GetStorageShape();
    auto inputFeatureDataType = inputFeatureDataTypePtr->GetDataType();
    if (xShape.GetDimNum() != 4 || weightShape.GetDimNum() != 4 || offsetShape.GetDimNum() != 4 ||
        offsetShape.GetDim(0) != xShape.GetDim(0) || offsetShape.GetDim(3) != OFFSET_ELEMS) {
        return ge::GRAPH_FAILED;
    }

    int64_t n = xShape.GetDim(0);
    int64_t cIn = xShape.GetDim(3);
    int64_t hIn = xShape.GetDim(1);
    int64_t wIn = xShape.GetDim(2);
    int64_t cOut = weightShape.GetDim(0);
    int64_t hOut = offsetShape.GetDim(1);
    int64_t wOut = offsetShape.GetDim(2);
    const auto &gradOutShape = gradOutShapePtr->GetStorageShape();
    if (gradOutShape.GetDimNum() != 4 || gradOutShape.GetDim(0) != n || gradOutShape.GetDim(1) != hOut ||
        gradOutShape.GetDim(2) != wOut || gradOutShape.GetDim(3) != cOut) {
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const auto *kernelSizePtr = attrsPtr->GetListInt(0);
    const auto *stridePtr = attrsPtr->GetListInt(1);
    const auto *paddingPtr = attrsPtr->GetListInt(2);
    const auto *dilationPtr = attrsPtr->GetListInt(3);
    const auto *groupsPtr = attrsPtr->GetInt(4);
    const auto *deformableGroupsPtr = attrsPtr->GetInt(ATTR_DEFORMABLE_GROUPS_IDX);
    const auto *modulatedPtr = attrsPtr->GetBool(ATTR_MODULATED_IDX);
    const auto *withBiasPtr = attrsPtr->GetBool(ATTR_WITH_BIAS_IDX);
    const auto *allowHf32Ptr = attrsPtr->GetBool(ATTR_ALLOW_HF32_IDX);

    CHECK_NULLPTR(kernelSizePtr);
    CHECK_NULLPTR(stridePtr);
    CHECK_NULLPTR(paddingPtr);
    CHECK_NULLPTR(dilationPtr);
    CHECK_NULLPTR(groupsPtr);
    CHECK_NULLPTR(deformableGroupsPtr);
    CHECK_NULLPTR(modulatedPtr);
    CHECK_NULLPTR(withBiasPtr);
    CHECK_NULLPTR(allowHf32Ptr);

    auto kernelSize = kernelSizePtr->GetData();
    auto stride = stridePtr->GetData();
    auto padding = paddingPtr->GetData();
    auto dilation = dilationPtr->GetData();
    int64_t groups = *groupsPtr;
    int64_t kH = kernelSize[0];
    int64_t kW = kernelSize[1];
    const auto &maskShape = maskShapePtr->GetStorageShape();
    if (*deformableGroupsPtr != 1 || !*modulatedPtr || *withBiasPtr ||
        context->GetOptionalInputShape(INPUT_BIAS_IDX) != nullptr || maskShape.GetDimNum() != 4 ||
        maskShape.GetDim(0) != n || maskShape.GetDim(1) != hOut || maskShape.GetDim(2) != wOut ||
        maskShape.GetDim(3) != MASK_ELEMS) {
        return ge::GRAPH_FAILED;
    }

    // The sampler uses (oh + kh - 1, ow + kw - 1) as the base for each 3x3 sampling point.
    if ((inputFeatureDataType != ge::DT_FLOAT16 && inputFeatureDataType != ge::DT_FLOAT) ||
        (cIn != 256 && cIn != 512) || (cOut != 256 && cOut != 512) || kH != KERNEL_H || kW != KERNEL_W || groups != 1 ||
        stride[0] != 1 || stride[1] != 1 || padding[0] != 1 || padding[1] != 1 || dilation[0] != 1 ||
        dilation[1] != 1 || hIn != hOut || wIn != wOut || n <= 0 || hOut <= 0 || wOut <= 0 ||
        n > INT32_MAX / cIn / hOut / wOut) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0, l1Size = 0, l0aSize = 0, l0bSize = 0, l0cSize = 0;
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize);
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize);
    ascendPlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
    if (ubSize < UB_CAPACITY_BYTES || l1Size < L1_CAPACITY_BYTES || l0aSize < L0A_CAPACITY_BYTES ||
        l0bSize < L0B_CAPACITY_BYTES || l0cSize < L0C_CAPACITY_BYTES) {
        return ge::GRAPH_FAILED;
    }
    const int64_t totalTasks = n * hOut * wOut;
    DeformableConv2dGradV2TilingData tilingData;
    tilingData.set_cIn(cIn);
    tilingData.set_cOut(cOut);
    tilingData.set_hOut(hOut);
    tilingData.set_wOut(wOut);
    tilingData.set_bigCoreCount(totalTasks % aicNum);
    tilingData.set_coreTaskCount(totalTasks / aicNum);
    tilingData.set_allowHf32(*allowHf32Ptr);
    context->SetTilingKey(0);
    ADD_TILING_DATA(context, tilingData);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = ascendPlatformInfo.GetLibApiWorkSpaceSize();

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape4DeformableConv2dGradV2(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    const gert::Shape *xShape = context->GetRequiredInputShape(INPUT_FEATURES_IDX);
    const gert::Shape *weightShape = context->GetRequiredInputShape(INPUT_WEIGHT_IDX);
    const gert::Shape *offsetShape = context->GetRequiredInputShape(INPUT_OFFSET_IDX);
    const gert::Shape *maskShape = context->GetOptionalInputShape(INPUT_MASK_IDX);
    CHECK_NULLPTR(xShape);
    CHECK_NULLPTR(weightShape);
    CHECK_NULLPTR(offsetShape);
    CHECK_NULLPTR(maskShape);

    gert::Shape *xGradShape = context->GetOutputShape(OUTPUT_FEATURES_GRAD_IDX);
    gert::Shape *weightGradShape = context->GetOutputShape(OUTPUT_WEIGHT_GRAD_IDX);
    gert::Shape *offsetGradShape = context->GetOutputShape(OUTPUT_OFFSET_GRAD_IDX);
    gert::Shape *maskGradShape = context->GetOutputShape(OUTPUT_MASK_GRAD_IDX);
    CHECK_NULLPTR(xGradShape);
    CHECK_NULLPTR(weightGradShape);
    CHECK_NULLPTR(offsetGradShape);
    CHECK_NULLPTR(maskGradShape);

    *xGradShape = *xShape;
    *weightGradShape = *weightShape;
    *offsetGradShape = *offsetShape;
    *maskGradShape = *maskShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4DeformableConv2dGradV2(gert::InferDataTypeContext *context) {
    const ge::DataType featureDtype = context->GetInputDataType(INPUT_FEATURES_IDX);
    context->SetOutputDataType(OUTPUT_FEATURES_GRAD_IDX, featureDtype);
    context->SetOutputDataType(OUTPUT_WEIGHT_GRAD_IDX, featureDtype);
    context->SetOutputDataType(OUTPUT_OFFSET_GRAD_IDX, featureDtype);
    context->SetOutputDataType(OUTPUT_MASK_GRAD_IDX, featureDtype);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class DeformableConv2dGradV2 : public OpDef {
  public:
    explicit DeformableConv2dGradV2(const char *name) : OpDef(name) {
        this->Input("inputFeatures")
            .ParamType(REQUIRED)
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
        this->Input("gradOutFeatures")
            .ParamType(REQUIRED)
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

        this->Output("gradInputFeatures")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradWeight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradBias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradOffset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("gradMask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape4DeformableConv2dGradV2)
            .SetInferDataType(ge::InferDataType4DeformableConv2dGradV2);
        this->AICore().SetTiling(optiling::TilingForDeformableConv2dGradV2);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(DeformableConv2dGradV2);
} // namespace ops
