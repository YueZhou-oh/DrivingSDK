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

#ifndef DEFORMABLE_CONV2D_UTILS_TILING_H
#define DEFORMABLE_CONV2D_UTILS_TILING_H
#include "kernel_operator.h"

using namespace AscendC;
using namespace MicroAPI;

constexpr int32_t INT32_BYTE_SIZE = 4;
constexpr int32_t UB_BLOCK_BYTE_SIZE = 32;
constexpr int32_t VEC_LENGTH = 256;

__aicore__ inline void InitConstLocalVf(
    LocalTensor<int32_t> &innerKernelHeightOffsetLocal, LocalTensor<int32_t> &innerKernelWidthOffsetLocal, int32_t kw) {
    __local_mem__ int32_t *innerKernelHeightoffsetPtr =
        (__local_mem__ int32_t *)innerKernelHeightOffsetLocal.GetPhyAddr();
    __local_mem__ int32_t *innerKernelWidthoffsetPtr =
        (__local_mem__ int32_t *)innerKernelWidthOffsetLocal.GetPhyAddr();

    __VEC_SCOPE__ {
        RegTensor<float> kHReg;
        RegTensor<float> kWReg;
        RegTensor<float> tmpReg;

        RegTensor<int32_t> kHRegInt32;
        RegTensor<int32_t> kWRegInt32;

        MaskReg maskReg = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskRegInt32 = CreateMask<int32_t, MaskPattern::ALL>();

        MicroAPI::Arange(kWReg, 0);
        MicroAPI::Muls(tmpReg, kWReg, static_cast<float>(1.0f / kw), maskReg);
        MicroAPI::Truncate<float, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(kHReg, tmpReg, maskReg);

        MicroAPI::Muls(tmpReg, kHReg, static_cast<float>(kw), maskReg);
        MicroAPI::Sub(kWReg, kWReg, tmpReg, maskReg);

        static constexpr MicroAPI::CastTrait castTrait = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
            MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
        MicroAPI::Cast<int32_t, float, castTrait>(kHRegInt32, kHReg, maskReg);
        MicroAPI::Cast<int32_t, float, castTrait>(kWRegInt32, kWReg, maskReg);

        MicroAPI::DataCopy(innerKernelHeightoffsetPtr, kHRegInt32, maskRegInt32);
        MicroAPI::DataCopy(innerKernelWidthoffsetPtr, kWRegInt32, maskRegInt32);
    }
}

namespace DeformableConv2dDetail {

constexpr int32_t KERNEL_H = 3;
constexpr int32_t KERNEL_W = 3;
constexpr int32_t KERNEL_POINTS = KERNEL_H * KERNEL_W;
constexpr int32_t MASK_ELEMS = KERNEL_POINTS;
constexpr int32_t OFFSET_ELEMS = 2 * KERNEL_POINTS;

template <typename T>
__aicore__ inline void ComputeBilinearWeights(RegTensor<T> &bottom, RegTensor<T> &right, RegTensor<T> &top,
    RegTensor<T> &left, RegTensor<T> &topLeft, RegTensor<T> &topRight, RegTensor<T> &bottomLeft,
    RegTensor<T> &bottomRight, MaskReg &mask) {
    MicroAPI::Muls(top, bottom, -1, mask);
    MicroAPI::Adds(top, top, 1, mask);
    MicroAPI::Muls(left, right, -1, mask);
    MicroAPI::Adds(left, left, 1, mask);
    MicroAPI::Mul(topLeft, top, left, mask);
    MicroAPI::Mul(topRight, top, right, mask);
    MicroAPI::Mul(bottomLeft, bottom, left, mask);
    MicroAPI::Mul(bottomRight, bottom, right, mask);
}

template <typename T>
__aicore__ inline void InterpolateBilinear(RegTensor<T> &value, RegTensor<T> &topLeft, RegTensor<T> &topRight,
    RegTensor<T> &bottomLeft, RegTensor<T> &bottomRight, RegTensor<T> &topLeftWeight, RegTensor<T> &topRightWeight,
    RegTensor<T> &bottomLeftWeight, RegTensor<T> &bottomRightWeight, MaskReg &mask) {
    MicroAPI::Mul(value, topLeft, topLeftWeight, mask);
    MicroAPI::MulAddDst(value, topRight, topRightWeight, mask);
    MicroAPI::MulAddDst(value, bottomLeft, bottomLeftWeight, mask);
    MicroAPI::MulAddDst(value, bottomRight, bottomRightWeight, mask);
}

} // namespace DeformableConv2dDetail

// Interpolate CV rows, clearing invalid corners before emitting ND and NZ outputs.
template <typename T, int32_t NZ_BATCH>
__aicore__ inline void interpolationVF(LocalTensor<T> outputFeaturesLocal, LocalTensor<T> topLeftFeaturesLocal,
    LocalTensor<T> topRightFeaturesLocal, LocalTensor<T> bottomLeftFeaturesLocal,
    LocalTensor<T> bottomRightFeaturesLocal, LocalTensor<T> fracHeightLocal, LocalTensor<T> fracWidthLocal,
    LocalTensor<T> pointWeightLocal, int32_t kh, int32_t kw, uint16_t repeatTimes, uint16_t vecElementsCount,
    uint16_t featureStrideMultiplier, uint16_t taskCount, uint16_t metadataStride, LocalTensor<T> nzLocal,
    LocalTensor<int32_t> encodedLocal) {
    // The four neighbors of each sampling point are adjacent in the input buffer.
    __local_mem__ T *pointWeightPtr = (__local_mem__ T *)pointWeightLocal.GetPhyAddr();
    __local_mem__ T *topLeftFeaturesPtr = (__local_mem__ T *)topLeftFeaturesLocal.GetPhyAddr();
    __local_mem__ T *topRightFeaturesPtr = (__local_mem__ T *)topRightFeaturesLocal.GetPhyAddr();
    __local_mem__ T *bottomLeftFeaturesPtr = (__local_mem__ T *)bottomLeftFeaturesLocal.GetPhyAddr();
    __local_mem__ T *bottomRightFeaturesPtr = (__local_mem__ T *)bottomRightFeaturesLocal.GetPhyAddr();
    __local_mem__ T *outputFeaturesPtr = (__local_mem__ T *)outputFeaturesLocal.GetPhyAddr();
    __local_mem__ T *fracHeightPtr = (__local_mem__ T *)fracHeightLocal.GetPhyAddr();
    __local_mem__ T *fracWeightPtr = (__local_mem__ T *)fracWidthLocal.GetPhyAddr();

    uint16_t kernelSize = kw * kh;
    constexpr auto dist = sizeof(T) == 2 ? MicroAPI::LoadDist::DIST_BRC_B16 : MicroAPI::LoadDist::DIST_BRC_B32;
    // Read the low validity bits with the same lane width as the feature dtype.
    using Flags = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    auto flagsPtr = (__local_mem__ Flags *)encodedLocal.GetPhyAddr();
    auto nzPtr = (__local_mem__ T *)nzLocal.GetPhyAddr();

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<T> bottomWeightReg;
        MicroAPI::RegTensor<T> rightWeightReg;
        MicroAPI::RegTensor<T> topWeightReg;
        MicroAPI::RegTensor<T> leftWeightReg;

        MicroAPI::RegTensor<T> topLeftFeaturesReg;
        MicroAPI::RegTensor<T> topRightFeaturesReg;
        MicroAPI::RegTensor<T> bottomLeftFeaturesReg;
        MicroAPI::RegTensor<T> bottomRightFeaturesReg;

        MicroAPI::RegTensor<T> topLeftWeightReg;
        MicroAPI::RegTensor<T> topRightWeightReg;
        MicroAPI::RegTensor<T> bottomLeftWeightReg;
        MicroAPI::RegTensor<T> bottomRightWeightReg;

        MicroAPI::RegTensor<T> pointWeightReg;

        MicroAPI::RegTensor<T> outputFeatureReg;

        MaskReg mask = MicroAPI::CreateMask<T, MaskPattern::ALL>();
        RegTensor<T> zero;
        RegTensor<Flags> validity, bit, test;
        MaskReg topLeftValid, topRightValid, bottomLeftValid, bottomRightValid;
        auto flagsMask = MicroAPI::CreateMask<Flags, MaskPattern::ALL>();
        MicroAPI::Duplicate(zero, (T)0, mask);

        for (uint16_t task = 0; task < taskCount; ++task) {
            for (uint16_t k = 0; k < kernelSize; k++) {
                MicroAPI::DataCopy<Flags, dist>(
                    validity, flagsPtr + (task * kernelSize + k) * (sizeof(int32_t) / sizeof(Flags)));
                MicroAPI::Duplicate(bit, (Flags)1, flagsMask);
                MicroAPI::And(test, validity, bit, flagsMask);
                MicroAPI::CompareScalar<Flags, CMPMODE::NE>(topLeftValid, test, 0, flagsMask);
                MicroAPI::Duplicate(bit, (Flags)2, flagsMask);
                MicroAPI::And(test, validity, bit, flagsMask);
                MicroAPI::CompareScalar<Flags, CMPMODE::NE>(topRightValid, test, 0, flagsMask);
                MicroAPI::Duplicate(bit, (Flags)4, flagsMask);
                MicroAPI::And(test, validity, bit, flagsMask);
                MicroAPI::CompareScalar<Flags, CMPMODE::NE>(bottomLeftValid, test, 0, flagsMask);
                MicroAPI::Duplicate(bit, (Flags)8, flagsMask);
                MicroAPI::And(test, validity, bit, flagsMask);
                MicroAPI::CompareScalar<Flags, CMPMODE::NE>(bottomRightValid, test, 0, flagsMask);
                MicroAPI::DataCopy<T, dist>(bottomWeightReg, fracHeightPtr + task * metadataStride + k);
                MicroAPI::DataCopy<T, dist>(rightWeightReg, fracWeightPtr + task * metadataStride + k);
                MicroAPI::DataCopy<T, dist>(pointWeightReg, pointWeightPtr + task * metadataStride + k);
                DeformableConv2dDetail::ComputeBilinearWeights(bottomWeightReg, rightWeightReg, topWeightReg,
                    leftWeightReg, topLeftWeightReg, topRightWeightReg, bottomLeftWeightReg, bottomRightWeightReg,
                    mask);

                for (uint16_t i = 0; i < repeatTimes; i++) {
                    const uint32_t featureOffset =
                        (repeatTimes * featureStrideMultiplier * (task * kernelSize + k) + i) * vecElementsCount;
                    MicroAPI::DataCopy(topLeftFeaturesReg, topLeftFeaturesPtr + featureOffset);
                    MicroAPI::DataCopy(topRightFeaturesReg, topRightFeaturesPtr + featureOffset);
                    MicroAPI::DataCopy(bottomLeftFeaturesReg, bottomLeftFeaturesPtr + featureOffset);
                    MicroAPI::DataCopy(bottomRightFeaturesReg, bottomRightFeaturesPtr + featureOffset);

                    // Clear invalid corners before arithmetic to exclude stale NaN/Inf values.
                    MicroAPI::Select(topLeftFeaturesReg, topLeftFeaturesReg, zero, topLeftValid);
                    MicroAPI::Select(topRightFeaturesReg, topRightFeaturesReg, zero, topRightValid);
                    MicroAPI::Select(bottomLeftFeaturesReg, bottomLeftFeaturesReg, zero, bottomLeftValid);
                    MicroAPI::Select(bottomRightFeaturesReg, bottomRightFeaturesReg, zero, bottomRightValid);
                    DeformableConv2dDetail::InterpolateBilinear(outputFeatureReg, topLeftFeaturesReg,
                        topRightFeaturesReg, bottomLeftFeaturesReg, bottomRightFeaturesReg, topLeftWeightReg,
                        topRightWeightReg, bottomLeftWeightReg, bottomRightWeightReg, mask);

                    MicroAPI::Mul(outputFeatureReg, outputFeatureReg, pointWeightReg, mask);

                    MicroAPI::DataCopy(
                        outputFeaturesPtr + (repeatTimes * (task * kernelSize + k) + i) * vecElementsCount,
                        outputFeatureReg, mask);
                    // CV also consumes these values as [C/C0, NZ_BATCH, C0].
                    MicroAPI::StoreAlign<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                        nzPtr + i * vecElementsCount * NZ_BATCH + task * (32 / sizeof(T)), outputFeatureReg, NZ_BATCH,
                        mask);
                }
            }
        }
    }
}

namespace DeformableConv2dDetail {

struct PackedPointOffsetOutput {
    __local_mem__ int32_t *offsets;
    int32_t inChannels;
    int32_t spatialStride = 0;
    int32_t kernelElements = 0;
};

template <bool BATCHED = false>
__aicore__ inline void StoreOffsets(const PackedPointOffsetOutput &output, RegTensor<int32_t> &topPosReg,
    RegTensor<int32_t> &leftPosReg, int32_t height, int32_t width, int32_t batchOffset, MaskReg &mask,
    uint16_t point = 0) {
    RegTensor<int32_t> bottomPosReg, rightPosReg;
    RegTensor<int32_t> topLeftReg, topRightReg, bottomLeftReg, bottomRightReg;
    MaskReg topPosCmpMaskReg, leftPosCmpMaskReg, rightPosCmpMaskReg, bottomPosCmpMaskReg;
    MaskReg topLeftCmpMaskReg, topRightCmpMaskReg, bottomLeftCmpMaskReg, bottomRightCmpMaskReg;
    MicroAPI::Adds(bottomPosReg, topPosReg, 1, mask);
    MicroAPI::Adds(rightPosReg, leftPosReg, 1, mask);

    MicroAPI::CompareScalar<int32_t, CMPMODE::GE>(topPosCmpMaskReg, topPosReg, 0, mask);
    MicroAPI::CompareScalar<int32_t, CMPMODE::GE>(leftPosCmpMaskReg, leftPosReg, 0, mask);
    MicroAPI::CompareScalar<int32_t, CMPMODE::GE>(rightPosCmpMaskReg, rightPosReg, 0, mask);
    MicroAPI::CompareScalar<int32_t, CMPMODE::GE>(bottomPosCmpMaskReg, bottomPosReg, 0, mask);

    MicroAPI::CompareScalar<int32_t, CMPMODE::LT>(topLeftCmpMaskReg, topPosReg, height, mask);
    MicroAPI::CompareScalar<int32_t, CMPMODE::LT>(topRightCmpMaskReg, leftPosReg, width, mask);
    MicroAPI::CompareScalar<int32_t, CMPMODE::LT>(bottomLeftCmpMaskReg, rightPosReg, width, mask);
    MicroAPI::CompareScalar<int32_t, CMPMODE::LT>(bottomRightCmpMaskReg, bottomPosReg, height, mask);

    MicroAPI::MaskAnd(topPosCmpMaskReg, topLeftCmpMaskReg, topPosCmpMaskReg, mask);
    MicroAPI::MaskAnd(leftPosCmpMaskReg, topRightCmpMaskReg, leftPosCmpMaskReg, mask);
    MicroAPI::MaskAnd(rightPosCmpMaskReg, bottomLeftCmpMaskReg, rightPosCmpMaskReg, mask);
    MicroAPI::MaskAnd(bottomPosCmpMaskReg, bottomRightCmpMaskReg, bottomPosCmpMaskReg, mask);

    MicroAPI::MaskAnd(topLeftCmpMaskReg, topPosCmpMaskReg, leftPosCmpMaskReg, mask);
    MicroAPI::MaskAnd(topRightCmpMaskReg, topPosCmpMaskReg, rightPosCmpMaskReg, mask);
    MicroAPI::MaskAnd(bottomLeftCmpMaskReg, bottomPosCmpMaskReg, leftPosCmpMaskReg, mask);
    MicroAPI::MaskAnd(bottomRightCmpMaskReg, bottomPosCmpMaskReg, rightPosCmpMaskReg, mask);

    MicroAPI::Muls(topPosReg, topPosReg, width, mask);
    MicroAPI::Muls(bottomPosReg, bottomPosReg, width, mask);

    MicroAPI::Adds(topPosReg, topPosReg, batchOffset, mask);
    MicroAPI::Adds(bottomPosReg, bottomPosReg, batchOffset, mask);

    MicroAPI::Add(topLeftReg, topPosReg, leftPosReg, mask);
    MicroAPI::Add(topRightReg, topPosReg, rightPosReg, mask);
    MicroAPI::Add(bottomLeftReg, bottomPosReg, leftPosReg, mask);
    MicroAPI::Add(bottomRightReg, bottomPosReg, rightPosReg, mask);
    RegTensor<int32_t> zeroReg;
    RegTensor<int32_t> validReg;
    // Anchor at the first valid neighbor; the low four bits encode its valid neighbors.
    MicroAPI::Duplicate(zeroReg, 0, mask);
    MicroAPI::Select(bottomRightReg, bottomRightReg, zeroReg, bottomRightCmpMaskReg);
    MicroAPI::Select(bottomLeftReg, bottomLeftReg, bottomRightReg, bottomLeftCmpMaskReg);
    MicroAPI::Select(topRightReg, topRightReg, bottomLeftReg, topRightCmpMaskReg);
    MicroAPI::Select(topLeftReg, topLeftReg, topRightReg, topLeftCmpMaskReg);
    MicroAPI::Muls(topLeftReg, topLeftReg, output.inChannels, mask);
    MicroAPI::Duplicate(validReg, 1, mask);
    MicroAPI::Select(validReg, validReg, zeroReg, topLeftCmpMaskReg);
    MicroAPI::Add(topLeftReg, topLeftReg, validReg, mask);
    MicroAPI::Duplicate(validReg, 2, mask);
    MicroAPI::Select(validReg, validReg, zeroReg, topRightCmpMaskReg);
    MicroAPI::Add(topLeftReg, topLeftReg, validReg, mask);
    MicroAPI::Duplicate(validReg, 4, mask);
    MicroAPI::Select(validReg, validReg, zeroReg, bottomLeftCmpMaskReg);
    MicroAPI::Add(topLeftReg, topLeftReg, validReg, mask);
    MicroAPI::Duplicate(validReg, 8, mask);
    MicroAPI::Select(validReg, validReg, zeroReg, bottomRightCmpMaskReg);
    MicroAPI::Add(topLeftReg, topLeftReg, validReg, mask);
    if constexpr (BATCHED) {
        RegTensor<int32_t> index;
        MicroAPI::Arange(index, 0);
        MicroAPI::Muls(index, index, output.spatialStride, mask);
        MicroAPI::Adds(index, index, (int32_t)point, mask);
        uint32_t elements = output.kernelElements;
        auto valid = MicroAPI::UpdateMask<int32_t>(elements);
        MicroAPI::Scatter(output.offsets, topLeftReg, (RegTensor<uint32_t> &)index, valid);
    } else {
        MicroAPI::DataCopy(output.offsets, topLeftReg, mask);
    }
}

template <typename T, bool BATCHED = false>
__aicore__ inline void ComputeOffsetAndWeightVfImpl(const PackedPointOffsetOutput &offsetOutput,
    LocalTensor<T> fracHeightLocal, LocalTensor<T> fracWidthLocal, LocalTensor<T> inputOffsetLocal,
    LocalTensor<int32_t> &innerKernelHeightOffsetLocal, LocalTensor<int32_t> &innerKernelWidthOffsetLocal,
    int32_t taskOffset, int32_t featureMapSize, int32_t outHeightSize, int32_t outWidthSize, int32_t kh, int32_t kw,
    uint16_t points = 1) {
    __local_mem__ T *fracHeightPtr = (__local_mem__ T *)fracHeightLocal.GetPhyAddr();
    __local_mem__ T *fracWeightPtr = (__local_mem__ T *)fracWidthLocal.GetPhyAddr();
    __local_mem__ T *inputOffsetPtr = (__local_mem__ T *)inputOffsetLocal.GetPhyAddr();
    __local_mem__ int32_t *innerKernelHeightOffsetPtr =
        (__local_mem__ int32_t *)innerKernelHeightOffsetLocal.GetPhyAddr();
    __local_mem__ int32_t *innerKernelWidthOffsetPtr =
        (__local_mem__ int32_t *)innerKernelWidthOffsetLocal.GetPhyAddr();

    int32_t batchIdx = taskOffset / featureMapSize;
    int32_t hOutIdx = (taskOffset % (featureMapSize)) / outWidthSize;
    int32_t wOutIdx = taskOffset % outWidthSize;
    int32_t batchOffset = batchIdx * featureMapSize;
    int32_t hOffset = hOutIdx - kh / 2;
    int32_t wOffset = wOutIdx - kw / 2;

    constexpr int32_t blockElements = UB_BLOCK_BYTE_SIZE / sizeof(T);
    const int32_t offsetStride = (2 * kh * kw + blockElements - 1) / blockElements * blockElements;
    const int32_t kernelStride = (kh * kw + blockElements - 1) / blockElements * blockElements;
    __VEC_SCOPE__ {
        MicroAPI::RegTensor<T> vReg0;
        MicroAPI::RegTensor<T> vReg1;
        MicroAPI::RegTensor<T> vReg2;
        MicroAPI::RegTensor<T> vReg3;
        MicroAPI::RegTensor<T> vReg4;
        MicroAPI::RegTensor<T> vReg5;

        MicroAPI::RegTensor<float> vFloatReg0;
        MicroAPI::RegTensor<float> vFloatReg1;

        MicroAPI::RegTensor<int32_t> topPosReg;
        MicroAPI::RegTensor<int32_t> leftPosReg;

        MicroAPI::RegTensor<int32_t> vConstReg0; // for const innerKHOffset
        MicroAPI::RegTensor<int32_t> vConstReg1; // for const innerKWOffset

        MaskReg mask = MicroAPI::CreateMask<T, MaskPattern::ALL>();
        MaskReg maskInt32 = MicroAPI::CreateMask<int32_t, MaskPattern::ALL>();

        RegTensor<int32_t> baseH, baseW;
        MicroAPI::DataCopy(baseH, innerKernelHeightOffsetPtr);
        MicroAPI::DataCopy(baseW, innerKernelWidthOffsetPtr);
        for (uint16_t point = 0; point < (BATCHED ? points : 1); ++point) {
            MicroAPI::DataCopy(vReg0, inputOffsetPtr + point * offsetStride);

            MicroAPI::Adds(vConstReg0, baseH, hOffset, maskInt32);
            MicroAPI::Adds(vConstReg1, baseW, wOffset, maskInt32);

            if (std::is_same<T, float>::value) {
                static constexpr MicroAPI::CastTrait castTrait0 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr MicroAPI::CastTrait castTrait1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                MicroAPI::DeInterleave(vReg2, vReg3, vReg0, vReg1);
                MicroAPI::Cast<T, int32_t, castTrait0>(vReg0, vConstReg0, mask);
                MicroAPI::Cast<T, int32_t, castTrait1>(vReg1, vConstReg1, mask);
                MicroAPI::Add(vReg2, vReg2, vReg0, mask);
                MicroAPI::Add(vReg3, vReg3, vReg1, mask);
            } else {
                static constexpr MicroAPI::CastTrait castTraitI2F = {MicroAPI::RegLayout::ZERO,
                    MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr MicroAPI::CastTrait castTrait0 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr MicroAPI::CastTrait castTrait1 = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

                MicroAPI::Cast<float, int32_t, castTraitI2F>(vFloatReg0, vConstReg0, maskInt32);
                MicroAPI::Cast<float, int32_t, castTraitI2F>(vFloatReg1, vConstReg1, maskInt32);
                MicroAPI::Cast<T, float, castTrait0>(vReg2, vFloatReg0, mask);
                MicroAPI::Cast<T, float, castTrait1>(vReg3, vFloatReg1, mask);
                MicroAPI::Add(vReg0, vReg0, vReg2, mask);
                MicroAPI::Add(vReg0, vReg0, vReg3, mask);
                MicroAPI::DeInterleave(vReg2, vReg3, vReg0, vReg1);
            }

            MicroAPI::Truncate<T, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(vReg4, vReg2, mask); // vReg2: topPos
            MicroAPI::Truncate<T, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(vReg5, vReg3, mask); // vReg3: leftPos

            MicroAPI::Sub(vReg2, vReg2, vReg4, mask); // vReg0: fracH
            MicroAPI::Sub(vReg3, vReg3, vReg5, mask); // vReg1: fracW

            // 搬出 weight
            MicroAPI::DataCopy(fracHeightPtr + point * kernelStride, vReg2, mask);
            MicroAPI::DataCopy(fracWeightPtr + point * kernelStride, vReg3, mask);

            if (std::is_same<T, float>::value) {
                static constexpr MicroAPI::CastTrait castTrait2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                MicroAPI::Cast<int32_t, T, castTrait2>(topPosReg, vReg4, mask);
                static constexpr MicroAPI::CastTrait castTrait3 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                MicroAPI::Cast<int32_t, T, castTrait3>(leftPosReg, vReg5, mask);
            } else {
                static constexpr MicroAPI::CastTrait castTrait2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                MicroAPI::Cast<int32_t, T, castTrait2>(topPosReg, vReg0, mask);
                static constexpr MicroAPI::CastTrait castTrait3 = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::NO_SAT,
                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                MicroAPI::Cast<int32_t, T, castTrait3>(leftPosReg, vReg0, mask);
            }

            StoreOffsets<BATCHED>(
                offsetOutput, topPosReg, leftPosReg, outHeightSize, outWidthSize, batchOffset, maskInt32, point);
            if constexpr (BATCHED) {
                if (++wOffset == outWidthSize - kw / 2) {
                    wOffset = -kw / 2;
                    if (++hOffset == outHeightSize - kh / 2) {
                        hOffset = -kh / 2;
                        batchOffset += featureMapSize;
                    }
                }
            }
        }
    }
}

// FP16 C=CO256 metadata candidate; scalar fallback handles row and task tails.
__aicore__ inline void StoreOffsetsFourPoints(const PackedPointOffsetOutput &output, RegTensor<int32_t> &topPosReg,
    RegTensor<int32_t> &leftPosReg, int32_t height, int32_t width, int32_t batchOffset, MaskReg &mask,
    RegTensor<uint32_t> &index, MaskReg &valid) {
    RegTensor<int32_t> zeroReg;
    MicroAPI::Duplicate(zeroReg, 0, mask);
    if (height > 0 && width > 0) {
        RegTensor<int32_t> bottomPosReg, rightPosReg;
        MaskReg topValid, bottomValid, leftValid, rightValid, anyValid;
        MicroAPI::Adds(bottomPosReg, topPosReg, 1, mask);
        MicroAPI::Adds(rightPosReg, leftPosReg, 1, mask);

        // Positive int32 extents: unsigned(x) < extent is exactly 0 <= x < extent.
        // Reinterpret the existing CAST_FLOOR result; do not change floating-point conversion.
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
            topValid, (RegTensor<uint32_t> &)topPosReg, static_cast<uint32_t>(height), mask);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
            bottomValid, (RegTensor<uint32_t> &)bottomPosReg, static_cast<uint32_t>(height), mask);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
            leftValid, (RegTensor<uint32_t> &)leftPosReg, static_cast<uint32_t>(width), mask);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
            rightValid, (RegTensor<uint32_t> &)rightPosReg, static_cast<uint32_t>(width), mask);

        // Valid neighbors are the Cartesian product of valid rows and valid columns.
        // The first valid row and column therefore give the TL, TR, BL, BR anchor order.
        MicroAPI::Select(topPosReg, topPosReg, bottomPosReg, topValid);
        MicroAPI::Select(leftPosReg, leftPosReg, rightPosReg, leftValid);
        MicroAPI::Muls(topPosReg, topPosReg, width, mask);
        MicroAPI::Adds(topPosReg, topPosReg, batchOffset, mask);
        MicroAPI::Add(topPosReg, topPosReg, leftPosReg, mask);
        MicroAPI::Muls(topPosReg, topPosReg, output.inChannels, mask);

        RegTensor<int32_t> rowBits, bottomBit, neighborBits;
        MicroAPI::Duplicate(rowBits, 1, mask);
        MicroAPI::Select(rowBits, rowBits, zeroReg, topValid);
        MicroAPI::Duplicate(bottomBit, 4, mask);
        MicroAPI::Select(bottomBit, bottomBit, zeroReg, bottomValid);
        MicroAPI::Add(rowBits, rowBits, bottomBit, mask);
        MicroAPI::Select(neighborBits, rowBits, zeroReg, leftValid);
        MicroAPI::Muls(rowBits, rowBits, 2, mask);
        MicroAPI::Select(rowBits, rowBits, zeroReg, rightValid);
        MicroAPI::Add(neighborBits, neighborBits, rowBits, mask);

        // Clear the complete anchor, including batchOffset, when every neighbor is invalid.
        MicroAPI::CompareScalar<int32_t, CMPMODE::NE>(anyValid, neighborBits, 0, mask);
        MicroAPI::Select(topPosReg, topPosReg, zeroReg, anyValid);
        MicroAPI::Add(topPosReg, topPosReg, neighborBits, mask);
        MicroAPI::Scatter(output.offsets, topPosReg, index, valid);
    } else {
        // A non-positive extent made every original signed range test false as well.
        MicroAPI::Scatter(output.offsets, zeroReg, index, valid);
    }
}

template <typename T>
__aicore__ inline void ComputeOffsetAndWeightFourPointsVf(const PackedPointOffsetOutput &offsetOutput,
    LocalTensor<T> fracHeightLocal, LocalTensor<T> fracWidthLocal, LocalTensor<T> inputOffsetLocal, int32_t taskOffset,
    int32_t featureMapSize, int32_t outHeightSize, int32_t outWidthSize, uint16_t points) {
    __local_mem__ T *fracHeightPtr = (__local_mem__ T *)fracHeightLocal.GetPhyAddr();
    __local_mem__ T *fracWeightPtr = (__local_mem__ T *)fracWidthLocal.GetPhyAddr();
    __local_mem__ T *inputOffsetPtr = (__local_mem__ T *)inputOffsetLocal.GetPhyAddr();

    int32_t batchIdx = taskOffset / featureMapSize;
    int32_t hOutIdx = (taskOffset % (featureMapSize)) / outWidthSize;
    int32_t wOutIdx = taskOffset % outWidthSize;
    int32_t batchOffset = batchIdx * featureMapSize;
    int32_t hOffset = hOutIdx - KERNEL_H / 2;
    int32_t wOffset = wOutIdx - KERNEL_W / 2;

    constexpr int32_t blockElements = UB_BLOCK_BYTE_SIZE / sizeof(T);
    constexpr int32_t offsetStride = (OFFSET_ELEMS + blockElements - 1) / blockElements * blockElements;
    constexpr int32_t kernelStride = (MASK_ELEMS + blockElements - 1) / blockElements * blockElements;
    __VEC_SCOPE__ {
        MicroAPI::RegTensor<T> vReg0;
        MicroAPI::RegTensor<T> vReg1;
        MicroAPI::RegTensor<T> vReg2;
        MicroAPI::RegTensor<T> vReg3;
        MicroAPI::RegTensor<T> vReg4;
        MicroAPI::RegTensor<T> vReg5;

        MicroAPI::RegTensor<float> vFloatReg0;
        MicroAPI::RegTensor<float> vFloatReg1;

        MicroAPI::RegTensor<int32_t> topPosReg;
        MicroAPI::RegTensor<int32_t> leftPosReg;

        MicroAPI::RegTensor<int32_t> vConstReg0; // for const innerKHOffset
        MicroAPI::RegTensor<int32_t> vConstReg1; // for const innerKWOffset

        MaskReg mask = MicroAPI::CreateMask<T, MaskPattern::ALL>();
        MaskReg maskInt32 = MicroAPI::CreateMask<int32_t, MaskPattern::ALL>();

        // Four padded 16-kernel rows fit in one 64-lane int32 register.
        // Offset input is four padded 32-half rows, exactly one 256-byte load.
        RegTensor<float> laneFloat, groupFloat, kernelFloat, heightFloat, widthFloat, tempFloat;
        RegTensor<int32_t> baseH, baseW, groupIndex, kernelIndex, addressBase, addressIndex;
        MaskReg kernelValid;
        static constexpr MicroAPI::CastTrait indexCast = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
            MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
        MicroAPI::Arange(laneFloat, 0);
        MicroAPI::Muls(tempFloat, laneFloat, 1.0f / kernelStride, maskInt32);
        MicroAPI::Truncate<float, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(groupFloat, tempFloat, maskInt32);
        MicroAPI::Muls(tempFloat, groupFloat, static_cast<float>(kernelStride), maskInt32);
        MicroAPI::Sub(kernelFloat, laneFloat, tempFloat, maskInt32);
        MicroAPI::Muls(tempFloat, kernelFloat, 1.0f / KERNEL_W, maskInt32);
        MicroAPI::Truncate<float, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(heightFloat, tempFloat, maskInt32);
        MicroAPI::Muls(tempFloat, heightFloat, static_cast<float>(KERNEL_W), maskInt32);
        MicroAPI::Sub(widthFloat, kernelFloat, tempFloat, maskInt32);
        MicroAPI::Add(widthFloat, widthFloat, groupFloat, maskInt32);
        MicroAPI::Cast<int32_t, float, indexCast>(baseH, heightFloat, maskInt32);
        MicroAPI::Cast<int32_t, float, indexCast>(baseW, widthFloat, maskInt32);
        MicroAPI::Cast<int32_t, float, indexCast>(groupIndex, groupFloat, maskInt32);
        MicroAPI::Cast<int32_t, float, indexCast>(kernelIndex, kernelFloat, maskInt32);
        MicroAPI::Muls(addressBase, kernelIndex, offsetOutput.spatialStride, maskInt32);
        MicroAPI::Add(addressBase, addressBase, groupIndex, maskInt32);
        MicroAPI::CompareScalar<int32_t, CMPMODE::LT>(kernelValid, kernelIndex, KERNEL_POINTS, maskInt32);
        for (uint16_t group = 0; group < (points + 3) / 4; ++group) {
            const uint16_t firstPoint = group * 4;
            const uint16_t groupSize = points - firstPoint < 4 ? points - firstPoint : 4;
            const bool packed = groupSize == 4 && wOffset + 3 < outWidthSize - KERNEL_W / 2;
            const uint16_t iterations = packed ? 1 : groupSize;
            // Canonical VF loop increments: a crossing/tail group executes one point per iteration.
            for (uint16_t localPoint = 0; localPoint < iterations; ++localPoint) {
                const uint16_t point = firstPoint + localPoint;
                const uint16_t activePoints = packed ? 4 : 1;
                uint32_t fractionElements = activePoints * kernelStride;
                auto fractionMask = MicroAPI::UpdateMask<T>(fractionElements);
                uint32_t addressElements = activePoints * kernelStride;
                auto addressMask = MicroAPI::UpdateMask<int32_t>(addressElements);
                MicroAPI::MaskAnd(addressMask, addressMask, kernelValid, maskInt32);
                MicroAPI::Adds(addressIndex, addressBase, (int32_t)point, maskInt32);
                MicroAPI::DataCopy(vReg0, inputOffsetPtr + point * offsetStride);

                MicroAPI::Adds(vConstReg0, baseH, hOffset, maskInt32);
                MicroAPI::Adds(vConstReg1, baseW, wOffset, maskInt32);

                if (std::is_same<T, float>::value) {
                    static constexpr MicroAPI::CastTrait castTrait0 = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr MicroAPI::CastTrait castTrait1 = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    MicroAPI::DeInterleave(vReg2, vReg3, vReg0, vReg1);
                    MicroAPI::Cast<T, int32_t, castTrait0>(vReg0, vConstReg0, mask);
                    MicroAPI::Cast<T, int32_t, castTrait1>(vReg1, vConstReg1, mask);
                    MicroAPI::Add(vReg2, vReg2, vReg0, mask);
                    MicroAPI::Add(vReg3, vReg3, vReg1, mask);
                } else {
                    static constexpr MicroAPI::CastTrait castTraitI2F = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr MicroAPI::CastTrait castTrait0 = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr MicroAPI::CastTrait castTrait1 = {MicroAPI::RegLayout::ONE,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

                    MicroAPI::Cast<float, int32_t, castTraitI2F>(vFloatReg0, vConstReg0, maskInt32);
                    MicroAPI::Cast<float, int32_t, castTraitI2F>(vFloatReg1, vConstReg1, maskInt32);
                    MicroAPI::Cast<T, float, castTrait0>(vReg2, vFloatReg0, mask);
                    MicroAPI::Cast<T, float, castTrait1>(vReg3, vFloatReg1, mask);
                    MicroAPI::Add(vReg0, vReg0, vReg2, mask);
                    MicroAPI::Add(vReg0, vReg0, vReg3, mask);
                    MicroAPI::DeInterleave(vReg2, vReg3, vReg0, vReg1);
                }

                MicroAPI::Truncate<T, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(
                    vReg4, vReg2, mask); // vReg2: topPos
                MicroAPI::Truncate<T, RoundMode::CAST_FLOOR, MaskMergeMode::ZEROING>(
                    vReg5, vReg3, mask); // vReg3: leftPos

                MicroAPI::Sub(vReg2, vReg2, vReg4, mask); // vReg0: fracH
                MicroAPI::Sub(vReg3, vReg3, vReg5, mask); // vReg1: fracW

                // 搬出 weight
                MicroAPI::DataCopy(fracHeightPtr + point * kernelStride, vReg2, fractionMask);
                MicroAPI::DataCopy(fracWeightPtr + point * kernelStride, vReg3, fractionMask);

                if (std::is_same<T, float>::value) {
                    static constexpr MicroAPI::CastTrait castTrait2 = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                    MicroAPI::Cast<int32_t, T, castTrait2>(topPosReg, vReg4, mask);
                    static constexpr MicroAPI::CastTrait castTrait3 = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                    MicroAPI::Cast<int32_t, T, castTrait3>(leftPosReg, vReg5, mask);
                } else {
                    static constexpr MicroAPI::CastTrait castTrait2 = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                    MicroAPI::Cast<int32_t, T, castTrait2>(topPosReg, vReg0, mask);
                    static constexpr MicroAPI::CastTrait castTrait3 = {MicroAPI::RegLayout::ONE,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                    MicroAPI::Cast<int32_t, T, castTrait3>(leftPosReg, vReg0, mask);
                }

                StoreOffsetsFourPoints(offsetOutput, topPosReg, leftPosReg, outHeightSize, outWidthSize, batchOffset,
                    maskInt32, (RegTensor<uint32_t> &)addressIndex, addressMask);
                wOffset += activePoints;
                if (wOffset == outWidthSize - KERNEL_W / 2) {
                    wOffset = -KERNEL_W / 2;
                    if (++hOffset == outHeightSize - KERNEL_H / 2) {
                        hOffset = -KERNEL_H / 2;
                        batchOffset += featureMapSize;
                    }
                }
            }
        }
    }
}

} // namespace DeformableConv2dDetail

template <typename T>
__aicore__ inline void ComputeOffsetAndWeightVf(LocalTensor<int32_t> pointOffsetLocal, LocalTensor<T> fracHeightLocal,
    LocalTensor<T> fracWidthLocal, LocalTensor<T> inputOffsetLocal, LocalTensor<int32_t> &innerKernelHeightOffsetLocal,
    LocalTensor<int32_t> &innerKernelWidthOffsetLocal, int32_t taskOffset, int32_t featureMapSize,
    int32_t outHeightSize, int32_t outWidthSize, int32_t kh, int32_t kw, int32_t inChannels) {
    DeformableConv2dDetail::PackedPointOffsetOutput output{
        (__local_mem__ int32_t *)pointOffsetLocal.GetPhyAddr(), inChannels};
    DeformableConv2dDetail::ComputeOffsetAndWeightVfImpl<T>(output, fracHeightLocal, fracWidthLocal, inputOffsetLocal,
        innerKernelHeightOffsetLocal, innerKernelWidthOffsetLocal, taskOffset, featureMapSize, outHeightSize,
        outWidthSize, kh, kw);
}

// ZERO_PAD=false requires the consumer to mask invalid corners before arithmetic.
template <typename T, bool LOAD = true, bool ZERO_PAD = true>
__aicore__ inline void CopyFeatureRow(const LocalTensor<T> &local, const GlobalTensor<T> &global, int32_t channels,
    int32_t channelStride, int32_t localStride, int32_t encoded) {
    const int32_t valid = encoded & 3, offset = encoded & ~3;
    if (valid == 3) {
        const uint16_t blocks = channels == channelStride ? 1 : 2;
        const uint32_t bytes = (channels == channelStride ? 2 : 1) * channels * sizeof(T);
        const uint32_t gap = (channelStride - channels) * sizeof(T);
        if constexpr (LOAD) {
            DataCopyPad(local, global[offset], {blocks, bytes, gap, 0, 0}, {false, 0, 0, 0});
        } else {
            DataCopyPad(global[offset], local, {blocks, bytes, 0, gap, 0});
        }
    } else {
        for (int32_t side = 0; side < 2; ++side) {
            if ((valid & (1 << side)) != 0) {
                if constexpr (LOAD) {
                    DataCopyPad(local[side * localStride], global[offset],
                        {1, (uint32_t)(channels * sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
                } else {
                    DataCopyPad(
                        global[offset], local[side * localStride], {1, (uint32_t)(channels * sizeof(T)), 0, 0, 0});
                }
            } else if constexpr (LOAD && ZERO_PAD) {
                Duplicate(local[side * localStride], (T)0, channels);
            }
        }
    }
}

template <typename T, bool LOAD = true, bool ZERO_PAD = true>
__aicore__ inline void CopyFeatureQuad(const LocalTensor<T> &top, const LocalTensor<T> &bottom,
    const GlobalTensor<T> &global, int32_t channels, int32_t channelStride, int32_t localStride, int32_t rowStride,
    uint32_t gmRowGapBytes, int32_t encoded) {
    const int32_t valid = encoded & 15, offset = encoded & ~15;
    if (channels == channelStride && valid == 15) {
        if constexpr (LOAD) {
            DataCopyPad(
                top, global[offset], {2, (uint32_t)(2 * channels * sizeof(T)), gmRowGapBytes, 0, 0}, {false, 0, 0, 0});
        } else {
            DataCopyPad(global[offset], top, {2, (uint32_t)(2 * channels * sizeof(T)), 0, gmRowGapBytes, 0});
        }
    } else {
        const int32_t topValid = valid & 3;
        const int32_t bottomOffset = topValid != 0 ? offset + rowStride : offset;
        CopyFeatureRow<T, LOAD, ZERO_PAD>(top, global, channels, channelStride, localStride, offset | topValid);
        CopyFeatureRow<T, LOAD, ZERO_PAD>(
            bottom, global, channels, channelStride, localStride, bottomOffset | (valid >> 2));
    }
}

template <class P>
__aicore__ inline void ComputeColumnAndGradients(LocalTensor<typename P::Type> partialXLocal,
    LocalTensor<typename P::Type> partialYLocal, LocalTensor<typename P::Type> partialMLocal,
    LocalTensor<typename P::Type> compactLocal, LocalTensor<typename P::Type> colLocal,
    LocalTensor<typename P::Type> dColLocal, LocalTensor<typename P::Type> topLocal,
    LocalTensor<typename P::Type> bottomLocal, LocalTensor<typename P::Type> gradTopLocal,
    LocalTensor<typename P::Type> gradBottomLocal, LocalTensor<typename P::Type> fhLocal,
    LocalTensor<typename P::Type> fwLocal, LocalTensor<typename P::Type> maskLocal, uint16_t tasks, uint16_t kernel,
    uint16_t n, LocalTensor<typename P::Type> outOffsetLocal, LocalTensor<typename P::Type> outMaskLocal) {
    using T = typename P::Type;
    using Index = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using SignedIndex = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;
    auto px = (__local_mem__ T *)partialXLocal.GetPhyAddr();
    auto py = (__local_mem__ T *)partialYLocal.GetPhyAddr();
    auto pm = (__local_mem__ T *)partialMLocal.GetPhyAddr();
    auto compact = (__local_mem__ T *)compactLocal.GetPhyAddr();
    auto col = (__local_mem__ T *)colLocal.GetPhyAddr();
    auto dcol = (__local_mem__ T *)dColLocal.GetPhyAddr();
    auto top = (__local_mem__ T *)topLocal.GetPhyAddr();
    auto bottom = (__local_mem__ T *)bottomLocal.GetPhyAddr();
    auto gradTop = (__local_mem__ T *)gradTopLocal.GetPhyAddr();
    auto gradBottom = (__local_mem__ T *)gradBottomLocal.GetPhyAddr();
    auto fh = (__local_mem__ T *)fhLocal.GetPhyAddr();
    auto fw = (__local_mem__ T *)fwLocal.GetPhyAddr();
    auto weights = (__local_mem__ T *)maskLocal.GetPhyAddr();
    auto outOffset = (__local_mem__ T *)outOffsetLocal.GetPhyAddr();
    auto outMask = (__local_mem__ T *)outMaskLocal.GetPhyAddr();
    constexpr auto dist = sizeof(T) == 2 ? MicroAPI::LoadDist::DIST_BRC_B16 : MicroAPI::LoadDist::DIST_BRC_B32;
    __VEC_SCOPE__ {
        Reg::RegTensor<T> bottomWeightReg, rightWeightReg, topWeightReg, leftWeightReg;
        Reg::RegTensor<T> negBottomWeightReg, negRightWeightReg, negTopWeightReg, negLeftWeightReg;
        Reg::RegTensor<T> topLeftWeightReg, topRightWeightReg, bottomLeftWeightReg, bottomRightWeightReg;
        Reg::RegTensor<T> topLeftFeaturesReg, topRightFeaturesReg, bottomLeftFeaturesReg, bottomRightFeaturesReg;
        Reg::RegTensor<T> pointWeightReg, gradXOffsetReg, gradYOffsetReg, gradPointWeightReg;
        Reg::RegTensor<T> img2colReg, img2colGradReg, blockX, blockY, blockMask;
        auto mask = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
        auto partialX = px + n / P::C0, partialY = py + n / P::C0, partialMask = pm + n / P::C0;
        Reg::UnalignReg sx, sy, sm;
        auto finalX = compact + 3 * P::VEC;
        auto finalY = finalX + P::BATCH * P::PARTIALS;
        auto finalM = finalY + P::BATCH * P::PARTIALS;
        for (uint16_t k = 0; k < tasks; ++k) {
            if constexpr (P::SLICES != 1) {
                partialX = px + k * P::STORED_PARTIALS + n / P::C0;
                partialY = py + k * P::STORED_PARTIALS + n / P::C0;
                partialMask = pm + k * P::STORED_PARTIALS + n / P::C0;
                if (n + P::N == P::C) {
                    uint32_t savedCount = P::STORED_PARTIALS;
                    auto savedMask = Reg::UpdateMask<T>(savedCount);
                    Reg::LoadAlign(blockX, px + k * P::STORED_PARTIALS);
                    Reg::LoadAlign(blockY, py + k * P::STORED_PARTIALS);
                    Reg::LoadAlign(blockMask, pm + k * P::STORED_PARTIALS);
                    Reg::StoreAlign(finalX + k * P::PARTIALS, blockX, savedMask);
                    Reg::StoreAlign(finalY + k * P::PARTIALS, blockY, savedMask);
                    Reg::StoreAlign(finalM + k * P::PARTIALS, blockMask, savedMask);
                    partialX = finalX + k * P::PARTIALS + n / P::C0;
                    partialY = finalY + k * P::PARTIALS + n / P::C0;
                    partialMask = finalM + k * P::PARTIALS + n / P::C0;
                }
            }
            Reg::DataCopy<T, dist>(bottomWeightReg, fh + k * P::KERNEL_STRIDE + kernel);
            Reg::DataCopy<T, dist>(rightWeightReg, fw + k * P::KERNEL_STRIDE + kernel);
            Reg::DataCopy<T, dist>(pointWeightReg, weights + k * P::KERNEL_STRIDE + kernel);
            DeformableConv2dDetail::ComputeBilinearWeights(bottomWeightReg, rightWeightReg, topWeightReg, leftWeightReg,
                topLeftWeightReg, topRightWeightReg, bottomLeftWeightReg, bottomRightWeightReg, mask);
            Reg::Muls(negLeftWeightReg, leftWeightReg, -1, mask);
            Reg::Muls(negRightWeightReg, rightWeightReg, -1, mask);
            Reg::Muls(negTopWeightReg, topWeightReg, -1, mask);
            Reg::Muls(negBottomWeightReg, bottomWeightReg, -1, mask);
            for (uint16_t i = 0; i < static_cast<uint16_t>(P::N / P::VEC); ++i) {
                const uint32_t pos = 4 * k * P::N + i * P::VEC;
                Reg::LoadAlign(topLeftFeaturesReg, top + pos);
                Reg::LoadAlign(topRightFeaturesReg, top + pos + P::N);
                Reg::LoadAlign(bottomLeftFeaturesReg, bottom + pos);
                Reg::LoadAlign(bottomRightFeaturesReg, bottom + pos + P::N);
                Reg::LoadAlign(img2colGradReg, dcol + k * P::N + i * P::VEC);
                // compute img2colMat
                DeformableConv2dDetail::InterpolateBilinear(img2colReg, topLeftFeaturesReg, topRightFeaturesReg,
                    bottomLeftFeaturesReg, bottomRightFeaturesReg, topLeftWeightReg, topRightWeightReg,
                    bottomLeftWeightReg, bottomRightWeightReg, mask);

                // compute offset
                // Bottom Right
                MicroAPI::Mul(gradXOffsetReg, bottomRightFeaturesReg, rightWeightReg, mask);
                MicroAPI::Mul(gradYOffsetReg, bottomRightFeaturesReg, bottomWeightReg, mask);

                // Bottom Left
                MicroAPI::MulAddDst(gradXOffsetReg, bottomLeftFeaturesReg, leftWeightReg, mask);
                MicroAPI::MulAddDst(gradYOffsetReg, bottomLeftFeaturesReg, negBottomWeightReg, mask);

                // top right
                MicroAPI::MulAddDst(gradXOffsetReg, topRightFeaturesReg, negRightWeightReg, mask);
                MicroAPI::MulAddDst(gradYOffsetReg, topRightFeaturesReg, topWeightReg, mask);

                // top left
                MicroAPI::MulAddDst(gradXOffsetReg, topLeftFeaturesReg, negLeftWeightReg, mask);
                MicroAPI::MulAddDst(gradYOffsetReg, topLeftFeaturesReg, negTopWeightReg, mask);

                MicroAPI::Mul(gradXOffsetReg, gradXOffsetReg, pointWeightReg, mask);
                MicroAPI::Mul(gradYOffsetReg, gradYOffsetReg, pointWeightReg, mask);

                MicroAPI::Mul(gradXOffsetReg, gradXOffsetReg, img2colGradReg, mask);
                MicroAPI::Mul(gradYOffsetReg, gradYOffsetReg, img2colGradReg, mask);

                MicroAPI::Mul(gradPointWeightReg, img2colReg, img2colGradReg, mask);

                Reg::ReduceDataBlock<Reg::ReduceType::SUM>(blockX, gradXOffsetReg, mask);
                Reg::ReduceDataBlock<Reg::ReduceType::SUM>(blockY, gradYOffsetReg, mask);
                Reg::ReduceDataBlock<Reg::ReduceType::SUM>(blockMask, gradPointWeightReg, mask);
                Reg::StoreUnAlign(partialX, blockX, sx, 8);
                Reg::StoreUnAlign(partialY, blockY, sy, 8);
                Reg::StoreUnAlign(partialMask, blockMask, sm, 8);
                {
                    Reg::Mul(img2colGradReg, img2colGradReg, pointWeightReg, mask);
                    Reg::Mul(topLeftFeaturesReg, img2colGradReg, topLeftWeightReg, mask);
                    Reg::Mul(topRightFeaturesReg, img2colGradReg, topRightWeightReg, mask);
                    Reg::Mul(bottomLeftFeaturesReg, img2colGradReg, bottomLeftWeightReg, mask);
                    Reg::Mul(bottomRightFeaturesReg, img2colGradReg, bottomRightWeightReg, mask);
                    Reg::StoreAlign(gradTop + pos, topLeftFeaturesReg, mask);
                    Reg::StoreAlign(gradTop + pos + P::N, topRightFeaturesReg, mask);
                    Reg::StoreAlign(gradBottom + pos, bottomLeftFeaturesReg, mask);
                    Reg::StoreAlign(gradBottom + pos + P::N, bottomRightFeaturesReg, mask);
                }
                Reg::Mul(img2colReg, img2colReg, pointWeightReg, mask);
                Reg::StoreAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY>(
                    col + i * P::VEC * P::BATCH + k * P::C0, img2colReg, P::BATCH, mask);
            }
            if constexpr (P::SLICES != 1) {
                Reg::StoreUnAlignPost(partialX, sx, 0);
                Reg::StoreUnAlignPost(partialY, sy, 0);
                Reg::StoreUnAlignPost(partialMask, sm, 0);
            }
        }
        if constexpr (P::SLICES == 1) {
            Reg::StoreUnAlignPost(partialX, sx, 0);
            Reg::StoreUnAlignPost(partialY, sy, 0);
            Reg::StoreUnAlignPost(partialMask, sm, 0);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        // Keep the original block partials and whole-channel reduction tree.
        // No sum or type conversion is performed at an N-slab boundary.
        if (n + P::N == P::C) {
            uint32_t partialCount = P::PARTIALS;
            auto partialMaskReg = Reg::UpdateMask<T>(partialCount);
            Reg::RegTensor<T> x, y, m, sumX, sumY, sumM;
            auto cx = compact, cy = compact + P::VEC, cm = compact + 2 * P::VEC;
            auto rx = P::SLICES == 1 ? px : finalX;
            auto ry = P::SLICES == 1 ? py : finalY;
            auto rm = P::SLICES == 1 ? pm : finalM;
            Reg::UnalignReg cxStore, cyStore, cmStore;
            if constexpr (sizeof(T) == 2 && P::C == 256 && P::CO == 256) {
                // Preserve the same 16-channel partials and the same final
                // ReduceDataBlock tree. Scatter each group of eight final sums
                // directly, without the compact store/barrier/reload round trip.
                Reg::RegTensor<SignedIndex> signedLane;
                Reg::RegTensor<Index> offsetBase, maskBase, offsetIndex, maskIndex;
                Reg::Arange(signedLane, (SignedIndex)0);
                auto &lane = (Reg::RegTensor<Index> &)signedLane;
                Reg::Muls(offsetBase, lane, (Index)P::OFFSET_STRIDE, mask);
                Reg::Muls(maskBase, lane, (Index)P::KERNEL_STRIDE, mask);
                uint32_t remainingPartials = tasks * P::PARTIALS;
                for (uint16_t k = 0; k < tasks; k += 8) {
                    auto batchMask = Reg::UpdateMask<T>(remainingPartials);
                    Reg::LoadAlign(x, rx + k * P::PARTIALS);
                    Reg::LoadAlign(y, ry + k * P::PARTIALS);
                    Reg::LoadAlign(m, rm + k * P::PARTIALS);
                    Reg::ReduceDataBlock<Reg::ReduceType::SUM>(sumX, x, batchMask);
                    Reg::ReduceDataBlock<Reg::ReduceType::SUM>(sumY, y, batchMask);
                    Reg::ReduceDataBlock<Reg::ReduceType::SUM>(sumM, m, batchMask);
                    uint32_t resultCount = tasks - k < 8 ? tasks - k : 8;
                    auto resultMask = Reg::UpdateMask<T>(resultCount);
                    Reg::Adds(offsetIndex, offsetBase, (Index)(k * P::OFFSET_STRIDE + kernel), resultMask);
                    Reg::Scatter(outOffset, sumX, offsetIndex, resultMask);
                    Reg::Adds(offsetIndex, offsetIndex, (Index)DeformableConv2dDetail::KERNEL_POINTS, resultMask);
                    Reg::Scatter(outOffset, sumY, offsetIndex, resultMask);
                    Reg::Adds(maskIndex, maskBase, (Index)(k * P::KERNEL_STRIDE + kernel), resultMask);
                    Reg::Scatter(outMask, sumM, maskIndex, resultMask);
                }
            } else {
                if constexpr (P::PARTIALS == P::C0) {
                    uint32_t remainingPartials = tasks * P::PARTIALS;
                    for (uint16_t k = 0; k < tasks; k += 8) {
                        auto batchMask = Reg::UpdateMask<T>(remainingPartials);
                        Reg::LoadAlign(x, rx + k * P::PARTIALS);
                        Reg::LoadAlign(y, ry + k * P::PARTIALS);
                        Reg::LoadAlign(m, rm + k * P::PARTIALS);
                        Reg::ReduceDataBlock<Reg::ReduceType::SUM>(sumX, x, batchMask);
                        Reg::ReduceDataBlock<Reg::ReduceType::SUM>(sumY, y, batchMask);
                        Reg::ReduceDataBlock<Reg::ReduceType::SUM>(sumM, m, batchMask);
                        Reg::StoreUnAlign(cx, sumX, cxStore, 8);
                        Reg::StoreUnAlign(cy, sumY, cyStore, 8);
                        Reg::StoreUnAlign(cm, sumM, cmStore, 8);
                    }
                } else {
                    for (uint16_t k = 0; k < tasks; ++k) {
                        Reg::LoadAlign(x, rx + k * P::PARTIALS);
                        Reg::LoadAlign(y, ry + k * P::PARTIALS);
                        Reg::LoadAlign(m, rm + k * P::PARTIALS);
                        Reg::Reduce<Reg::ReduceType::SUM>(sumX, x, partialMaskReg);
                        Reg::Reduce<Reg::ReduceType::SUM>(sumY, y, partialMaskReg);
                        Reg::Reduce<Reg::ReduceType::SUM>(sumM, m, partialMaskReg);
                        Reg::StoreUnAlign(cx, sumX, cxStore, 1);
                        Reg::StoreUnAlign(cy, sumY, cyStore, 1);
                        Reg::StoreUnAlign(cm, sumM, cmStore, 1);
                    }
                }
                Reg::StoreUnAlignPost(cx, cxStore, 0);
                Reg::StoreUnAlignPost(cy, cyStore, 0);
                Reg::StoreUnAlignPost(cm, cmStore, 0);
                Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                Reg::LoadAlign(sumX, compact);
                Reg::LoadAlign(sumY, compact + P::VEC);
                Reg::LoadAlign(sumM, compact + 2 * P::VEC);
                Reg::RegTensor<SignedIndex> signedLane;
                Reg::RegTensor<Index> offsetIndex, maskIndex;
                Reg::Arange(signedLane, (SignedIndex)0);
                auto &lane = (Reg::RegTensor<Index> &)signedLane;
                uint32_t resultCount = tasks;
                auto resultMask = Reg::UpdateMask<T>(resultCount);
                Reg::Muls(offsetIndex, lane, (Index)P::OFFSET_STRIDE, resultMask);
                Reg::Adds(offsetIndex, offsetIndex, (Index)kernel, resultMask);
                Reg::Scatter(outOffset, sumX, offsetIndex, resultMask);
                Reg::Adds(offsetIndex, offsetIndex, (Index)DeformableConv2dDetail::KERNEL_POINTS, resultMask);
                Reg::Scatter(outOffset, sumY, offsetIndex, resultMask);
                Reg::Muls(maskIndex, lane, (Index)P::KERNEL_STRIDE, resultMask);
                Reg::Adds(maskIndex, maskIndex, (Index)kernel, resultMask);
                Reg::Scatter(outMask, sumM, maskIndex, resultMask);
            }
        }
    }
}

#endif // DEFORMABLE_CONV2D_UTILS_TILING_H
