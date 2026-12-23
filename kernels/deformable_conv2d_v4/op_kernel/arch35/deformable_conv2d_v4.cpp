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
#include "kernel_operator.h"
#include <stdint.h>

using namespace AscendC;

namespace {
constexpr int32_t FP32_ALIGN_ELEMENTS = 8;
constexpr float FLOAT_NEG_INF = -1e30f;
constexpr uint32_t VECTOR_ALIGN_ELEMENTS = 64;
constexpr uint32_t KERNEL_META_SLOTS = 3;
constexpr uint32_t TASK_META_SLOTS = 3;
constexpr uint32_t COMPACT_META_SLOTS = 2;
constexpr int32_t CORNER_VALID_TL = 1;
constexpr int32_t CORNER_VALID_TR = 2;
constexpr int32_t CORNER_VALID_BL = 4;
constexpr int32_t CORNER_VALID_BR = 8;
constexpr uint32_t SIMT_THREAD_NUM = 1024;

constexpr uint8_t COPY_OFFSET_TO_VEC_EVT = 5;
constexpr uint8_t VEC_TO_SCALAR_EVT = 7;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void DeformConvV4MetadataSimt(__ubuf__ float *rawArr,
    __ubuf__ float *p0WArr, __ubuf__ float *p0HArr, __ubuf__ int32_t *batchIdxArr, __ubuf__ float *kernelWArr,
    __ubuf__ float *kernelHArr, __ubuf__ float *lwArr, __ubuf__ float *lhArr, __ubuf__ float *maskArr,
    __ubuf__ int32_t *addressArr, __ubuf__ int32_t *stateArr, int32_t recordCount, int32_t groupCount,
    int32_t kernelCount, int32_t kernelStride, int32_t rawStride, int32_t width, int32_t height, int32_t rowStride,
    int32_t cChannels, int32_t batchImageElements, int32_t groupChannels, float halfWScale, float halfHScale,
    float offsetScale, float maskPadding) {
    int32_t k = static_cast<int32_t>(threadIdx.x);

    for (int32_t record = static_cast<int32_t>(threadIdx.y); record < recordCount;
         record += static_cast<int32_t>(blockDim.y)) {
        int32_t task = record / groupCount;
        int32_t group = record % groupCount;
        int32_t metaIdx = record * kernelStride + k;
        if (k < kernelCount) {
            int32_t rawBase = task * rawStride + group * kernelCount * 3;
            // 与 CPU/GPU 标杆一致：先构造 p0，再减 half*scale，
            // 最后统一对 kernel + offset 做 scale。
            float p0W = p0WArr[task] - halfWScale;
            float p0H = p0HArr[task] - halfHScale;
            float deltaW = kernelWArr[k] + rawArr[rawBase + 2 * k];
            float deltaH = kernelHArr[k] + rawArr[rawBase + 2 * k + 1];
            float scaledDeltaW = deltaW * offsetScale;
            float scaledDeltaH = deltaH * offsetScale;
            float wIm = p0W + scaledDeltaW;
            float hIm = p0H + scaledDeltaH;
            int32_t hLow = static_cast<int32_t>(Simt::Floor(hIm));
            int32_t wLow = static_cast<int32_t>(Simt::Floor(wIm));
            int32_t hHigh = hLow + 1;
            int32_t wHigh = wLow + 1;

            lwArr[metaIdx] = wIm - static_cast<float>(wLow);
            lhArr[metaIdx] = hIm - static_cast<float>(hLow);
            maskArr[metaIdx] = rawArr[rawBase + 2 * kernelCount + k];
            addressArr[metaIdx] =
                hLow * rowStride + wLow * cChannels + batchIdxArr[task] * batchImageElements + group * groupChannels;

            int32_t hCode = 0;
            int32_t wCode = 0;
            if (hLow >= 0 && hLow < height) {
                hCode |= CORNER_VALID_TL;
            }
            if (hHigh >= 0 && hHigh < height) {
                hCode |= CORNER_VALID_BL;
            }
            if (wLow >= 0 && wLow < width) {
                wCode |= CORNER_VALID_TL;
            }
            if (wHigh >= 0 && wHigh < width) {
                wCode |= CORNER_VALID_TR;
            }
            stateArr[metaIdx] = hCode * wCode;
        } else {
            lwArr[metaIdx] = 0.0f;
            lhArr[metaIdx] = 0.0f;
            maskArr[metaIdx] = maskPadding;
            addressArr[metaIdx] = 0;
            stateArr[metaIdx] = 0;
        }
    }
}

// MSDA 风格：x 线程负责通道，y 线程负责 record；直接读四角、
// 寄存器内完成 K 点加权累加，并写出 GM，不落 corner/output 中转 UB。
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void DeformConvV4DirectSimt(__gm__ float2 *xGm,
    __gm__ float2 *yGm, __ubuf__ int32_t *addressArr, __ubuf__ int32_t *stateArr, __ubuf__ float *lwArr,
    __ubuf__ float *lhArr, __ubuf__ float *maskArr, int32_t recordCount, int32_t outputBase, int32_t kernelCount,
    int32_t kernelStride, int32_t groupChannels, int32_t cChannels, int32_t rowStride) {
    int32_t channel = static_cast<int32_t>(threadIdx.x) * 2;
    float2 zero = {0.0f, 0.0f};

    for (int32_t record = static_cast<int32_t>(threadIdx.y); record < recordCount;
         record += static_cast<int32_t>(blockDim.y)) {
        int32_t metaBase = record * kernelStride;
        float2 value = {0.0f, 0.0f};

        for (int32_t k = 0; k < kernelCount; ++k) {
            int32_t metaIdx = metaBase + k;
            int32_t cornerState = stateArr[metaIdx];
            int32_t topLeft = addressArr[metaIdx];

            float2 v1 = (cornerState & CORNER_VALID_TL) ? xGm[(topLeft + channel) >> 1] : zero;
            float2 v2 = (cornerState & CORNER_VALID_TR) ? xGm[(topLeft + cChannels + channel) >> 1] : zero;
            float2 v3 = (cornerState & CORNER_VALID_BL) ? xGm[(topLeft + rowStride + channel) >> 1] : zero;
            float2 v4 = (cornerState & CORNER_VALID_BR) ? xGm[(topLeft + rowStride + cChannels + channel) >> 1] : zero;

            float lw = lwArr[metaIdx];
            float lh = lhArr[metaIdx];
            float hh = 1.0f - lh;
            float hw = 1.0f - lw;
            float w1 = hh * hw;
            float w2 = hh * lw;
            float w3 = lh * hw;
            float w4 = lh * lw;

            float val1 = w1 * v1.x + w2 * v2.x + w3 * v3.x + w4 * v4.x;
            float val2 = w1 * v1.y + w2 * v2.y + w3 * v3.y + w4 * v4.y;
            float mask = maskArr[metaIdx];
            value.x += mask * val1;
            value.y += mask * val2;
        }

        int32_t outputIdx = outputBase + record * groupChannels + channel;
        yGm[outputIdx >> 1] = value;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void DeformConvV4DirectSimtScalar(__gm__ float *xGm,
    __gm__ float *yGm, __ubuf__ int32_t *addressArr, __ubuf__ int32_t *stateArr, __ubuf__ float *lwArr,
    __ubuf__ float *lhArr, __ubuf__ float *maskArr, int32_t recordCount, int32_t outputBase, int32_t kernelCount,
    int32_t kernelStride, int32_t groupChannels, int32_t cChannels, int32_t rowStride) {
    int32_t channel = static_cast<int32_t>(threadIdx.x);

    for (int32_t record = static_cast<int32_t>(threadIdx.y); record < recordCount;
         record += static_cast<int32_t>(blockDim.y)) {
        int32_t metaBase = record * kernelStride;
        float value = 0.0f;

        for (int32_t k = 0; k < kernelCount; ++k) {
            int32_t metaIdx = metaBase + k;
            int32_t cornerState = stateArr[metaIdx];
            int32_t topLeft = addressArr[metaIdx];

            float v1 = (cornerState & CORNER_VALID_TL) ? xGm[topLeft + channel] : 0.0f;
            float v2 = (cornerState & CORNER_VALID_TR) ? xGm[topLeft + cChannels + channel] : 0.0f;
            float v3 = (cornerState & CORNER_VALID_BL) ? xGm[topLeft + rowStride + channel] : 0.0f;
            float v4 = (cornerState & CORNER_VALID_BR) ? xGm[topLeft + rowStride + cChannels + channel] : 0.0f;

            float lw = lwArr[metaIdx];
            float lh = lhArr[metaIdx];
            float hh = 1.0f - lh;
            float hw = 1.0f - lw;
            float w1 = hh * hw;
            float w2 = hh * lw;
            float w3 = lh * hw;
            float w4 = lh * lw;

            float val = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
            value += maskArr[metaIdx] * val;
        }

        yGm[outputBase + record * groupChannels + channel] = value;
    }
}

template <bool softmax> class DeformableConv2dV4Kernel {
  public:
    __aicore__ inline DeformableConv2dV4Kernel() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR offset, GM_ADDR y, const DeformableConv2dV4TilingData *tilingData, TPipe *pipe) {
        pipe_ = pipe;
        InitTiling(tilingData);
        InitGM(x, offset, y);
        InitBuffer();
        InitLaneRamp();
        InitKernelCoords();
    }

    __aicore__ inline void Process(const SoftMaxTiling &softmaxTiling);

  protected:
    TPipe *pipe_;
    GlobalTensor<float> xGm_, offsetGm_, yGm_;

    TBuf<TPosition::VECCALC> rawOffsetBuf_, taskMetaBuf_, dxBuf_, dyBuf_, maskBuf_, metaBuf_, compactMetaBuf_;
    LocalTensor<float> rawOffsetLocal_, dxAllLocal_, dyAllLocal_, maskAllLocal_;
    LocalTensor<int32_t> compactAddressLocal_, compactStateLocal_;
    LocalTensor<float> laneRampLocal_, p0WLocal_, p0HLocal_;
    LocalTensor<float> kernelWLocal_, kernelHLocal_;
    LocalTensor<int32_t> batchIdxLocal_;
    LocalTensor<uint8_t> cmpLocal_;

    uint32_t c_, paddedOffsetDim_, kH_, kW_;
    uint32_t group_, groupChannels_, effectiveK_;
    uint32_t maskAligned_, vecAligned_, compactMetaStride_;
    uint32_t rawOffsetStride_;
    uint32_t taskMetaStride_;
    int32_t taskTileNum_, avgTasks_, bigCoreCount_, taskStart_, taskEnd_;
    float maskPaddingValue_, offsetScale_;
    float taskWBaseConst_, taskHBaseConst_, halfWScale_, halfHScale_;
    float hInF_, wInF_, featureMapSizeF_, wOutF_, strideWF_, strideHF_;
    int32_t batchImageElements_;
    int32_t dilationH_, dilationW_, rowStrideScalar_;
    bool removeCenter_;

  private:
    __aicore__ inline void InitTiling(const DeformableConv2dV4TilingData *tilingData) {
        c_ = tilingData->c;
        uint32_t hIn = tilingData->hIn;
        uint32_t wIn = tilingData->wIn;
        uint32_t hOut = tilingData->hOut;
        uint32_t wOut = tilingData->wOut;
        paddedOffsetDim_ = tilingData->paddedOffsetDim;
        kH_ = tilingData->kH;
        kW_ = tilingData->kW;
        int32_t padH = tilingData->padH;
        int32_t padW = tilingData->padW;
        strideHF_ = tilingData->strideH;
        strideWF_ = tilingData->strideW;
        dilationH_ = tilingData->dilationH;
        dilationW_ = tilingData->dilationW;
        group_ = tilingData->group;
        groupChannels_ = tilingData->groupChannels;
        offsetScale_ = tilingData->offsetScale;
        removeCenter_ = tilingData->removeCenter;
        taskTileNum_ = tilingData->taskTileNum;
        avgTasks_ = tilingData->avgTasks;
        bigCoreCount_ = tilingData->bigCoreCount;

        int32_t blkIdx = GetBlockIdx();
        taskStart_ = avgTasks_ * blkIdx + (blkIdx < bigCoreCount_ ? blkIdx : bigCoreCount_);
        taskEnd_ = taskStart_ + avgTasks_ + (blkIdx < bigCoreCount_ ? 1 : 0);
        uint32_t featureMapSize = hOut * wOut;
        effectiveK_ = kH_ * kW_ - (removeCenter_ ? 1 : 0);
        int32_t halfDw = (dilationW_ * (kW_ - 1)) >> 1;
        int32_t halfDh = (dilationH_ * (kH_ - 1)) >> 1;
        taskWBaseConst_ = static_cast<float>(halfDw - padW);
        taskHBaseConst_ = static_cast<float>(halfDh - padH);
        halfWScale_ = static_cast<float>(halfDw) * offsetScale_;
        halfHScale_ = static_cast<float>(halfDh) * offsetScale_;
        maskAligned_ = AlignUp(effectiveK_, FP32_ALIGN_ELEMENTS);
        vecAligned_ = AlignUp(maskAligned_, VECTOR_ALIGN_ELEMENTS);
        compactMetaStride_ = AlignUp(taskTileNum_ * group_ * maskAligned_, VECTOR_ALIGN_ELEMENTS);
        rowStrideScalar_ = wIn * c_;
        batchImageElements_ = hIn * rowStrideScalar_;
        hInF_ = static_cast<float>(static_cast<int64_t>(hIn));
        wInF_ = static_cast<float>(static_cast<int64_t>(wIn));
        featureMapSizeF_ = static_cast<float>(static_cast<int64_t>(featureMapSize));
        wOutF_ = static_cast<float>(static_cast<int64_t>(wOut));
        rawOffsetStride_ = paddedOffsetDim_;
        taskMetaStride_ = vecAligned_;
        maskPaddingValue_ = softmax ? FLOAT_NEG_INF : 0.0f;
    }

    __aicore__ inline void InitGM(GM_ADDR x, GM_ADDR offset, GM_ADDR y) {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(offset));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    }

    __aicore__ inline void InitBuffer() {
        int32_t recordCount = taskTileNum_ * group_;
        pipe_->InitBuffer(rawOffsetBuf_, taskTileNum_ * rawOffsetStride_ * sizeof(float));
        pipe_->InitBuffer(taskMetaBuf_, TASK_META_SLOTS * taskMetaStride_ * sizeof(float));
        pipe_->InitBuffer(dxBuf_, (recordCount * maskAligned_ + VECTOR_ALIGN_ELEMENTS) * sizeof(float));
        pipe_->InitBuffer(dyBuf_, (recordCount * maskAligned_ + VECTOR_ALIGN_ELEMENTS) * sizeof(float));
        pipe_->InitBuffer(maskBuf_, (recordCount * maskAligned_ + VECTOR_ALIGN_ELEMENTS) * sizeof(float));
        pipe_->InitBuffer(metaBuf_, KERNEL_META_SLOTS * vecAligned_ * sizeof(float));
        pipe_->InitBuffer(compactMetaBuf_, COMPACT_META_SLOTS * compactMetaStride_ * sizeof(float));

        rawOffsetLocal_ = rawOffsetBuf_.Get<float>();
        dxAllLocal_ = dxBuf_.Get<float>();
        dyAllLocal_ = dyBuf_.Get<float>();
        maskAllLocal_ = maskBuf_.Get<float>();

        LocalTensor<float> taskMetaLocal = taskMetaBuf_.Get<float>();
        p0WLocal_ = taskMetaLocal;
        p0HLocal_ = taskMetaLocal[taskMetaStride_];
        batchIdxLocal_ = taskMetaLocal[2 * taskMetaStride_].ReinterpretCast<int32_t>();

        LocalTensor<float> compactMetaLocal = compactMetaBuf_.Get<float>();
        LocalTensor<int32_t> compactMetaIntLocal = compactMetaLocal.ReinterpretCast<int32_t>();
        compactAddressLocal_ = compactMetaIntLocal;
        compactStateLocal_ = compactMetaIntLocal[compactMetaStride_];
        LocalTensor<float> metaLocal = metaBuf_.Get<float>();
        kernelWLocal_ = metaLocal;
        kernelHLocal_ = metaLocal[vecAligned_];
        laneRampLocal_ = metaLocal[2 * vecAligned_];
        cmpLocal_ = p0HLocal_.ReinterpretCast<uint8_t>();
    }

    __aicore__ inline void InitLaneRamp() {
        ArithProgression<float>(laneRampLocal_, 0.0f, 1.0f, vecAligned_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitKernelCoords() {
        LocalTensor<float> kernelIndex = p0WLocal_;
        int32_t kWInt = static_cast<int32_t>(kW_);
        int32_t kHInt = static_cast<int32_t>(kH_);
        int32_t fullK = kWInt * kHInt;
        float kHFloat = static_cast<float>(kHInt);
        float fullKFloat = static_cast<float>(fullK);

        ArithProgression<float>(kernelIndex, 0.0f, 1.0f, vecAligned_);
        Adds(kernelWLocal_, kernelIndex, 0.0f, vecAligned_);
        if (removeCenter_) {
            int32_t centerW = kWInt / 2;
            int32_t centerH = kHInt / 2;
            float centerIndex = static_cast<float>(centerW * kHInt + centerH);
            CompareScalar(cmpLocal_, kernelIndex, centerIndex, CMPMODE::GE, vecAligned_);
            Duplicate(kernelHLocal_, 1.0f, vecAligned_);
            Select(kernelHLocal_, cmpLocal_, kernelHLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vecAligned_);
            Add(kernelWLocal_, kernelWLocal_, kernelHLocal_, vecAligned_);
        }

        Duplicate(kernelHLocal_, kHFloat, vecAligned_);
        Div(kernelHLocal_, kernelWLocal_, kernelHLocal_, vecAligned_);
        Cast(kernelHLocal_, kernelHLocal_, RoundMode::CAST_FLOOR, vecAligned_);
        Muls(kernelIndex, kernelHLocal_, kHFloat, vecAligned_);
        Sub(kernelIndex, kernelWLocal_, kernelIndex, vecAligned_);

        CompareScalar(cmpLocal_, kernelWLocal_, fullKFloat, CMPMODE::GE, vecAligned_);
        Adds(kernelWLocal_, kernelHLocal_, 0.0f, vecAligned_);
        Adds(kernelHLocal_, kernelIndex, 0.0f, vecAligned_);
        Duplicate(kernelIndex, 0.0f, vecAligned_);
        Select(kernelWLocal_, cmpLocal_, kernelIndex, kernelWLocal_, SELMODE::VSEL_TENSOR_TENSOR_MODE, vecAligned_);
        Select(kernelHLocal_, cmpLocal_, kernelIndex, kernelHLocal_, SELMODE::VSEL_TENSOR_TENSOR_MODE, vecAligned_);

        Muls(kernelWLocal_, kernelWLocal_, static_cast<float>(dilationW_), vecAligned_);
        Muls(kernelHLocal_, kernelHLocal_, static_cast<float>(dilationH_), vecAligned_);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadRawOffsets(int32_t taskIdx, int32_t taskCount) {
        uint64_t taskBase = taskIdx * paddedOffsetDim_;

        DataCopyPad(rawOffsetLocal_, offsetGm_[taskBase],
            DataCopyExtParams{static_cast<uint16_t>(taskCount), paddedOffsetDim_ * sizeof(float), 0, 0, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(COPY_OFFSET_TO_VEC_EVT);
    }

    __aicore__ inline void ProduceMetadataSimt(int32_t taskCount) {
        WaitFlag<HardEvent::MTE2_V>(COPY_OFFSET_TO_VEC_EVT);

        __ubuf__ float *rawPtr = (__ubuf__ float *)rawOffsetLocal_.GetPhyAddr();
        __ubuf__ float *p0WPtr = (__ubuf__ float *)p0WLocal_.GetPhyAddr();
        __ubuf__ float *p0HPtr = (__ubuf__ float *)p0HLocal_.GetPhyAddr();
        __ubuf__ int32_t *batchIdxPtr = (__ubuf__ int32_t *)batchIdxLocal_.GetPhyAddr();
        __ubuf__ float *kernelWPtr = (__ubuf__ float *)kernelWLocal_.GetPhyAddr();
        __ubuf__ float *kernelHPtr = (__ubuf__ float *)kernelHLocal_.GetPhyAddr();
        __ubuf__ float *dxPtr = (__ubuf__ float *)dxAllLocal_.GetPhyAddr();
        __ubuf__ float *dyPtr = (__ubuf__ float *)dyAllLocal_.GetPhyAddr();
        __ubuf__ float *maskPtr = (__ubuf__ float *)maskAllLocal_.GetPhyAddr();
        __ubuf__ int32_t *addressPtr = (__ubuf__ int32_t *)compactAddressLocal_.GetPhyAddr();
        __ubuf__ int32_t *statePtr = (__ubuf__ int32_t *)compactStateLocal_.GetPhyAddr();
        const int32_t recordCount = taskCount * static_cast<int32_t>(group_);
        const uint32_t kernelThreads = maskAligned_;
        const uint32_t recordThreads = SIMT_THREAD_NUM / kernelThreads;
        Simt::VF_CALL<DeformConvV4MetadataSimt>(Simt::Dim3{kernelThreads, recordThreads}, rawPtr, p0WPtr, p0HPtr,
            batchIdxPtr, kernelWPtr, kernelHPtr, dxPtr, dyPtr, maskPtr, addressPtr, statePtr, recordCount,
            static_cast<int32_t>(group_), static_cast<int32_t>(effectiveK_), static_cast<int32_t>(maskAligned_),
            static_cast<int32_t>(rawOffsetStride_), static_cast<int32_t>(wInF_), static_cast<int32_t>(hInF_),
            rowStrideScalar_, static_cast<int32_t>(c_), batchImageElements_, static_cast<int32_t>(groupChannels_),
            halfWScale_, halfHScale_, offsetScale_, maskPaddingValue_);
        SetFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
        WaitFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);

        SetVectorMask<float>(FULL_MASK, FULL_MASK);
    }

    __aicore__ inline void SoftmaxAllGroups(int32_t taskCount, const SoftMaxTiling &softmaxTiling) {
        uint32_t rows = taskCount * group_;
        SoftMax<float, true, false>(
            maskAllLocal_, maskAllLocal_, softmaxTiling, SoftMaxShapeInfo{rows, maskAligned_, rows, effectiveK_});
    }

    __aicore__ inline void DirectComputeBatchSimt(int32_t taskIdx, int32_t recordCount) {
        if (recordCount <= 0) {
            return;
        }

        const int32_t outputBase = taskIdx * static_cast<int32_t>(c_);
        __ubuf__ int32_t *addressPtr = (__ubuf__ int32_t *)compactAddressLocal_.GetPhyAddr();
        __ubuf__ int32_t *statePtr = (__ubuf__ int32_t *)compactStateLocal_.GetPhyAddr();
        __ubuf__ float *lwPtr = (__ubuf__ float *)dxAllLocal_.GetPhyAddr();
        __ubuf__ float *lhPtr = (__ubuf__ float *)dyAllLocal_.GetPhyAddr();
        __ubuf__ float *maskPtr = (__ubuf__ float *)maskAllLocal_.GetPhyAddr();

        if ((groupChannels_ & 1U) == 0) {
            const uint32_t channelThreads = groupChannels_ / 2;
            const uint32_t recordThreads = SIMT_THREAD_NUM / channelThreads;
            __gm__ float2 *xPtr = (__gm__ float2 *)xGm_.GetPhyAddr();
            __gm__ float2 *yPtr = (__gm__ float2 *)yGm_.GetPhyAddr();
            Simt::VF_CALL<DeformConvV4DirectSimt>(Simt::Dim3{channelThreads, recordThreads}, xPtr, yPtr, addressPtr,
                statePtr, lwPtr, lhPtr, maskPtr, recordCount, outputBase, static_cast<int32_t>(effectiveK_),
                static_cast<int32_t>(maskAligned_), static_cast<int32_t>(groupChannels_), static_cast<int32_t>(c_),
                rowStrideScalar_);
        } else {
            const uint32_t recordThreads = SIMT_THREAD_NUM / groupChannels_;
            __gm__ float *xPtr = (__gm__ float *)xGm_.GetPhyAddr();
            __gm__ float *yPtr = (__gm__ float *)yGm_.GetPhyAddr();
            Simt::VF_CALL<DeformConvV4DirectSimtScalar>(Simt::Dim3{groupChannels_, recordThreads}, xPtr, yPtr,
                addressPtr, statePtr, lwPtr, lhPtr, maskPtr, recordCount, outputBase, static_cast<int32_t>(effectiveK_),
                static_cast<int32_t>(maskAligned_), static_cast<int32_t>(groupChannels_), static_cast<int32_t>(c_),
                rowStrideScalar_);
        }

        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void FillTaskCoords(int32_t taskIdx, int32_t taskCount) {
        __local_mem__ float *laneRampPtr = (__local_mem__ float *)laneRampLocal_.GetPhyAddr();
        __local_mem__ int32_t *batchIdxPtr = (__local_mem__ int32_t *)batchIdxLocal_.GetPhyAddr();
        __local_mem__ float *p0WPtr = (__local_mem__ float *)p0WLocal_.GetPhyAddr();
        __local_mem__ float *p0HPtr = (__local_mem__ float *)p0HLocal_.GetPhyAddr();
        const uint16_t blocks = static_cast<uint16_t>((taskCount + VECTOR_ALIGN_ELEMENTS - 1) / VECTOR_ALIGN_ELEMENTS);

        __VEC_SCOPE__ {
            MicroAPI::RegTensor<float> taskReg, quotientReg, coordReg;
            MicroAPI::RegTensor<float> batchFloorReg, hFloorReg, wFloorReg;
            MicroAPI::RegTensor<float> featureSizeReg, outputWidthReg;
            MicroAPI::RegTensor<float> p0WReg, p0HReg;
            MicroAPI::RegTensor<int32_t> batchIdxReg;
            MicroAPI::MaskReg allMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg dataMask;

            static constexpr MicroAPI::CastTrait CAST_FLOOR_TRAIT = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};

            MicroAPI::Duplicate(featureSizeReg, featureMapSizeF_, allMask);
            MicroAPI::Duplicate(outputWidthReg, wOutF_, allMask);

            for (uint16_t block = 0; block < blocks; ++block) {
                const uint32_t offset = static_cast<uint32_t>(block) * VECTOR_ALIGN_ELEMENTS;
                uint32_t activeCount = taskCount - offset;
                dataMask = allMask;
                if (activeCount < VECTOR_ALIGN_ELEMENTS) {
                    dataMask = MicroAPI::UpdateMask<float>(activeCount);
                }

                MicroAPI::DataCopy(taskReg, laneRampPtr + offset);
                MicroAPI::Adds(taskReg, taskReg, static_cast<float>(taskIdx), dataMask);

                MicroAPI::Div(quotientReg, taskReg, featureSizeReg, dataMask);
                MicroAPI::Truncate<float, RoundMode::CAST_FLOOR, MicroAPI::MaskMergeMode::ZEROING>(
                    batchFloorReg, quotientReg, dataMask);
                MicroAPI::Cast<int32_t, float, CAST_FLOOR_TRAIT>(batchIdxReg, batchFloorReg, dataMask);
                MicroAPI::DataCopy(batchIdxPtr + offset, batchIdxReg, dataMask);
                MicroAPI::Mul(coordReg, batchFloorReg, featureSizeReg, dataMask);
                MicroAPI::Sub(coordReg, taskReg, coordReg, dataMask);

                MicroAPI::Div(quotientReg, coordReg, outputWidthReg, dataMask);
                MicroAPI::Truncate<float, RoundMode::CAST_FLOOR, MicroAPI::MaskMergeMode::ZEROING>(
                    hFloorReg, quotientReg, dataMask);
                MicroAPI::Mul(quotientReg, hFloorReg, outputWidthReg, dataMask);
                MicroAPI::Sub(quotientReg, coordReg, quotientReg, dataMask);
                MicroAPI::Truncate<float, RoundMode::CAST_FLOOR, MicroAPI::MaskMergeMode::ZEROING>(
                    wFloorReg, quotientReg, dataMask);

                MicroAPI::Muls(p0WReg, wFloorReg, strideWF_, dataMask);
                MicroAPI::Adds(p0WReg, p0WReg, taskWBaseConst_, dataMask);
                MicroAPI::Muls(p0HReg, hFloorReg, strideHF_, dataMask);
                MicroAPI::Adds(p0HReg, p0HReg, taskHBaseConst_, dataMask);

                MicroAPI::DataCopy(p0WPtr + offset, p0WReg, dataMask);
                MicroAPI::DataCopy(p0HPtr + offset, p0HReg, dataMask);
            }
        }

        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
        WaitFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
    }

    __aicore__ inline void ProcessTaskTile(int32_t taskIdx, int32_t taskCount, const SoftMaxTiling &softmaxTiling) {
        FillTaskCoords(taskIdx, taskCount);
        LoadRawOffsets(taskIdx, taskCount);
        ProduceMetadataSimt(taskCount);
        if (softmax) {
            SoftmaxAllGroups(taskCount, softmaxTiling);
        }
        PipeBarrier<PIPE_ALL>();

        int32_t recordCount = taskCount * group_;
        DirectComputeBatchSimt(taskIdx, recordCount);
    }
};

template <bool softmax>
__aicore__ inline void DeformableConv2dV4Kernel<softmax>::Process(const SoftMaxTiling &softmaxTiling) {
    for (int32_t taskIdx = taskStart_; taskIdx < taskEnd_; taskIdx += taskTileNum_) {
        int32_t remaining = taskEnd_ - taskIdx;
        int32_t taskCount = remaining < taskTileNum_ ? remaining : taskTileNum_;
        ProcessTaskTile(taskIdx, taskCount, softmaxTiling);
    }
}

extern "C" __global__ __aicore__ void deformable_conv2d_v4(
    GM_ADDR x, GM_ADDR offset, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        DeformableConv2dV4Kernel<false> op;
        op.Init(x, offset, y, &tilingData, &pipe);
        op.Process(tilingData.softmaxTiling);
    } else if (TILING_KEY_IS(1)) {
        DeformableConv2dV4Kernel<true> op;
        op.Init(x, offset, y, &tilingData, &pipe);
        op.Process(tilingData.softmaxTiling);
    }
}
