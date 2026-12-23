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
constexpr int32_t CORNERS_PER_POINT = 4;
constexpr int32_t FP32_ALIGN_ELEMENTS = 8;
constexpr int32_t FP32_REPEAT_MAX_ELEMENTS = 64;
constexpr int32_t MAX_VECTOR_REPEAT_TIMES = 255;
constexpr float FLOAT_NEG_INF = -1e30f;
constexpr uint32_t VECTOR_ALIGN_ELEMENTS = 64;
constexpr uint32_t KERNEL_META_SLOTS = 2;
constexpr uint32_t RECORD_META_SLOTS = 15;
constexpr uint32_t COMPACT_META_SLOTS = 2;
constexpr int32_t CORNER_VALID_TL = 1;
constexpr int32_t CORNER_VALID_TR = 2;
constexpr int32_t CORNER_VALID_BL = 4;
constexpr int32_t CORNER_VALID_BR = 8;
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
        InitKernelCoords();
        InitCompactIndices();
        InitRawOffsetAndTaskOffsets();
    }

    __aicore__ inline void Process(const SoftMaxTiling &softmaxTiling);

  protected:
    TPipe *pipe_;
    GlobalTensor<float> xGm_, offsetGm_, yGm_;

    TBuf<TPosition::VECCALC> rawOffsetBuf_, offsetIndexBuf_, dxBuf_, dyBuf_, maskBuf_, cornerBuf_, broadcastBuf_,
        metaBuf_, compactBuf_, outputBuf_;
    LocalTensor<float> rawOffsetLocal_, dxAllLocal_, dyAllLocal_, maskAllLocal_;
    LocalTensor<uint32_t> offsetGatherIndex_, compactOffsetIndex_, maskExpandIndex_;
    LocalTensor<float> cornersLocal_, broadcastLocal_, outputAllLocal_;
    LocalTensor<int32_t> compactAddressLocal_, compactStateLocal_;
    LocalTensor<float> tiledKernelWLocal_, tiledKernelHLocal_;
    LocalTensor<int32_t> tiledGroupBaseLocal_;
    LocalTensor<float> taskOffsetLocal_;
    LocalTensor<float> kernelWLocal_, kernelHLocal_;
    LocalTensor<float> wImAllLocal_, hImAllLocal_, wLowLocal_, hLowLocal_, lwLocal_, lhLocal_, hwLocal_, hhLocal_;
    LocalTensor<float> w1Local_, w2Local_, w3Local_, w4Local_;
    LocalTensor<float> onesLocal_;
    LocalTensor<float> codeFactorLocal_;
    LocalTensor<float> hCodeLocal_, wCodeLocal_;
    LocalTensor<uint8_t> maskSecondLocal_;
    LocalTensor<int32_t> batchIdxLocal_, wLowIntLocal_;
    LocalTensor<int32_t> cornerAddressLocal_, cornerStateLocal_, cornerAddressTmpLocal_;
    LocalTensor<uint8_t> cmpLocal_;

    uint32_t c_, paddedOffsetDim_, kH_, kW_;
    uint32_t group_, groupChannels_, dAlign_, effectiveK_, recordSection_, groupChannelsBytes_;
    uint32_t maskAligned_, vecAligned_, compactMetaStride_, compactElementCount_;
    uint32_t rawOffsetStride_, rawDstStrideBlocks_, offsetMaskPadBase_;
    uint32_t cornerPairSrcStrideBytes_, cornerPairDstStrideBlocks_;
    int32_t taskTileNum_, fwdBatchNum_, avgTasks_, bigCoreCount_, taskStart_, taskEnd_;
    float maskPaddingValue_, offsetScale_;
    float taskWBaseConst_, taskHBaseConst_, taskWScaleConst_, taskHScaleConst_;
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
        fwdBatchNum_ = tilingData->sampleBatchNum;
        avgTasks_ = tilingData->avgTasks;
        bigCoreCount_ = tilingData->bigCoreCount;

        int32_t blkIdx = GetBlockIdx();
        taskStart_ = avgTasks_ * blkIdx + (blkIdx < bigCoreCount_ ? blkIdx : bigCoreCount_);
        taskEnd_ = taskStart_ + avgTasks_ + (blkIdx < bigCoreCount_ ? 1 : 0);
        uint32_t featureMapSize = hOut * wOut;
        dAlign_ = AlignUp(groupChannels_, FP32_ALIGN_ELEMENTS);
        effectiveK_ = kH_ * kW_ - (removeCenter_ ? 1 : 0);
        int32_t halfDw = (dilationW_ * (kW_ - 1)) >> 1;
        int32_t halfDh = (dilationH_ * (kH_ - 1)) >> 1;
        taskWBaseConst_ = halfDw - padW;
        taskHBaseConst_ = halfDh - padH;
        taskWScaleConst_ = halfDw * offsetScale_;
        taskHScaleConst_ = halfDh * offsetScale_;
        maskAligned_ = AlignUp(effectiveK_, FP32_ALIGN_ELEMENTS);
        vecAligned_ = AlignUp(maskAligned_, VECTOR_ALIGN_ELEMENTS);
        compactElementCount_ = taskTileNum_ * group_ * effectiveK_;
        compactMetaStride_ = AlignUp(compactElementCount_, VECTOR_ALIGN_ELEMENTS);
        recordSection_ = fwdBatchNum_ * dAlign_;
        groupChannelsBytes_ = groupChannels_ * sizeof(float);
        cornerPairDstStrideBlocks_ = (recordSection_ - dAlign_) / FP32_ALIGN_ELEMENTS;
        cornerPairSrcStrideBytes_ = (c_ - groupChannels_) * sizeof(float);
        rowStrideScalar_ = wIn * c_;
        batchImageElements_ = hIn * rowStrideScalar_;
        hInF_ = static_cast<float>(static_cast<int64_t>(hIn));
        wInF_ = static_cast<float>(static_cast<int64_t>(wIn));
        featureMapSizeF_ = static_cast<float>(static_cast<int64_t>(featureMapSize));
        wOutF_ = static_cast<float>(static_cast<int64_t>(wOut));
        offsetMaskPadBase_ = paddedOffsetDim_ + 2;
        rawOffsetStride_ = paddedOffsetDim_ + FP32_ALIGN_ELEMENTS;
        rawDstStrideBlocks_ = static_cast<uint32_t>(
            (rawOffsetStride_ - paddedOffsetDim_) * sizeof(float) / (FP32_ALIGN_ELEMENTS * sizeof(float)));
        maskPaddingValue_ = softmax ? FLOAT_NEG_INF : 0.0f;
    }

    __aicore__ inline void InitGM(GM_ADDR x, GM_ADDR offset, GM_ADDR y) {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(offset));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
    }

    __aicore__ inline void InitBuffer() {
        int32_t recordCount = taskTileNum_ * group_;
        const uint32_t maskTableCount = softmax ? static_cast<uint32_t>(recordCount * maskAligned_) : 0;
        pipe_->InitBuffer(rawOffsetBuf_, taskTileNum_ * rawOffsetStride_ * sizeof(float));
        pipe_->InitBuffer(offsetIndexBuf_, (maskTableCount + 2 * compactMetaStride_) * sizeof(uint32_t));
        pipe_->InitBuffer(dxBuf_, compactMetaStride_ * sizeof(float));
        pipe_->InitBuffer(dyBuf_, compactMetaStride_ * sizeof(float));
        if constexpr (softmax) {
            pipe_->InitBuffer(maskBuf_, recordCount * maskAligned_ * sizeof(float));
        }
        pipe_->InitBuffer(cornerBuf_, CORNERS_PER_POINT * recordSection_ * sizeof(float));
        pipe_->InitBuffer(broadcastBuf_, CORNERS_PER_POINT * recordSection_ * sizeof(float));
        pipe_->InitBuffer(metaBuf_, KERNEL_META_SLOTS * vecAligned_ * sizeof(float));
        pipe_->InitBuffer(compactBuf_, RECORD_META_SLOTS * compactMetaStride_ * sizeof(float));
        pipe_->InitBuffer(outputBuf_, recordCount * dAlign_ * sizeof(float));

        rawOffsetLocal_ = rawOffsetBuf_.Get<float>();
        offsetGatherIndex_ = offsetIndexBuf_.Get<uint32_t>();
        compactOffsetIndex_ = offsetGatherIndex_[maskTableCount];
        maskExpandIndex_ = offsetGatherIndex_[maskTableCount + compactMetaStride_];
        outputAllLocal_ = outputBuf_.Get<float>();
        dxAllLocal_ = dxBuf_.Get<float>();
        dyAllLocal_ = dyBuf_.Get<float>();
        if constexpr (softmax) {
            maskAllLocal_ = maskBuf_.Get<float>();
        }
        cmpLocal_ = dyBuf_.Get<float>().ReinterpretCast<uint8_t>();
        cornerAddressTmpLocal_ = dxBuf_.Get<float>().ReinterpretCast<int32_t>();
        maskSecondLocal_ = dxBuf_.Get<float>().ReinterpretCast<uint8_t>();
        cornersLocal_ = cornerBuf_.Get<float>();
        broadcastLocal_ = broadcastBuf_.Get<float>();
        Duplicate(cornersLocal_, 0.0f, CORNERS_PER_POINT * recordSection_);

        kernelWLocal_ = metaBuf_.Get<float>();
        kernelHLocal_ = metaBuf_.Get<float>()[vecAligned_];

        LocalTensor<float> compactLocal = compactBuf_.Get<float>();
        LocalTensor<int32_t> compactIntLocal = compactLocal.ReinterpretCast<int32_t>();
        wImAllLocal_ = compactLocal;
        hImAllLocal_ = compactLocal[compactMetaStride_];
        wLowLocal_ = compactLocal[2 * compactMetaStride_];
        hLowLocal_ = compactLocal[3 * compactMetaStride_];
        lwLocal_ = compactLocal[4 * compactMetaStride_];
        lhLocal_ = compactLocal[5 * compactMetaStride_];
        hwLocal_ = compactLocal[6 * compactMetaStride_];
        hhLocal_ = compactLocal[7 * compactMetaStride_];
        cornerAddressLocal_ = compactIntLocal[8 * compactMetaStride_];
        cornerStateLocal_ = compactIntLocal[9 * compactMetaStride_];
        compactAddressLocal_ = compactIntLocal[8 * compactMetaStride_];
        compactStateLocal_ = compactIntLocal[9 * compactMetaStride_];
        codeFactorLocal_ = compactLocal[9 * compactMetaStride_];
        taskOffsetLocal_ = compactLocal[14 * compactMetaStride_];
        batchIdxLocal_ = compactIntLocal[13 * compactMetaStride_];
        onesLocal_ = compactLocal[13 * compactMetaStride_];
        tiledKernelWLocal_ = compactLocal[10 * compactMetaStride_];
        tiledKernelHLocal_ = compactLocal[11 * compactMetaStride_];
        tiledGroupBaseLocal_ = compactIntLocal[12 * compactMetaStride_];
        wLowIntLocal_ = dyBuf_.Get<float>().ReinterpretCast<int32_t>();
        hCodeLocal_ = compactLocal;
        wCodeLocal_ = compactLocal[compactMetaStride_];
        w1Local_ = compactLocal;
        w2Local_ = compactLocal[compactMetaStride_];
        w3Local_ = compactLocal[2 * compactMetaStride_];
        w4Local_ = compactLocal[3 * compactMetaStride_];
    }

    __aicore__ inline void InitCompactIndices() {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const uint32_t recordCount = taskTileNum_ * group_;
        const uint32_t elementCount = compactElementCount_;
        const uint32_t groupSpan = 3 * effectiveK_;
        for (uint32_t t = 0; t < static_cast<uint32_t>(taskTileNum_); ++t) {
            const uint32_t taskBase = t * rawOffsetStride_;
            for (uint32_t g = 0; g < group_; ++g) {
                const uint32_t groupBase = taskBase + g * groupSpan;
                for (uint32_t k = 0; k < effectiveK_; ++k) {
                    const uint32_t idx = (t * group_ + g) * effectiveK_ + k;
                    compactOffsetIndex_.SetValue(
                        static_cast<int32_t>(idx), static_cast<uint32_t>((groupBase + 2 * k) * sizeof(float)));
                    const uint32_t maskSrcBytes = softmax
                        ? static_cast<uint32_t>(((t * group_ + g) * maskAligned_ + k) * sizeof(float))
                        : static_cast<uint32_t>((groupBase + 2 * effectiveK_ + k) * sizeof(float));
                    maskExpandIndex_.SetValue(static_cast<int32_t>(idx), maskSrcBytes);
                    tiledKernelWLocal_.SetValue(static_cast<int32_t>(idx), kernelWLocal_.GetValue(k));
                    tiledKernelHLocal_.SetValue(static_cast<int32_t>(idx), kernelHLocal_.GetValue(k));
                    tiledGroupBaseLocal_.SetValue(
                        static_cast<int32_t>(idx), static_cast<int32_t>(g) * static_cast<int32_t>(groupChannels_));
                }
                if constexpr (softmax) {
                    const uint32_t maskPadBytes =
                        (taskBase + offsetMaskPadBase_) * static_cast<uint32_t>(sizeof(float));
                    for (uint32_t m = 0; m < maskAligned_; ++m) {
                        offsetGatherIndex_.SetValue(static_cast<int32_t>((t * group_ + g) * maskAligned_ + m),
                            m < effectiveK_ ? (groupBase + 2 * effectiveK_ + m) * static_cast<uint32_t>(sizeof(float))
                                            : maskPadBytes);
                    }
                }
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitRawOffsetAndTaskOffsets() {
        Duplicate(rawOffsetLocal_, 0.0f, taskTileNum_ * rawOffsetStride_);
        PipeBarrier<PIPE_V>();
        if constexpr (softmax) {
            for (int32_t task = 0; task < taskTileNum_; ++task) {
                uint32_t padBase = task * rawOffsetStride_ + offsetMaskPadBase_;
                rawOffsetLocal_.SetValue(padBase, maskPaddingValue_);
            }
        }
        PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(2);

        // 展开任务号表：第 i 个采样点所属任务 floor(i/(G·eK))，供 FillTaskCoords
        // 在 [T,G,e] 网格上直接产出 p0W/p0H，省去 taskBase 广播与展开 Gather。
        ArithProgression<float>(taskOffsetLocal_, 0.0f, 1.0f, compactMetaStride_);
        Duplicate(hImAllLocal_, static_cast<float>(static_cast<int64_t>(group_) * effectiveK_), compactMetaStride_);
        Div(hImAllLocal_, taskOffsetLocal_, hImAllLocal_, compactMetaStride_);
        LocalTensor<int32_t> taskSlotInt = wLowLocal_.ReinterpretCast<int32_t>();
        Cast(taskSlotInt, hImAllLocal_, RoundMode::CAST_FLOOR, compactMetaStride_);
        Cast(taskOffsetLocal_, taskSlotInt, RoundMode::CAST_NONE, compactMetaStride_);
        PipeBarrier<PIPE_V>();
    }

    // 只生成一次采样点核内坐标；宽 i 外层、高 j 内层，与 CPU/CUDA 消费顺序一致。
    __aicore__ inline void InitKernelCoords() {
        const int32_t kernelW = static_cast<int32_t>(kW_);
        const int32_t kernelH = static_cast<int32_t>(kH_);
        const int32_t centerW = kernelW / 2;
        const int32_t centerH = kernelH / 2;
        int32_t idx = 0;
        for (int32_t i = 0; i < kernelW; ++i) {
            for (int32_t j = 0; j < kernelH; ++j) {
                if (removeCenter_ && i == centerW && j == centerH) {
                    continue;
                }
                kernelWLocal_.SetValue(idx, static_cast<float>(i) * dilationW_);
                kernelHLocal_.SetValue(idx, static_cast<float>(j) * dilationH_);
                ++idx;
            }
        }
    }

    __aicore__ inline void PrepareSamplingMetaAll(int32_t taskCount) {
        uint32_t count = taskCount * group_ * effectiveK_;

        Add(dxAllLocal_, dxAllLocal_, tiledKernelWLocal_, count);
        Add(dyAllLocal_, dyAllLocal_, tiledKernelHLocal_, count);
        PipeBarrier<PIPE_V>();

        Axpy(wImAllLocal_, dxAllLocal_, offsetScale_, count);
        Axpy(hImAllLocal_, dyAllLocal_, offsetScale_, count);

        Cast(wLowLocal_, wImAllLocal_, RoundMode::CAST_FLOOR, count);
        Cast(hLowLocal_, hImAllLocal_, RoundMode::CAST_FLOOR, count);
        Sub(lwLocal_, wImAllLocal_, wLowLocal_, count);
        Sub(lhLocal_, hImAllLocal_, hLowLocal_, count);
        Duplicate(hCodeLocal_, 1.0f, count);
        Sub(hwLocal_, hCodeLocal_, lwLocal_, count);
        Sub(hhLocal_, hCodeLocal_, lhLocal_, count);

        Cast(wLowIntLocal_, wLowLocal_, RoundMode::CAST_FLOOR, count);
        BuildCornerAddress(count, taskCount);
        BuildCornerState(count);
        if constexpr (softmax) {
            Gather(dxAllLocal_, maskAllLocal_, maskExpandIndex_, 0U, count);
        } else {
            Gather(dxAllLocal_, rawOffsetLocal_, maskExpandIndex_, 0U, count);
        }
        CompareScalar(cmpLocal_, hCodeLocal_, 0.0f, CMPMODE::NE, AlignUp(count, VECTOR_ALIGN_ELEMENTS));
        Select(dxAllLocal_, cmpLocal_, dxAllLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            AlignUp(count, VECTOR_ALIGN_ELEMENTS));
        Mul(hhLocal_, hhLocal_, dxAllLocal_, count);
        Mul(lhLocal_, lhLocal_, dxAllLocal_, count);

        Mul(w1Local_, hhLocal_, hwLocal_, count);
        Mul(w2Local_, hhLocal_, lwLocal_, count);
        Mul(w3Local_, lhLocal_, hwLocal_, count);
        Mul(w4Local_, lhLocal_, lwLocal_, count);
    }

    __aicore__ inline void LoadRawOffsets(int32_t taskIdx, int32_t taskCount) {
        uint64_t taskBase = static_cast<uint64_t>(taskIdx) * paddedOffsetDim_;

        DataCopyPad(rawOffsetLocal_, offsetGm_[taskBase],
            DataCopyExtParams{
                static_cast<uint16_t>(taskCount), paddedOffsetDim_ * sizeof(float), 0, rawDstStrideBlocks_, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(2);
    }

    __aicore__ inline void SplitOffsets() {
        WaitFlag<HardEvent::MTE2_V>(2);

        uint32_t gatherCount = taskTileNum_ * group_ * effectiveK_;
        Gather(dxAllLocal_, rawOffsetLocal_, compactOffsetIndex_, 0U, gatherCount);
        Gather(dyAllLocal_, rawOffsetLocal_, compactOffsetIndex_, static_cast<uint32_t>(sizeof(float)), gatherCount);
        if constexpr (softmax) {
            Gather(maskAllLocal_, rawOffsetLocal_, offsetGatherIndex_, 0U, taskTileNum_ * group_ * maskAligned_);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SoftmaxAllGroups(int32_t taskCount, const SoftMaxTiling &softmaxTiling) {
        uint32_t rows = taskCount * group_;
        SoftMax<float, true, false>(
            maskAllLocal_, maskAllLocal_, softmaxTiling, SoftMaxShapeInfo{rows, maskAligned_, rows, effectiveK_});
    }

    // 四角点有效性因子化打包：state = (A+4B)·(C+2D)，A/B 为 hLow/hHigh 落在
    // [0,H)，C/D 为 wLow/wHigh 落在 [0,W)；展开恰是 TL/TR/BL/BR 的 1/2/4/8 位。
    // 同时兼任样本开区间掩码：state≠0 等价于 h∈[-1,H) 且 w∈[-1,W)。
    __aicore__ inline void BuildCornerState(uint32_t count) {
        uint32_t compareCount = AlignUp(count, VECTOR_ALIGN_ELEMENTS);
        Duplicate(onesLocal_, 1.0f, count);

        CompareScalar(cmpLocal_, hLowLocal_, 0.0f, CMPMODE::GE, compareCount);
        Select(hhLocal_, cmpLocal_, hhLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
        CompareScalar(maskSecondLocal_, hLowLocal_, hInF_, CMPMODE::LT, compareCount);
        And(cmpLocal_, cmpLocal_, maskSecondLocal_, compareCount);
        Select(hCodeLocal_, cmpLocal_, onesLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);

        CompareScalar(cmpLocal_, hLowLocal_, -1.0f, CMPMODE::GE, compareCount);
        CompareScalar(maskSecondLocal_, hLowLocal_, hInF_ - 1.0f, CMPMODE::LT, compareCount);
        Select(lhLocal_, maskSecondLocal_, lhLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
        And(cmpLocal_, cmpLocal_, maskSecondLocal_, compareCount);
        Select(codeFactorLocal_, cmpLocal_, onesLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
        Muls(codeFactorLocal_, codeFactorLocal_, static_cast<float>(CORNER_VALID_BL), count);
        Add(hCodeLocal_, hCodeLocal_, codeFactorLocal_, count);

        CompareScalar(cmpLocal_, wLowLocal_, 0.0f, CMPMODE::GE, compareCount);
        Select(hwLocal_, cmpLocal_, hwLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
        CompareScalar(maskSecondLocal_, wLowLocal_, wInF_, CMPMODE::LT, compareCount);
        And(cmpLocal_, cmpLocal_, maskSecondLocal_, compareCount);
        Select(wCodeLocal_, cmpLocal_, onesLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);

        CompareScalar(cmpLocal_, wLowLocal_, -1.0f, CMPMODE::GE, compareCount);
        CompareScalar(maskSecondLocal_, wLowLocal_, wInF_ - 1.0f, CMPMODE::LT, compareCount);
        Select(lwLocal_, maskSecondLocal_, lwLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
        And(cmpLocal_, cmpLocal_, maskSecondLocal_, compareCount);
        Select(codeFactorLocal_, cmpLocal_, onesLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
        Muls(codeFactorLocal_, codeFactorLocal_, static_cast<float>(CORNER_VALID_TR), count);
        Add(wCodeLocal_, wCodeLocal_, codeFactorLocal_, count);

        Mul(hCodeLocal_, hCodeLocal_, wCodeLocal_, count);
        Cast(cornerStateLocal_, hCodeLocal_, RoundMode::CAST_ROUND, count);
    }

    __aicore__ inline void BuildCornerAddress(uint32_t count, int32_t taskCount) {
        Cast(cornerAddressLocal_, hLowLocal_, RoundMode::CAST_FLOOR, count);
        Muls(cornerAddressLocal_, cornerAddressLocal_, rowStrideScalar_, count);
        Muls(cornerAddressTmpLocal_, wLowIntLocal_, static_cast<int32_t>(c_), count);
        Add(cornerAddressLocal_, cornerAddressLocal_, cornerAddressTmpLocal_, count);

        Muls(cornerStateLocal_, batchIdxLocal_, batchImageElements_, count);
        Add(cornerAddressLocal_, cornerAddressLocal_, cornerStateLocal_, count);
        Add(cornerAddressLocal_, cornerAddressLocal_, tiledGroupBaseLocal_, count);
    }

    __aicore__ inline void LoadCornersForSample(int32_t dstBase, int32_t cornerState, int64_t topLeft) {
        int64_t bottomLeft = topLeft + rowStrideScalar_;

        if (cornerState == 15) {
            DataCopyPad(cornersLocal_[dstBase], xGm_[topLeft],
                {2, groupChannelsBytes_, cornerPairSrcStrideBytes_, cornerPairDstStrideBlocks_, 0}, {});
            DataCopyPad(cornersLocal_[2 * recordSection_ + dstBase], xGm_[bottomLeft],
                {2, groupChannelsBytes_, cornerPairSrcStrideBytes_, cornerPairDstStrideBlocks_, 0}, {});
        } else {
            int64_t topRight = topLeft + c_;
            int64_t bottomRight = bottomLeft + c_;

            if ((cornerState & CORNER_VALID_TL) != 0) {
                DataCopyPad(cornersLocal_[dstBase], xGm_[topLeft], {1, groupChannelsBytes_, 0, 0, 0}, {});
            }
            if ((cornerState & CORNER_VALID_TR) != 0) {
                DataCopyPad(
                    cornersLocal_[recordSection_ + dstBase], xGm_[topRight], {1, groupChannelsBytes_, 0, 0, 0}, {});
            }
            if ((cornerState & CORNER_VALID_BL) != 0) {
                DataCopyPad(cornersLocal_[2 * recordSection_ + dstBase], xGm_[bottomLeft],
                    {1, groupChannelsBytes_, 0, 0, 0}, {});
            }
            if ((cornerState & CORNER_VALID_BR) != 0) {
                DataCopyPad(cornersLocal_[3 * recordSection_ + dstBase], xGm_[bottomRight],
                    {1, groupChannelsBytes_, 0, 0, 0}, {});
            }
        }
    }

    // state/address 平面按 uint64 成对标量读，每两采样一次取数；奇数头/尾退化为单读。
    __aicore__ inline void LoadValidCornerBatch(int32_t sampleBase, int32_t batchSamples) {
        LocalTensor<uint64_t> statePairs = compactStateLocal_.ReinterpretCast<uint64_t>();
        LocalTensor<uint64_t> addressPairs = compactAddressLocal_.ReinterpretCast<uint64_t>();
        int32_t sampleIdx = 0;

        for (; sampleIdx + 1 < batchSamples; sampleIdx += 2) {
            int32_t wordIdx = (sampleBase + sampleIdx) >> 1;
            uint64_t statePair = statePairs.GetValue(wordIdx);
            uint64_t addressPair = addressPairs.GetValue(wordIdx);
            LoadCornersForSample(sampleIdx * dAlign_, static_cast<int32_t>(statePair),
                static_cast<int64_t>(static_cast<int32_t>(addressPair)));
            LoadCornersForSample((sampleIdx + 1) * dAlign_, static_cast<int32_t>(statePair >> 32),
                static_cast<int64_t>(static_cast<int32_t>(addressPair >> 32)));
        }
        if (sampleIdx < batchSamples) {
            LoadCornersForSample(sampleIdx * dAlign_, compactStateLocal_.GetValue(sampleBase + sampleIdx),
                compactAddressLocal_.GetValue(sampleBase + sampleIdx));
        }
    }

    __aicore__ inline void CopyOutput(int32_t taskIdx, int32_t taskCount) {
        uint64_t outputBase = static_cast<uint64_t>(taskIdx) * c_;
        int32_t recordCount = taskCount * group_;
        DataCopyPad(yGm_[outputBase], outputAllLocal_,
            DataCopyExtParams{static_cast<uint16_t>(recordCount), groupChannelsBytes_, 0, 0, 0});
    }

    __aicore__ inline void ReduceSampleBatch(int32_t sampleBase, int32_t batchSamples) {
        int32_t eK = static_cast<int32_t>(effectiveK_);
        int32_t firstK = sampleBase % eK;
        const int32_t validSampleSection = batchSamples * dAlign_;

        Add(broadcastLocal_, broadcastLocal_, broadcastLocal_[recordSection_], validSampleSection);
        Add(broadcastLocal_, broadcastLocal_, broadcastLocal_[2 * recordSection_], validSampleSection);
        Add(broadcastLocal_, broadcastLocal_, broadcastLocal_[3 * recordSection_], validSampleSection);

        int32_t rowBase = 0;
        for (int32_t rec = sampleBase / eK; rowBase < batchSamples; ++rec) {
            int32_t rowCount = eK - firstK;
            if (batchSamples - rowBase < rowCount) {
                rowCount = batchSamples - rowBase;
            }
            for (int32_t channelBase = 0; channelBase < static_cast<int32_t>(dAlign_);
                 channelBase += FP32_REPEAT_MAX_ELEMENTS) {
                int32_t channelCount = static_cast<int32_t>(dAlign_) - channelBase;
                if (channelCount > FP32_REPEAT_MAX_ELEMENTS) {
                    channelCount = FP32_REPEAT_MAX_ELEMENTS;
                }
                Add(outputAllLocal_[rec * dAlign_ + channelBase], broadcastLocal_[rowBase * dAlign_ + channelBase],
                    outputAllLocal_[rec * dAlign_ + channelBase], channelCount, static_cast<uint8_t>(rowCount),
                    {1, 1, 1, 0, static_cast<uint8_t>(dAlign_ / FP32_ALIGN_ELEMENTS), 0});
            }
            rowBase += rowCount;
            firstK = 0;
        }
    }

    __aicore__ inline void ProcessSampleBatch(int32_t sampleBase, int32_t batchSamples) {
        WaitFlag<HardEvent::V_MTE2>(0);

        LoadValidCornerBatch(sampleBase, batchSamples);
        SetFlag<HardEvent::MTE2_V>(0);

        const uint32_t weightBlocks =
            (static_cast<uint32_t>(batchSamples) + FP32_ALIGN_ELEMENTS - 1) / FP32_ALIGN_ELEMENTS;
        const uint32_t tailOffset = dAlign_ - FP32_ALIGN_ELEMENTS;
        Brcb(broadcastLocal_[tailOffset], w1Local_[sampleBase], weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_ALIGN_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        Brcb(broadcastLocal_[recordSection_ + tailOffset], w2Local_[sampleBase], weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_ALIGN_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        Brcb(broadcastLocal_[2 * recordSection_ + tailOffset], w3Local_[sampleBase], weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_ALIGN_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        Brcb(broadcastLocal_[3 * recordSection_ + tailOffset], w4Local_[sampleBase], weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_ALIGN_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        WaitFlag<HardEvent::MTE2_V>(0);

        const uint32_t planeRows = fwdBatchNum_;
        for (uint32_t quarter = 0; quarter < CORNERS_PER_POINT; ++quarter) {
            const uint32_t planeBase = quarter * recordSection_;
            for (uint32_t channelBase = 0; channelBase < dAlign_; channelBase += FP32_REPEAT_MAX_ELEMENTS) {
                const uint32_t channelCount = dAlign_ - channelBase < static_cast<uint32_t>(FP32_REPEAT_MAX_ELEMENTS)
                    ? dAlign_ - channelBase
                    : static_cast<uint32_t>(FP32_REPEAT_MAX_ELEMENTS);
                for (uint32_t rowBase = 0; rowBase < planeRows; rowBase += 255U) {
                    const uint32_t rows = planeRows - rowBase < 255U ? planeRows - rowBase : 255U;
                    Mul(broadcastLocal_[planeBase + rowBase * dAlign_ + channelBase],
                        cornersLocal_[planeBase + rowBase * dAlign_ + channelBase],
                        broadcastLocal_[planeBase + rowBase * dAlign_ + tailOffset], channelCount,
                        static_cast<uint8_t>(rows),
                        {1, 1, 0, static_cast<uint8_t>(dAlign_ / FP32_ALIGN_ELEMENTS),
                            static_cast<uint8_t>(dAlign_ / FP32_ALIGN_ELEMENTS),
                            static_cast<uint8_t>(dAlign_ / FP32_ALIGN_ELEMENTS)});
                }
            }
        }

        SetFlag<HardEvent::V_MTE2>(0);
        ReduceSampleBatch(sampleBase, batchSamples);
    }

    __aicore__ inline void FillTaskCoords(int32_t taskIdx, int32_t taskCount) {
        uint32_t count = static_cast<uint32_t>(taskCount) * group_ * effectiveK_;

        Adds(wImAllLocal_, taskOffsetLocal_, static_cast<float>(taskIdx), count);
        Duplicate(hImAllLocal_, featureMapSizeF_, count);
        Div(hImAllLocal_, wImAllLocal_, hImAllLocal_, count);
        Cast(batchIdxLocal_, hImAllLocal_, RoundMode::CAST_FLOOR, count);
        Cast(hImAllLocal_, batchIdxLocal_, RoundMode::CAST_NONE, count);
        Muls(hImAllLocal_, hImAllLocal_, featureMapSizeF_, count);
        Sub(wImAllLocal_, wImAllLocal_, hImAllLocal_, count);

        Duplicate(wLowLocal_, wOutF_, count);
        Div(wLowLocal_, wImAllLocal_, wLowLocal_, count);
        Cast(hLowLocal_.ReinterpretCast<int32_t>(), wLowLocal_, RoundMode::CAST_FLOOR, count);
        Cast(hImAllLocal_, hLowLocal_.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, count);
        Muls(wLowLocal_, hImAllLocal_, wOutF_, count);
        Sub(wImAllLocal_, wImAllLocal_, wLowLocal_, count);

        Muls(wImAllLocal_, wImAllLocal_, strideWF_, count);
        Adds(wImAllLocal_, wImAllLocal_, taskWBaseConst_, count);
        Adds(wImAllLocal_, wImAllLocal_, -taskWScaleConst_, count);
        Muls(hImAllLocal_, hImAllLocal_, strideHF_, count);
        Adds(hImAllLocal_, hImAllLocal_, taskHBaseConst_, count);
        Adds(hImAllLocal_, hImAllLocal_, -taskHScaleConst_, count);
    }

    __aicore__ inline void ProcessTaskTile(int32_t taskIdx, int32_t taskCount, const SoftMaxTiling &softmaxTiling) {
        LoadRawOffsets(taskIdx, taskCount);
        FillTaskCoords(taskIdx, taskCount);
        SplitOffsets();
        if (softmax) {
            SoftmaxAllGroups(taskCount, softmaxTiling);
        }

        PrepareSamplingMetaAll(taskTileNum_);

        int32_t recordCount = taskCount * group_;
        int32_t sampleTotal = recordCount * static_cast<int32_t>(effectiveK_);
        WaitFlag<HardEvent::MTE3_V>(0);
        Duplicate(outputAllLocal_, 0.0f, recordCount * dAlign_);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        SetFlag<HardEvent::V_MTE2>(0);
        for (int32_t sampleBase = 0; sampleBase < sampleTotal; sampleBase += fwdBatchNum_) {
            int32_t batchSamples = sampleTotal - sampleBase < fwdBatchNum_ ? sampleTotal - sampleBase : fwdBatchNum_;
            ProcessSampleBatch(sampleBase, batchSamples);
        }
        WaitFlag<HardEvent::V_MTE2>(0);

        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyOutput(taskIdx, taskCount);
        SetFlag<HardEvent::MTE3_V>(0);
    }
};

template <bool softmax>
__aicore__ inline void DeformableConv2dV4Kernel<softmax>::Process(const SoftMaxTiling &softmaxTiling) {
    SetFlag<HardEvent::MTE3_V>(0);
    for (int32_t taskIdx = taskStart_; taskIdx < taskEnd_; taskIdx += taskTileNum_) {
        int32_t remaining = taskEnd_ - taskIdx;
        int32_t taskCount = remaining < taskTileNum_ ? remaining : taskTileNum_;
        ProcessTaskTile(taskIdx, taskCount, softmaxTiling);
    }
    WaitFlag<HardEvent::MTE3_V>(0);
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
