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
#include "lib/matmul_intf.h"
#include <stdint.h>
using namespace AscendC;

namespace {
constexpr int32_t CORNERS_PER_POINT = 4;
constexpr int32_t FP32_BLOCK_ELEMENTS = 8;
constexpr uint32_t VECTOR_ALIGN_ELEMENTS = 64;
constexpr uint32_t FP32_REPEAT_MAX_ELEMENTS = 64;
constexpr uint32_t KERNEL_META_SLOTS = 2;
constexpr uint32_t RECORD_META_SLOTS = 10;
constexpr float FLOAT_NEG_INF = -1e30f;
constexpr int32_t CORNER_VALID_TL = 1;
constexpr int32_t CORNER_VALID_TR = 2;
constexpr int32_t CORNER_VALID_BL = 4;
constexpr int32_t CORNER_VALID_BR = 8;
constexpr uint8_t COPY_TOPGRAD_EVT = 1;
constexpr uint8_t VEC_TO_MTE2_EVT = 3;
constexpr uint8_t VEC_TO_MTE3_EVT = 4;
constexpr uint8_t MTE3_TO_VEC_EVT = 5;
constexpr uint8_t COPY_GRADOFFSET_EVT = 2;
constexpr uint8_t VEC_TO_SCALAR_EVT = 0;
constexpr uint8_t SCALAR_TO_VEC_EVT = 0;
constexpr uint8_t COPY_OFFSET_TO_VEC_EVT = COPY_TOPGRAD_EVT;

}

template <bool softmax> class DeformableConv2dGradV4Kernel {
  public:
    __aicore__ inline DeformableConv2dGradV4Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR offset, GM_ADDR gradY, GM_ADDR gradX, GM_ADDR gradOffset,
        const DeformableConv2dGradV4TilingData *tilingData, TPipe *pipe) {
        pipe_ = pipe;
        InitTiling(tilingData);
        InitGM(x, offset, gradY, gradX, gradOffset);
        InitBuffer();
        InitKernelCoords();
        InitCompactIndices();
        InitDotSampleIndices();
        InitSlotIndices();
        InitGradOffsetIndices();
        InitTaskOffsets();
        {
            for (uint32_t t = 0; t < taskTileNum_; ++t) {
                const uint32_t baseBytes = t * group_ * gradOffsetRowAligned_ * sizeof(float);
                for (uint32_t i = 0; i < paddedOffsetDim_; ++i) {
                    gradCompactTable_.SetValue(
                        static_cast<int32_t>(t * paddedOffsetDim_ + i), gradCompactIndex_.GetValue(i) + baseBytes);
                }
            }
        }
        SetFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        WaitFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        SetFlag<HardEvent::V_MTE2>(VEC_TO_MTE2_EVT);
        WaitFlag<HardEvent::V_MTE2>(VEC_TO_MTE2_EVT);
        SetFlag<HardEvent::MTE3_V>(COPY_GRADOFFSET_EVT);
        SetFlag<HardEvent::MTE3_V>(MTE3_TO_VEC_EVT);
    }

    __aicore__ inline void Process();

  protected:
    TPipe *pipe_;
    GlobalTensor<float> xGm_, offsetGm_, gradYGm_, gradXGm_, gradOffsetGm_;

    TBuf<TPosition::VECCALC> gradOffsetBuf_, rawOffsetBuf_, offsetIndexBuf_, dxBuf_, dyBuf_, maskAllBuf_,
        topGradBatchBuf_, topGradSampleBuf_, cornerBuf_, dotSampleBuf_, dotIndexBuf_, dotReduceTmpBuf_, metaBuf_,
        recordMetaBuf_;
    TBuf<TPosition::VECCALC> gradCopyBuf_, gradIndexBuf_;
    TBuf<TPosition::VECCALC> scatterBuf_;
    TBuf<TPosition::VECCALC> gradResultBuf_, validCmpBuf_;
    LocalTensor<float> gradOffsetLocal_, rawOffsetLocal_, dxAllLocal_, dyAllLocal_, maskAllLocal_, gradCopyLocal_;
    LocalTensor<float> cornerAllLocal_;
    LocalTensor<float> scatterAllLocal_;
    LocalTensor<float> topGradBatchLocal_;
    LocalTensor<float> topGradSampleLocal_, dotSampleLocal_;
    LocalTensor<float> lhSampleLocal_, lwSampleLocal_, hhSampleLocal_, hwSampleLocal_, w1SampleLocal_, w2SampleLocal_,
        w3SampleLocal_, w4SampleLocal_, maskSampleLocal_;
    LocalTensor<float> tlSampleLocal_, trSampleLocal_, blSampleLocal_, brSampleLocal_;
    // 槽 13~16 生命周期跨阶段复用（dot 输出 -> scatter 系数）。
    // 每个语义角色绑定独立成员，别名关系通过同槽派生表达。
    LocalTensor<float> dxSampleLocal_, dySampleLocal_, attnDotLocal_, dotScratchLocal_;
    LocalTensor<float> tlCoeffLocal_, trCoeffLocal_, blCoeffLocal_, brCoeffLocal_;
    LocalTensor<float> sampleAddressLocal_, sampleStateLocal_;
    LocalTensor<int32_t> sampleAddressIntLocal_, sampleStateIntLocal_;
    LocalTensor<uint8_t> dotReduceTmpLocal_;
    LocalTensor<float> kernelWLocal_, kernelHLocal_;
    LocalTensor<float> tiledKernelWLocal_, tiledKernelHLocal_;
    LocalTensor<int32_t> tiledGroupBaseLocal_;
    LocalTensor<float> taskOffsetLocal_;
    LocalTensor<int32_t> batchIdxLocal_;
    LocalTensor<int32_t> hLowIntLocal_, wLowIntLocal_;
    LocalTensor<float> recordMetaLocal_;
    LocalTensor<int32_t> recordMetaIntLocal_, cornerAddressLocal_, cornerStateLocal_, addressTmpLocal_;
    LocalTensor<float> sampleValidLocal_, wImLocal_, hImLocal_, wLowLocal_, hLowLocal_, lwLocal_, lhLocal_, hwLocal_,
        hhLocal_;
    // 槽 0~3 坐标死后复用为双线性权重 w1~w4；dx/dy 平面复用为 state 打码。
    LocalTensor<float> w1Local_, w2Local_, w3Local_, w4Local_;
    LocalTensor<float> hCodeLocal_, wCodeLocal_;
    LocalTensor<float> softmaxProdLocal_, softmaxSumLocal_, softmaxBcastLocal_;
    LocalTensor<uint8_t> validCmpLocal_;
    LocalTensor<uint8_t> maskSecondLocal_;
    LocalTensor<uint32_t> offsetGatherIndex_;
    LocalTensor<uint32_t> maskCompactIndex_;
    uint32_t maskCompactStride_;
    LocalTensor<uint32_t> gradDotInterleaveIndex_, gradCompactIndex_, softmaxBcastIndex_;
    LocalTensor<uint32_t> identityIndex_, maskSlotIndex_;
    LocalTensor<uint32_t> gradCompactTable_;
    SoftMaxTiling softmaxTiling_;

    uint32_t hIn_, wIn_, c_, hOut_, wOut_, paddedOffsetDim_, kH_, kW_;
    uint32_t featureMapSize_, group_, groupChannels_, dAlign_, effectiveK_;
    uint32_t maskAligned_, vecAligned_, pairAligned_;
    uint32_t gradOffsetRowAligned_;
    // attention 段在 gradOffset 暂存行内的起始偏移；按 8 元素对齐保证
    // softmax 修正的向量访问满足 32B 对齐（2K 在 K%4!=0 时只有 8B 对齐）。
    uint32_t attnRowOffset_;
    uint32_t recordMetaStride_;
    uint32_t rawOffsetStride_, rawDstStrideBlocks_;
    uint32_t groupChannelsBytes_, cornerPairSrcStrideBytes_, cornerPairDstStrideBlocks_;
    int32_t padH_, padW_, strideH_, strideW_, dilationH_, dilationW_;
    float offsetScale_;
    bool removeCenter_;
    float taskWOriginConst_, taskHOriginConst_, taskWHalfScale_, taskHHalfScale_;
    int64_t batchImageElements_;
    float featureMapSizeF_, wOutF_, strideWF_, strideHF_;
    float hInF_, wInF_;

    uint32_t avgTasks_, bigCoreCount_, taskStart_, taskEnd_;
    uint32_t taskTileNum_, recordBatchNum_;
    uint32_t cornerPlaneElements_, dotSampleAligned_, dotReduceTmpBytes_;
    int64_t rowStride_;

  private:
    __aicore__ inline void InitTiling(const DeformableConv2dGradV4TilingData *tilingData) {
        c_ = tilingData->c;
        hIn_ = tilingData->hIn;
        wIn_ = tilingData->wIn;
        hOut_ = tilingData->hOut;
        wOut_ = tilingData->wOut;
        paddedOffsetDim_ = tilingData->paddedOffsetDim;
        kH_ = tilingData->kH;
        kW_ = tilingData->kW;
        padH_ = tilingData->padH;
        padW_ = tilingData->padW;
        strideH_ = tilingData->strideH;
        strideW_ = tilingData->strideW;
        dilationH_ = tilingData->dilationH;
        dilationW_ = tilingData->dilationW;
        group_ = tilingData->group;
        groupChannels_ = tilingData->groupChannels;
        offsetScale_ = tilingData->offsetScale;
        removeCenter_ = tilingData->removeCenter;
        avgTasks_ = tilingData->avgTasks;
        bigCoreCount_ = tilingData->bigCoreCount;
        taskTileNum_ = tilingData->taskTileNum;
        recordBatchNum_ = tilingData->recordBatchNum;
        dotReduceTmpBytes_ = tilingData->dotReduceTmpBytes;
        if (taskTileNum_ == 0) {
            taskTileNum_ = 1;
        }

        uint32_t blkIdx = GetBlockIdx();
        taskStart_ = avgTasks_ * blkIdx + (blkIdx < bigCoreCount_ ? blkIdx : bigCoreCount_);
        taskEnd_ = taskStart_ + avgTasks_ + (blkIdx < bigCoreCount_ ? 1 : 0);

        featureMapSize_ = hOut_ * wOut_;
        dAlign_ = AlignUp(groupChannels_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        effectiveK_ = kH_ * kW_ - (removeCenter_ ? 1 : 0);
        maskAligned_ = AlignUp(effectiveK_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        attnRowOffset_ = AlignUp(2 * effectiveK_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        gradOffsetRowAligned_ = AlignUp(attnRowOffset_ + effectiveK_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        dotSampleAligned_ = AlignUp(recordBatchNum_ * effectiveK_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        maskCompactStride_ = dotSampleAligned_;
        cornerPlaneElements_ = dotSampleAligned_ * dAlign_;
        rowStride_ = static_cast<int64_t>(wIn_) * c_;
        groupChannelsBytes_ = static_cast<uint32_t>(groupChannels_ * sizeof(float));
        cornerPairSrcStrideBytes_ = static_cast<uint32_t>((c_ - groupChannels_) * sizeof(float));
        cornerPairDstStrideBlocks_ = static_cast<uint32_t>(cornerPlaneElements_ - dAlign_) / FP32_BLOCK_ELEMENTS;
        recordMetaStride_ = AlignUp(taskTileNum_ * group_ * effectiveK_, VECTOR_ALIGN_ELEMENTS);
        batchImageElements_ = static_cast<int64_t>(hIn_) * wIn_ * c_;
        pairAligned_ = AlignUp(2 * effectiveK_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        vecAligned_ = AlignUp(pairAligned_, VECTOR_ALIGN_ELEMENTS);
        rawOffsetStride_ = paddedOffsetDim_;
        rawDstStrideBlocks_ = static_cast<uint32_t>(
            (rawOffsetStride_ - paddedOffsetDim_) * sizeof(float) / (FP32_BLOCK_ELEMENTS * sizeof(float)));
        const int32_t halfDw = (dilationW_ * (static_cast<int32_t>(kW_) - 1)) >> 1;
        const int32_t halfDh = (dilationH_ * (static_cast<int32_t>(kH_) - 1)) >> 1;
        taskWOriginConst_ = static_cast<float>(halfDw - padW_);
        taskHOriginConst_ = static_cast<float>(halfDh - padH_);
        taskWHalfScale_ = static_cast<float>(halfDw) * offsetScale_;
        taskHHalfScale_ = static_cast<float>(halfDh) * offsetScale_;
        featureMapSizeF_ = static_cast<float>(static_cast<int64_t>(featureMapSize_));
        wOutF_ = static_cast<float>(static_cast<int64_t>(wOut_));
        strideWF_ = static_cast<float>(strideW_);
        strideHF_ = static_cast<float>(strideH_);
        hInF_ = static_cast<float>(static_cast<int64_t>(hIn_));
        wInF_ = static_cast<float>(static_cast<int64_t>(wIn_));
        softmaxTiling_ = tilingData->softmaxTiling;
    }

    __aicore__ inline void InitGM(GM_ADDR x, GM_ADDR offset, GM_ADDR gradY, GM_ADDR gradX, GM_ADDR gradOffset) {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(offset));
        gradYGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradY));
        gradXGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradX));
        gradOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOffset));
    }

    __aicore__ inline void InitBuffer() {
        const uint32_t recordCount = taskTileNum_ * group_;
        const uint32_t groupRow = group_ * maskAligned_;
        const uint32_t samplePairOffset =
            AlignUp(recordBatchNum_ * effectiveK_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        const uint32_t rawOffsetElems = taskTileNum_ * rawOffsetStride_ > 2 * samplePairOffset
            ? taskTileNum_ * rawOffsetStride_
            : 2 * samplePairOffset;
        const uint32_t gradIndexHead = recordBatchNum_ * gradOffsetRowAligned_;

        pipe_->InitBuffer(gradOffsetBuf_, taskTileNum_ * group_ * gradOffsetRowAligned_ * sizeof(float));
        pipe_->InitBuffer(gradCopyBuf_, taskTileNum_ * paddedOffsetDim_ * sizeof(float));
        pipe_->InitBuffer(gradIndexBuf_,
            (gradIndexHead + paddedOffsetDim_ + recordBatchNum_ * maskAligned_ + taskTileNum_ * paddedOffsetDim_) *
                sizeof(uint32_t));
        pipe_->InitBuffer(rawOffsetBuf_, rawOffsetElems * sizeof(float));
        const uint32_t maskCompactBlocks = (recordCount + recordBatchNum_ - 1) / recordBatchNum_ * maskCompactStride_;
        pipe_->InitBuffer(offsetIndexBuf_,
            (softmax ? recordMetaStride_ + recordCount * maskAligned_ : recordMetaStride_ + maskCompactBlocks) *
                sizeof(uint32_t));
        pipe_->InitBuffer(dxBuf_, recordMetaStride_ * sizeof(float));
        pipe_->InitBuffer(dyBuf_, recordMetaStride_ * sizeof(float));
        if constexpr (softmax) {
            pipe_->InitBuffer(maskAllBuf_, recordCount * maskAligned_ * sizeof(float));
        } else {
            const uint32_t maskBlocks = (recordCount + recordBatchNum_ - 1) / recordBatchNum_ * maskCompactStride_;
            pipe_->InitBuffer(maskAllBuf_, maskBlocks * sizeof(float));
        }
        pipe_->InitBuffer(topGradBatchBuf_, recordBatchNum_ * dAlign_ * sizeof(float));
        pipe_->InitBuffer(topGradSampleBuf_, dotSampleAligned_ * dAlign_ * sizeof(float));
        pipe_->InitBuffer(cornerBuf_, CORNERS_PER_POINT * cornerPlaneElements_ * sizeof(float));
        pipe_->InitBuffer(scatterBuf_, CORNERS_PER_POINT * cornerPlaneElements_ * sizeof(float));
        pipe_->InitBuffer(dotSampleBuf_, 18 * dotSampleAligned_ * sizeof(float));
        pipe_->InitBuffer(dotIndexBuf_, (softmax ? 2 : 1) * dotSampleAligned_ * sizeof(uint32_t));
        pipe_->InitBuffer(dotReduceTmpBuf_, dotReduceTmpBytes_);
        pipe_->InitBuffer(metaBuf_, KERNEL_META_SLOTS * vecAligned_ * sizeof(float));
        pipe_->InitBuffer(recordMetaBuf_, (RECORD_META_SLOTS + 5) * recordMetaStride_ * sizeof(float));
        if constexpr (softmax) {
            pipe_->InitBuffer(gradResultBuf_,
                (2 * recordBatchNum_ * maskAligned_ +
                    AlignUp(recordBatchNum_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS)) + FP32_BLOCK_ELEMENTS) *
                    sizeof(float));
        }
        pipe_->InitBuffer(validCmpBuf_, 2 * recordMetaStride_ * sizeof(uint8_t));

        gradOffsetLocal_ = gradOffsetBuf_.Get<float>();
        gradCopyLocal_ = gradCopyBuf_.Get<float>();
        LocalTensor<uint32_t> gradIndexLocal = gradIndexBuf_.Get<uint32_t>();
        gradDotInterleaveIndex_ = gradIndexLocal;
        gradCompactIndex_ = gradIndexLocal[gradIndexHead];
        softmaxBcastIndex_ = gradIndexLocal[gradIndexHead + paddedOffsetDim_];
        gradCompactTable_ = softmaxBcastIndex_[recordBatchNum_ * maskAligned_];

        rawOffsetLocal_ = rawOffsetBuf_.Get<float>();
        sampleAddressLocal_ = rawOffsetBuf_.Get<float>();
        sampleStateLocal_ = rawOffsetLocal_[samplePairOffset];
        sampleAddressIntLocal_ = sampleAddressLocal_.ReinterpretCast<int32_t>();
        sampleStateIntLocal_ = sampleStateLocal_.ReinterpretCast<int32_t>();

        offsetGatherIndex_ = offsetIndexBuf_.Get<uint32_t>();
        if constexpr (!softmax) {
            maskCompactIndex_ = offsetGatherIndex_[recordMetaStride_];
        }

        dxAllLocal_ = dxBuf_.Get<float>();
        dyAllLocal_ = dyBuf_.Get<float>();
        hCodeLocal_ = dxBuf_.Get<float>();
        wCodeLocal_ = dyBuf_.Get<float>();
        addressTmpLocal_ = dxBuf_.Get<float>().ReinterpretCast<int32_t>();
        wLowIntLocal_ = dyBuf_.Get<float>().ReinterpretCast<int32_t>();

        maskAllLocal_ = maskAllBuf_.Get<float>();
        topGradBatchLocal_ = topGradBatchBuf_.Get<float>();
        topGradSampleLocal_ = topGradSampleBuf_.Get<float>();
        cornerAllLocal_ = cornerBuf_.Get<float>();
        scatterAllLocal_ = scatterBuf_.Get<float>();

        dotSampleLocal_ = dotSampleBuf_.Get<float>();
        tlSampleLocal_ = dotSampleLocal_;
        trSampleLocal_ = dotSampleLocal_[dotSampleAligned_];
        blSampleLocal_ = dotSampleLocal_[2 * dotSampleAligned_];
        brSampleLocal_ = dotSampleLocal_[3 * dotSampleAligned_];
        lhSampleLocal_ = dotSampleLocal_[4 * dotSampleAligned_];
        lwSampleLocal_ = dotSampleLocal_[5 * dotSampleAligned_];
        hhSampleLocal_ = dotSampleLocal_[6 * dotSampleAligned_];
        hwSampleLocal_ = dotSampleLocal_[7 * dotSampleAligned_];
        w1SampleLocal_ = dotSampleLocal_[8 * dotSampleAligned_];
        w2SampleLocal_ = dotSampleLocal_[9 * dotSampleAligned_];
        w3SampleLocal_ = dotSampleLocal_[10 * dotSampleAligned_];
        w4SampleLocal_ = dotSampleLocal_[11 * dotSampleAligned_];
        maskSampleLocal_ = dotSampleLocal_[12 * dotSampleAligned_];
        dxSampleLocal_ = dotSampleLocal_[13 * dotSampleAligned_];
        dySampleLocal_ = dotSampleLocal_[14 * dotSampleAligned_];
        attnDotLocal_ = dotSampleLocal_[15 * dotSampleAligned_];
        dotScratchLocal_ = dotSampleLocal_[16 * dotSampleAligned_];
        tlCoeffLocal_ = dotSampleLocal_[13 * dotSampleAligned_];
        trCoeffLocal_ = dotSampleLocal_[14 * dotSampleAligned_];
        blCoeffLocal_ = dotSampleLocal_[15 * dotSampleAligned_];
        brCoeffLocal_ = dotSampleLocal_[16 * dotSampleAligned_];
        identityIndex_ = dotIndexBuf_.Get<uint32_t>();
        if constexpr (softmax) {
            maskSlotIndex_ = identityIndex_[dotSampleAligned_];
        }
        dotReduceTmpLocal_ = dotReduceTmpBuf_.Get<uint8_t>();

        LocalTensor<float> metaLocal = metaBuf_.Get<float>();
        kernelWLocal_ = metaLocal;
        kernelHLocal_ = metaLocal[vecAligned_];

        recordMetaLocal_ = recordMetaBuf_.Get<float>();
        recordMetaIntLocal_ = recordMetaLocal_.ReinterpretCast<int32_t>();
        wImLocal_ = recordMetaLocal_;
        hImLocal_ = recordMetaLocal_[recordMetaStride_];
        wLowLocal_ = recordMetaLocal_[2 * recordMetaStride_];
        hLowLocal_ = recordMetaLocal_[3 * recordMetaStride_];
        lwLocal_ = recordMetaLocal_[4 * recordMetaStride_];
        lhLocal_ = recordMetaLocal_[5 * recordMetaStride_];
        hwLocal_ = recordMetaLocal_[6 * recordMetaStride_];
        hhLocal_ = recordMetaLocal_[7 * recordMetaStride_];
        hLowIntLocal_ = recordMetaIntLocal_[8 * recordMetaStride_];
        cornerAddressLocal_ = recordMetaIntLocal_[8 * recordMetaStride_];
        cornerStateLocal_ = recordMetaIntLocal_[9 * recordMetaStride_];
        sampleValidLocal_ = recordMetaIntLocal_[8 * recordMetaStride_].ReinterpretCast<float>();
        w1Local_ = recordMetaLocal_;
        w2Local_ = recordMetaLocal_[recordMetaStride_];
        w3Local_ = recordMetaLocal_[3 * recordMetaStride_];
        w4Local_ = recordMetaLocal_[2 * recordMetaStride_];
        taskOffsetLocal_ = recordMetaLocal_[RECORD_META_SLOTS * recordMetaStride_];
        batchIdxLocal_ = recordMetaIntLocal_[(RECORD_META_SLOTS + 1) * recordMetaStride_];
        tiledKernelWLocal_ = recordMetaLocal_[(RECORD_META_SLOTS + 2) * recordMetaStride_];
        tiledKernelHLocal_ = recordMetaLocal_[(RECORD_META_SLOTS + 3) * recordMetaStride_];
        tiledGroupBaseLocal_ = recordMetaIntLocal_[(RECORD_META_SLOTS + 4) * recordMetaStride_];

        if constexpr (softmax) {
            LocalTensor<float> gradResultLocal = gradResultBuf_.Get<float>();
            softmaxProdLocal_ = gradResultLocal;
            softmaxSumLocal_ = gradResultLocal[recordBatchNum_ * maskAligned_];
            softmaxBcastLocal_ = gradResultLocal[recordBatchNum_ * maskAligned_ +
                AlignUp(recordBatchNum_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS))];
            Duplicate(gradResultLocal[2 * recordBatchNum_ * maskAligned_ +
                          AlignUp(recordBatchNum_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS))],
                0.0f, FP32_BLOCK_ELEMENTS);
        }

        validCmpLocal_ = validCmpBuf_.Get<uint8_t>();
        maskSecondLocal_ = validCmpLocal_[recordMetaStride_];

        Duplicate(dxAllLocal_, 0.0f, recordMetaStride_);
        Duplicate(dyAllLocal_, 0.0f, recordMetaStride_);
        Duplicate(topGradSampleLocal_, 0.0f, cornerPlaneElements_);
        Duplicate(dotSampleLocal_, 0.0f, 18 * dotSampleAligned_);
        Duplicate(recordMetaLocal_, 0.0f, (RECORD_META_SLOTS + 5) * recordMetaStride_);
    }

    __aicore__ inline void InitCompactIndices() {
        SetFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
        WaitFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
        Duplicate(rawOffsetLocal_, 0.0f, taskTileNum_ * rawOffsetStride_);
        const uint32_t recordCount = taskTileNum_ * group_;
        for (uint32_t t = 0; t < taskTileNum_; ++t) {
            const uint32_t taskBase = t * rawOffsetStride_;
            for (uint32_t g = 0; g < group_; ++g) {
                const uint32_t groupBase = taskBase + g * 3 * effectiveK_;
                for (uint32_t k = 0; k < effectiveK_; ++k) {
                    const uint32_t idx = (t * group_ + g) * effectiveK_ + k;
                    offsetGatherIndex_.SetValue(static_cast<int32_t>(idx), (groupBase + 2 * k) * sizeof(float));
                    tiledKernelWLocal_.SetValue(static_cast<int32_t>(idx),
                        kernelWLocal_.GetValue(k) * static_cast<float>(static_cast<int64_t>(dilationW_)));
                    tiledKernelHLocal_.SetValue(static_cast<int32_t>(idx),
                        kernelHLocal_.GetValue(k) * static_cast<float>(static_cast<int64_t>(dilationH_)));
                    tiledGroupBaseLocal_.SetValue(
                        static_cast<int32_t>(idx), static_cast<int32_t>(g) * static_cast<int32_t>(groupChannels_));
                }
            }
        }
        if constexpr (softmax) {
            LocalTensor<uint32_t> maskRawIndex = offsetGatherIndex_[recordMetaStride_];
            for (uint32_t record = 0; record < recordCount; ++record) {
                const uint32_t task = record / group_;
                const uint32_t g = record - task * group_;
                const uint32_t maskBase = task * rawOffsetStride_ + g * 3 * effectiveK_ + 2 * effectiveK_;
                for (uint32_t m = 0; m < maskAligned_; ++m) {
                    maskRawIndex.SetValue(static_cast<int32_t>(record * maskAligned_ + m),
                        m < effectiveK_ ? (maskBase + m) * sizeof(float) : 0U);
                }
            }
        }
        SetFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        WaitFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitSlotIndices() {
        for (uint32_t i = 0; i < dotSampleAligned_; ++i) {
            identityIndex_.SetValue(static_cast<int32_t>(i), i * sizeof(float));
        }
        if constexpr (softmax) {
            for (uint32_t slot = 0; slot < recordBatchNum_; ++slot) {
                for (uint32_t k = 0; k < effectiveK_; ++k) {
                    maskSlotIndex_.SetValue(
                        static_cast<int32_t>(slot * effectiveK_ + k), (slot * maskAligned_ + k) * sizeof(float));
                }
            }
        }
        SetFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        WaitFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitTaskOffsets() {
        const float groupSpanF = static_cast<float>(static_cast<int64_t>(group_) * effectiveK_);
        ArithProgression<float>(taskOffsetLocal_, 0.0f, 1.0f, recordMetaStride_);
        Duplicate(hImLocal_, groupSpanF, recordMetaStride_);
        Div(hImLocal_, taskOffsetLocal_, hImLocal_, recordMetaStride_);
        LocalTensor<int32_t> taskSlotInt = recordMetaLocal_[2 * recordMetaStride_].ReinterpretCast<int32_t>();
        Cast(taskSlotInt, hImLocal_, RoundMode::CAST_FLOOR, recordMetaStride_);
        Cast(taskOffsetLocal_, taskSlotInt, RoundMode::CAST_NONE, recordMetaStride_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitDotSampleIndices() {
        if constexpr (!softmax) {
            const uint32_t recordCount = taskTileNum_ * group_;
            const uint32_t batches = (recordCount + recordBatchNum_ - 1) / recordBatchNum_;
            for (uint32_t batch = 0; batch < batches; ++batch) {
                for (uint32_t slot = 0; slot < recordBatchNum_; ++slot) {
                    uint32_t record = batch * recordBatchNum_ + slot;
                    if (record >= recordCount) {
                        record = recordCount - 1;
                    }
                    const uint32_t task = record / group_;
                    const uint32_t g = record - task * group_;
                    const uint32_t slotBase = batch * maskCompactStride_ + slot * effectiveK_;
                    for (uint32_t lane = 0; lane < effectiveK_; ++lane) {
                        maskCompactIndex_.SetValue(static_cast<int32_t>(slotBase + lane),
                            (task * rawOffsetStride_ + g * 3 * effectiveK_ + 2 * effectiveK_ + lane) * sizeof(float));
                    }
                }
                const uint32_t padBase = batch * maskCompactStride_ + recordBatchNum_ * effectiveK_;
                for (uint32_t lane = padBase; lane < (batch + 1) * maskCompactStride_; ++lane) {
                    maskCompactIndex_.SetValue(static_cast<int32_t>(lane), 0U);
                }
            }
        }
        SetFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        WaitFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
    }

    __aicore__ inline void InitGradOffsetIndices() {
        const uint32_t usedOffset = group_ * effectiveK_ * 3;
        const uint32_t dotZeroSource = 17 * dotSampleAligned_ * sizeof(float);
        for (uint32_t slot = 0; slot < recordBatchNum_; ++slot) {
            const uint32_t sampleBase = slot * effectiveK_;
            for (uint32_t i = 0; i < gradOffsetRowAligned_; ++i) {
                uint32_t dotSourceBytes = dotZeroSource;
                if (i < 2 * effectiveK_) {
                    const uint32_t k = i >> 1;
                    const uint32_t component = i & 1;
                    const uint32_t plane = 13 + component;
                    dotSourceBytes = (plane * dotSampleAligned_ + sampleBase + k) * sizeof(float);
                } else if (i >= attnRowOffset_ && i < attnRowOffset_ + effectiveK_) {
                    dotSourceBytes = (15 * dotSampleAligned_ + sampleBase + i - attnRowOffset_) * sizeof(float);
                }
                const uint32_t flatIndex = slot * gradOffsetRowAligned_ + i;
                gradDotInterleaveIndex_.SetValue(static_cast<int32_t>(flatIndex), dotSourceBytes);
            }
        }
        const uint32_t rowTail = gradOffsetRowAligned_ - 1;
        for (uint32_t i = 0; i < paddedOffsetDim_; ++i) {
            uint32_t sourceBytes = rowTail * sizeof(float);
            if (i < usedOffset) {
                const uint32_t group = i / (effectiveK_ * 3);
                const uint32_t position = i % (effectiveK_ * 3);
                const uint32_t rowOffset =
                    position < 2 * effectiveK_ ? position : attnRowOffset_ + position - 2 * effectiveK_;
                sourceBytes = (group * gradOffsetRowAligned_ + rowOffset) * sizeof(float);
            }
            gradCompactIndex_.SetValue(static_cast<int32_t>(i), sourceBytes);
        }

        const uint32_t sumsOffset = recordBatchNum_ * maskAligned_;
        const uint32_t anchorOffset =
            2 * sumsOffset + AlignUp(recordBatchNum_, static_cast<uint32_t>(FP32_BLOCK_ELEMENTS));
        for (uint32_t slot = 0; slot < recordBatchNum_; ++slot) {
            for (uint32_t k = 0; k < maskAligned_; ++k) {
                const uint32_t sourceBytes =
                    k < effectiveK_ ? (sumsOffset + slot) * sizeof(float) : anchorOffset * sizeof(float);
                softmaxBcastIndex_.SetValue(static_cast<int32_t>(slot * maskAligned_ + k), sourceBytes);
            }
        }

        SetFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        WaitFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
    }

    // 初始化有效采样点在卷积窗内的坐标。顺序必须与 CPU/CUDA 标杆一致：
    // i（宽方向）为外层，j（高方向）为内层；remove_center 时压缩中心点。
    __aicore__ inline void InitKernelCoords() {
        Duplicate(kernelWLocal_, 0.0f, vecAligned_);
        Duplicate(kernelHLocal_, 0.0f, vecAligned_);
        SetFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
        WaitFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);

        const int32_t centerW = static_cast<int32_t>(kW_) / 2;
        const int32_t centerH = static_cast<int32_t>(kH_) / 2;
        uint32_t m = 0;
        for (int32_t i = 0; i < static_cast<int32_t>(kW_); ++i) {
            for (int32_t j = 0; j < static_cast<int32_t>(kH_); ++j) {
                if (removeCenter_ && i == centerW && j == centerH) {
                    continue;
                }
                kernelWLocal_.SetValue(static_cast<int32_t>(m), static_cast<float>(i));
                kernelHLocal_.SetValue(static_cast<int32_t>(m), static_cast<float>(j));
                ++m;
            }
        }

        SetFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
        WaitFlag<HardEvent::S_V>(SCALAR_TO_VEC_EVT);
    }

    __aicore__ inline void BuildSamplingMetaAll(uint32_t taskCount) {
        const uint32_t count = taskCount * group_ * effectiveK_;
        const uint32_t compareCount = recordMetaStride_;

        Add(dxAllLocal_, dxAllLocal_, tiledKernelWLocal_, count);
        Add(dyAllLocal_, dyAllLocal_, tiledKernelHLocal_, count);
        PipeBarrier<PIPE_V>();

        Axpy(wImLocal_, dxAllLocal_, offsetScale_, count);
        Axpy(hImLocal_, dyAllLocal_, offsetScale_, count);

        Cast(wLowLocal_, wImLocal_, RoundMode::CAST_FLOOR, count);
        Cast(hLowLocal_, hImLocal_, RoundMode::CAST_FLOOR, count);
        Sub(lwLocal_, wImLocal_, wLowLocal_, count);
        Sub(lhLocal_, hImLocal_, hLowLocal_, count);
        Duplicate(hCodeLocal_, 1.0f, count);
        Sub(hhLocal_, hCodeLocal_, lhLocal_, count);
        Duplicate(wCodeLocal_, 1.0f, count);
        Sub(hwLocal_, wCodeLocal_, lwLocal_, count);

        CompareScalar(validCmpLocal_, hLowLocal_, 0.0f, CMPMODE::GE, compareCount);
        Select(hCodeLocal_, validCmpLocal_, hCodeLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);

        Duplicate(sampleValidLocal_, 1.0f, count);
        CompareScalar(maskSecondLocal_, hLowLocal_, static_cast<float>(static_cast<int64_t>(hIn_)) - 1.0f, CMPMODE::LT,
            compareCount);
        Select(sampleValidLocal_, maskSecondLocal_, sampleValidLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        Muls(sampleValidLocal_, sampleValidLocal_, static_cast<float>(CORNER_VALID_BL), count);
        Add(hCodeLocal_, hCodeLocal_, sampleValidLocal_, count);

        CompareScalar(validCmpLocal_, wLowLocal_, 0.0f, CMPMODE::GE, compareCount);
        Select(wCodeLocal_, validCmpLocal_, wCodeLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);

        Duplicate(sampleValidLocal_, 1.0f, count);
        CompareScalar(maskSecondLocal_, wLowLocal_, static_cast<float>(static_cast<int64_t>(wIn_)) - 1.0f, CMPMODE::LT,
            compareCount);
        Select(sampleValidLocal_, maskSecondLocal_, sampleValidLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        Muls(sampleValidLocal_, sampleValidLocal_, static_cast<float>(CORNER_VALID_TR), count);
        Add(wCodeLocal_, wCodeLocal_, sampleValidLocal_, count);
        Mul(hCodeLocal_, hCodeLocal_, wCodeLocal_, count);

        Duplicate(sampleValidLocal_, 1.0f, count);
        CompareScalar(validCmpLocal_, hImLocal_, -1.0f, CMPMODE::GT, compareCount);
        Select(sampleValidLocal_, validCmpLocal_, sampleValidLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        CompareScalar(
            maskSecondLocal_, hImLocal_, static_cast<float>(static_cast<int64_t>(hIn_)), CMPMODE::LT, compareCount);
        Select(sampleValidLocal_, maskSecondLocal_, sampleValidLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        CompareScalar(validCmpLocal_, wImLocal_, -1.0f, CMPMODE::GT, compareCount);
        Select(sampleValidLocal_, validCmpLocal_, sampleValidLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        CompareScalar(
            maskSecondLocal_, wImLocal_, static_cast<float>(static_cast<int64_t>(wIn_)), CMPMODE::LT, compareCount);
        Select(sampleValidLocal_, maskSecondLocal_, sampleValidLocal_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        Mul(hCodeLocal_, hCodeLocal_, sampleValidLocal_, count);
        Cast(cornerStateLocal_, hCodeLocal_, RoundMode::CAST_ROUND, count);
        Cast(hLowIntLocal_, hLowLocal_, RoundMode::CAST_FLOOR, count);
        Cast(wLowIntLocal_, wLowLocal_, RoundMode::CAST_FLOOR, count);
        Muls(cornerAddressLocal_, hLowIntLocal_, static_cast<int32_t>(wIn_) * static_cast<int32_t>(c_), count);
        Muls(addressTmpLocal_, wLowIntLocal_, static_cast<int32_t>(c_), count);
        Add(cornerAddressLocal_, cornerAddressLocal_, addressTmpLocal_, count);
        Muls(addressTmpLocal_, batchIdxLocal_, static_cast<int32_t>(batchImageElements_), count);
        Add(cornerAddressLocal_, cornerAddressLocal_, addressTmpLocal_, count);
        Add(cornerAddressLocal_, cornerAddressLocal_, tiledGroupBaseLocal_, count);
        Mul(w1Local_, hhLocal_, hwLocal_, count);
        Mul(w2Local_, hhLocal_, lwLocal_, count);
        Mul(w3Local_, lhLocal_, hwLocal_, count);
        Mul(w4Local_, lhLocal_, lwLocal_, count);
    }

    __aicore__ inline void LoadRandomCorners(int32_t recordBase, int32_t batchCount) {
        const int32_t sampleCount = batchCount * static_cast<int32_t>(effectiveK_);
        const uint32_t sampleBase = static_cast<uint32_t>(recordBase) * effectiveK_;

        Gather(sampleAddressLocal_, sampleValidLocal_, identityIndex_, sampleBase * sizeof(float),
            static_cast<uint32_t>(sampleCount));
        Gather(sampleStateLocal_, cornerStateLocal_.ReinterpretCast<float>(), identityIndex_,
            sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        SetFlag<HardEvent::MTE2_V>(COPY_TOPGRAD_EVT);
        WaitFlag<HardEvent::MTE2_V>(COPY_TOPGRAD_EVT);
        for (uint32_t slot = 0; slot < static_cast<uint32_t>(batchCount); ++slot) {
            const uint32_t srcShape[2] = {1, dAlign_};
            const uint32_t dstShape[2] = {effectiveK_, dAlign_};
            BroadCast<float, 2, 0>(topGradSampleLocal_[slot * effectiveK_ * dAlign_],
                topGradBatchLocal_[slot * dAlign_], dstShape, srcShape);
        }
        Gather(
            lhSampleLocal_, lhLocal_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            lwSampleLocal_, lwLocal_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            hhSampleLocal_, hhLocal_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            hwSampleLocal_, hwLocal_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            w1SampleLocal_, w1Local_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            w2SampleLocal_, w2Local_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            w3SampleLocal_, w3Local_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        Gather(
            w4SampleLocal_, w4Local_, identityIndex_, sampleBase * sizeof(float), static_cast<uint32_t>(sampleCount));
        if constexpr (softmax) {
            Gather(maskSampleLocal_, maskAllLocal_[static_cast<uint32_t>(recordBase) * maskAligned_], maskSlotIndex_,
                0U, static_cast<uint32_t>(sampleCount));
        } else {
            Adds(maskSampleLocal_,
                maskAllLocal_[static_cast<uint32_t>(recordBase) / recordBatchNum_ * maskCompactStride_], 0.0f,
                static_cast<uint32_t>(sampleCount));
        }
        ScatterGradX(batchCount);
        Duplicate(cornerAllLocal_, 0.0f, CORNERS_PER_POINT * cornerPlaneElements_);
        SetFlag<HardEvent::V_MTE2>(VEC_TO_MTE2_EVT);
        WaitFlag<HardEvent::V_MTE2>(VEC_TO_MTE2_EVT);
        SetFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);
        WaitFlag<HardEvent::V_S>(VEC_TO_SCALAR_EVT);

        LocalTensor<uint64_t> statePairs = sampleStateIntLocal_.ReinterpretCast<uint64_t>();
        LocalTensor<uint64_t> addressPairs = sampleAddressIntLocal_.ReinterpretCast<uint64_t>();
        int32_t sampleIdx = 0;
        for (; sampleIdx + 1 < sampleCount; sampleIdx += 2) {
            const uint64_t statePair = statePairs.GetValue(sampleIdx >> 1);
            const uint64_t addressPair = addressPairs.GetValue(sampleIdx >> 1);
            LoadAndScatterSample(
                sampleIdx, static_cast<int32_t>(statePair), static_cast<int64_t>(static_cast<int32_t>(addressPair)));
            LoadAndScatterSample(sampleIdx + 1, static_cast<int32_t>(statePair >> 32),
                static_cast<int64_t>(static_cast<int32_t>(addressPair >> 32)));
        }
        if (sampleIdx < sampleCount) {
            LoadAndScatterSample(
                sampleIdx, sampleStateIntLocal_.GetValue(sampleIdx), sampleAddressIntLocal_.GetValue(sampleIdx));
        }
        SetFlag<HardEvent::MTE2_V>(COPY_TOPGRAD_EVT);
        WaitFlag<HardEvent::MTE2_V>(COPY_TOPGRAD_EVT);
        SetFlag<HardEvent::MTE3_V>(MTE3_TO_VEC_EVT);
    }

    __aicore__ inline void LoadAndScatterSample(int32_t sampleIdx, int32_t state, int64_t rowBase) {
        {
            int64_t bottomRow = rowBase + rowStride_;
            uint64_t dstBase = static_cast<uint64_t>(sampleIdx) * dAlign_;

            if (state == 15) {
                DataCopyPad(cornerAllLocal_[dstBase], xGm_[rowBase],
                    {2, groupChannelsBytes_, cornerPairSrcStrideBytes_, cornerPairDstStrideBlocks_, 0}, {});
                DataCopyPad(cornerAllLocal_[2 * cornerPlaneElements_ + dstBase], xGm_[bottomRow],
                    {2, groupChannelsBytes_, cornerPairSrcStrideBytes_, cornerPairDstStrideBlocks_, 0}, {});
                DataCopyPad(gradXGm_[rowBase], scatterAllLocal_[dstBase],
                    {2, groupChannelsBytes_, cornerPairDstStrideBlocks_, cornerPairSrcStrideBytes_, 0});
                DataCopyPad(gradXGm_[bottomRow], scatterAllLocal_[2 * cornerPlaneElements_ + dstBase],
                    {2, groupChannelsBytes_, cornerPairDstStrideBlocks_, cornerPairSrcStrideBytes_, 0});
                return;
            }

            if ((state & CORNER_VALID_TL) != 0) {
                DataCopyPad(cornerAllLocal_[dstBase], xGm_[rowBase], {1, groupChannelsBytes_, 0, 0, 0},
                    {true, 0, static_cast<uint8_t>(dAlign_ - groupChannels_), 0.0f});
                DataCopyPad(gradXGm_[rowBase], scatterAllLocal_[dstBase], {1, groupChannelsBytes_, 0, 0, 0});
            }
            if ((state & CORNER_VALID_TR) != 0) {
                DataCopyPad(cornerAllLocal_[cornerPlaneElements_ + dstBase], xGm_[rowBase + c_],
                    {1, groupChannelsBytes_, 0, 0, 0}, {true, 0, static_cast<uint8_t>(dAlign_ - groupChannels_), 0.0f});
                DataCopyPad(gradXGm_[rowBase + c_], scatterAllLocal_[cornerPlaneElements_ + dstBase],
                    {1, groupChannelsBytes_, 0, 0, 0});
            }
            if ((state & CORNER_VALID_BL) != 0) {
                DataCopyPad(cornerAllLocal_[2 * cornerPlaneElements_ + dstBase], xGm_[bottomRow],
                    {1, groupChannelsBytes_, 0, 0, 0}, {true, 0, static_cast<uint8_t>(dAlign_ - groupChannels_), 0.0f});
                DataCopyPad(gradXGm_[bottomRow], scatterAllLocal_[2 * cornerPlaneElements_ + dstBase],
                    {1, groupChannelsBytes_, 0, 0, 0});
            }
            if ((state & CORNER_VALID_BR) != 0) {
                DataCopyPad(cornerAllLocal_[3 * cornerPlaneElements_ + dstBase], xGm_[bottomRow + c_],
                    {1, groupChannelsBytes_, 0, 0, 0}, {true, 0, static_cast<uint8_t>(dAlign_ - groupChannels_), 0.0f});
                DataCopyPad(gradXGm_[bottomRow + c_], scatterAllLocal_[3 * cornerPlaneElements_ + dstBase],
                    {1, groupChannelsBytes_, 0, 0, 0});
            }
        }
    }

    __aicore__ inline void LoadTopGrads(uint32_t taskStart, int32_t recordBase, int32_t batchCount) {
        const uint64_t gmBase =
            (static_cast<uint64_t>(taskStart) * group_ + static_cast<uint64_t>(recordBase)) * groupChannels_;
        SetFlag<HardEvent::V_MTE2>(VEC_TO_MTE2_EVT);
        WaitFlag<HardEvent::V_MTE2>(VEC_TO_MTE2_EVT);
        DataCopyPad(topGradBatchLocal_, gradYGm_[gmBase],
            {static_cast<uint16_t>(batchCount), groupChannelsBytes_, 0, 0, 0},
            {true, 0, static_cast<uint8_t>(dAlign_ - groupChannels_), 0.0f});
    }

    __aicore__ inline void AccumulateDotPerSample(int32_t recordBase, int32_t batchCount) {
        const uint32_t count = static_cast<uint32_t>(batchCount * static_cast<int32_t>(effectiveK_));

        for (uint32_t corner = 0; corner < CORNERS_PER_POINT; ++corner) {
            Mul(cornerAllLocal_[corner * cornerPlaneElements_], cornerAllLocal_[corner * cornerPlaneElements_],
                topGradSampleLocal_, count * dAlign_);
        }

        const uint32_t reduceShape[2] = {count, dAlign_};
        for (uint32_t corner = 0; corner < CORNERS_PER_POINT; ++corner) {
            ReduceSum<float, Pattern::Reduce::AR, false>(dotSampleLocal_[corner * dotSampleAligned_],
                cornerAllLocal_[corner * cornerPlaneElements_], dotReduceTmpLocal_, reduceShape, true);
        }

        Mul(attnDotLocal_, tlSampleLocal_, w1SampleLocal_, count);
        MulAddDst(attnDotLocal_, trSampleLocal_, w2SampleLocal_, count);
        MulAddDst(attnDotLocal_, blSampleLocal_, w3SampleLocal_, count);
        MulAddDst(attnDotLocal_, brSampleLocal_, w4SampleLocal_, count);

        Sub(dotScratchLocal_, trSampleLocal_, tlSampleLocal_, count);
        Mul(dxSampleLocal_, dotScratchLocal_, hhSampleLocal_, count);
        Sub(dotScratchLocal_, brSampleLocal_, blSampleLocal_, count);
        MulAddDst(dxSampleLocal_, dotScratchLocal_, lhSampleLocal_, count);

        Sub(dotScratchLocal_, blSampleLocal_, tlSampleLocal_, count);
        Mul(dySampleLocal_, dotScratchLocal_, hwSampleLocal_, count);
        Sub(dotScratchLocal_, brSampleLocal_, trSampleLocal_, count);
        MulAddDst(dySampleLocal_, dotScratchLocal_, lwSampleLocal_, count);

        Muls(dotScratchLocal_, maskSampleLocal_, offsetScale_, count);
        Mul(dxSampleLocal_, dxSampleLocal_, dotScratchLocal_, count);
        Mul(dySampleLocal_, dySampleLocal_, dotScratchLocal_, count);

        Gather(gradOffsetLocal_[static_cast<uint32_t>(recordBase) * gradOffsetRowAligned_], dotSampleLocal_,
            gradDotInterleaveIndex_, 0U, static_cast<uint32_t>(batchCount) * gradOffsetRowAligned_);
    }

    __aicore__ inline void ScatterGradX(int32_t batchCount) {
        const uint32_t count = static_cast<uint32_t>(batchCount * static_cast<int32_t>(effectiveK_));

        WaitFlag<HardEvent::MTE3_V>(MTE3_TO_VEC_EVT);
        Mul(tlCoeffLocal_, w1SampleLocal_, maskSampleLocal_, count);
        Mul(trCoeffLocal_, w2SampleLocal_, maskSampleLocal_, count);
        Mul(blCoeffLocal_, w3SampleLocal_, maskSampleLocal_, count);
        Mul(brCoeffLocal_, w4SampleLocal_, maskSampleLocal_, count);

        const uint32_t weightBlocks =
            (count + static_cast<uint32_t>(FP32_BLOCK_ELEMENTS) - 1) / static_cast<uint32_t>(FP32_BLOCK_ELEMENTS);
        const uint32_t tailOffset = dAlign_ - static_cast<uint32_t>(FP32_BLOCK_ELEMENTS);
        Brcb(scatterAllLocal_[tailOffset], tlCoeffLocal_, weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_BLOCK_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        Brcb(scatterAllLocal_[cornerPlaneElements_ + tailOffset], trCoeffLocal_, weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_BLOCK_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        Brcb(scatterAllLocal_[2 * cornerPlaneElements_ + tailOffset], blCoeffLocal_, weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_BLOCK_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        Brcb(scatterAllLocal_[3 * cornerPlaneElements_ + tailOffset], brCoeffLocal_, weightBlocks,
            {static_cast<uint16_t>(dAlign_ / FP32_BLOCK_ELEMENTS), static_cast<uint16_t>(dAlign_)});
        const uint32_t planeRows = dotSampleAligned_;
        for (uint32_t corner = 0; corner < CORNERS_PER_POINT; ++corner) {
            const uint32_t planeBase = corner * cornerPlaneElements_;
            for (uint32_t channelBase = 0; channelBase < dAlign_;
                 channelBase += static_cast<uint32_t>(FP32_REPEAT_MAX_ELEMENTS)) {
                const uint32_t channelCount = dAlign_ - channelBase < static_cast<uint32_t>(FP32_REPEAT_MAX_ELEMENTS)
                    ? dAlign_ - channelBase
                    : static_cast<uint32_t>(FP32_REPEAT_MAX_ELEMENTS);
                for (uint32_t rowBase = 0; rowBase < planeRows; rowBase += 255U) {
                    const uint32_t rows = planeRows - rowBase < 255U ? planeRows - rowBase : 255U;
                    Mul(scatterAllLocal_[planeBase + rowBase * dAlign_ + channelBase],
                        topGradSampleLocal_[rowBase * dAlign_ + channelBase],
                        scatterAllLocal_[planeBase + rowBase * dAlign_ + tailOffset], channelCount,
                        static_cast<uint8_t>(rows),
                        {1, 1, 0, static_cast<uint8_t>(dAlign_ / FP32_BLOCK_ELEMENTS),
                            static_cast<uint8_t>(dAlign_ / FP32_BLOCK_ELEMENTS),
                            static_cast<uint8_t>(dAlign_ / FP32_BLOCK_ELEMENTS)});
                }
            }
        }

        SetFlag<HardEvent::V_MTE3>(VEC_TO_MTE3_EVT);
        WaitFlag<HardEvent::V_MTE3>(VEC_TO_MTE3_EVT);
    }

    __aicore__ inline void LoadRawOffsets(uint32_t taskStart, uint32_t taskCount) {
        const uint64_t gmBase = static_cast<uint64_t>(taskStart) * paddedOffsetDim_;
        DataCopyPad(rawOffsetLocal_, offsetGm_[gmBase],
            {static_cast<uint16_t>(taskCount), static_cast<uint32_t>(paddedOffsetDim_ * sizeof(float)), 0,
                rawDstStrideBlocks_, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(COPY_OFFSET_TO_VEC_EVT);
    }

    __aicore__ inline void SplitOffsets() {
        WaitFlag<HardEvent::MTE2_V>(COPY_OFFSET_TO_VEC_EVT);
        const uint32_t gatherCount = taskTileNum_ * group_ * effectiveK_;
        Gather(dxAllLocal_, rawOffsetLocal_, offsetGatherIndex_, 0U, gatherCount);
        Gather(dyAllLocal_, rawOffsetLocal_, offsetGatherIndex_, static_cast<uint32_t>(sizeof(float)), gatherCount);
        if constexpr (softmax) {
            Gather(maskAllLocal_, rawOffsetLocal_, offsetGatherIndex_[recordMetaStride_], 0U,
                taskTileNum_ * group_ * maskAligned_);
        } else {
            const uint32_t maskBlocks =
                (taskTileNum_ * group_ + recordBatchNum_ - 1) / recordBatchNum_ * maskCompactStride_;
            Gather(maskAllLocal_, rawOffsetLocal_, maskCompactIndex_, 0U, maskBlocks);
        }
    }

    __aicore__ inline void SoftmaxAllGroups(uint32_t taskCount) {
        const uint32_t rows = taskCount * group_;
        SoftMax<float, true, false>(
            maskAllLocal_, maskAllLocal_, softmaxTiling_, SoftMaxShapeInfo{rows, maskAligned_, rows, effectiveK_});
    }

    __aicore__ inline void FillTaskCoords(uint32_t taskStart) {
        uint32_t count = taskTileNum_ * group_ * effectiveK_;
        LocalTensor<float> taskValue = recordMetaLocal_;
        LocalTensor<float> quotient = recordMetaLocal_[recordMetaStride_];
        LocalTensor<float> scratch = recordMetaLocal_[2 * recordMetaStride_];
        LocalTensor<int32_t> hIdx = recordMetaLocal_[3 * recordMetaStride_].ReinterpretCast<int32_t>();

        Adds(taskValue, taskOffsetLocal_, static_cast<float>(static_cast<int32_t>(taskStart)), count);
        Duplicate(quotient, featureMapSizeF_, count);
        Div(quotient, taskValue, quotient, count);
        Cast(batchIdxLocal_, quotient, RoundMode::CAST_FLOOR, count);
        Cast(quotient, batchIdxLocal_, RoundMode::CAST_NONE, count);
        Muls(quotient, quotient, featureMapSizeF_, count);
        Sub(taskValue, taskValue, quotient, count);

        Duplicate(scratch, wOutF_, count);
        Div(scratch, taskValue, scratch, count);
        Cast(hIdx, scratch, RoundMode::CAST_FLOOR, count);
        Cast(quotient, hIdx, RoundMode::CAST_NONE, count);
        Muls(scratch, quotient, wOutF_, count);
        Sub(taskValue, taskValue, scratch, count);

        Muls(taskValue, taskValue, strideWF_, count);
        Adds(taskValue, taskValue, taskWOriginConst_, count);
        Adds(taskValue, taskValue, -taskWHalfScale_, count);
        Muls(quotient, quotient, strideHF_, count);
        Adds(quotient, quotient, taskHOriginConst_, count);
        Adds(quotient, quotient, -taskHHalfScale_, count);
    }

    __aicore__ inline void ProcessTaskGroup(int32_t recordBase, int32_t recordBatchCount) {
        const uint32_t batch = static_cast<uint32_t>(recordBatchCount);
        const uint32_t rowElems = batch * maskAligned_;
        const uint32_t maskRowBase = static_cast<uint32_t>(recordBase) * maskAligned_;

        Duplicate(softmaxProdLocal_, 0.0f, rowElems);
        for (uint32_t slot = 0; slot < batch; ++slot) {
            const uint32_t outputRecord = static_cast<uint32_t>(recordBase) + slot;
            Mul(softmaxProdLocal_[slot * maskAligned_], maskAllLocal_[outputRecord * maskAligned_],
                gradOffsetLocal_[outputRecord * gradOffsetRowAligned_ + attnRowOffset_], effectiveK_);
        }

        const uint32_t reduceShape[2] = {batch, maskAligned_};
        ReduceSum<float, Pattern::Reduce::AR, false>(
            softmaxSumLocal_, softmaxProdLocal_, dotReduceTmpLocal_, reduceShape, true);
        Gather(softmaxBcastLocal_, softmaxProdLocal_, softmaxBcastIndex_, 0U, rowElems);
        PipeBarrier<PIPE_V>();

        Mul(softmaxBcastLocal_, maskAllLocal_[maskRowBase], softmaxBcastLocal_, rowElems);
        for (uint32_t slot = 0; slot < batch; ++slot) {
            const uint32_t outputRecord = static_cast<uint32_t>(recordBase) + slot;
            Sub(gradOffsetLocal_[outputRecord * gradOffsetRowAligned_ + attnRowOffset_],
                softmaxProdLocal_[slot * maskAligned_], softmaxBcastLocal_[slot * maskAligned_], effectiveK_);
        }
    }

    __aicore__ inline void ProcessRecordBatch(uint32_t taskStart, int32_t recordBase, int32_t recordBatchCount) {
        LoadTopGrads(taskStart, recordBase, recordBatchCount);
        LoadRandomCorners(recordBase, recordBatchCount);
        AccumulateDotPerSample(recordBase, recordBatchCount);
        if constexpr (softmax) {
            ProcessTaskGroup(recordBase, recordBatchCount);
        }
    }

    __aicore__ inline void CopyGradOffsetTile(uint32_t taskStart, uint32_t taskCount) {
        WaitFlag<HardEvent::MTE3_V>(COPY_GRADOFFSET_EVT);
        Gather(gradCopyLocal_, gradOffsetLocal_, gradCompactTable_, 0U, taskCount * paddedOffsetDim_);
        SetFlag<HardEvent::V_MTE3>(VEC_TO_MTE3_EVT);
        WaitFlag<HardEvent::V_MTE3>(VEC_TO_MTE3_EVT);

        const uint64_t gmBase = static_cast<uint64_t>(taskStart) * paddedOffsetDim_;
        DataCopyPad(gradOffsetGm_[gmBase], gradCopyLocal_,
            {static_cast<uint16_t>(taskCount), static_cast<uint32_t>(paddedOffsetDim_ * sizeof(float)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(COPY_GRADOFFSET_EVT);
    }

    __aicore__ inline void ProcessTaskTile(uint32_t taskStart, uint32_t taskCount) {
        LoadRawOffsets(taskStart, taskCount);
        FillTaskCoords(taskStart);
        SplitOffsets();
        if constexpr (softmax) {
            PipeBarrier<PIPE_V>();
            SoftmaxAllGroups(taskCount);
        }
        BuildSamplingMetaAll(taskCount);

        const int32_t sampleTotal = static_cast<int32_t>(taskCount * group_ * effectiveK_);
        const int32_t sampleBatch = static_cast<int32_t>(recordBatchNum_ * effectiveK_);
        SetAtomicAdd<float>();
        for (int32_t sampleBase = 0; sampleBase < sampleTotal; sampleBase += sampleBatch) {
            const int32_t batchSamples =
                sampleTotal - sampleBase < sampleBatch ? sampleTotal - sampleBase : sampleBatch;
            const int32_t recordBase = sampleBase / static_cast<int32_t>(effectiveK_);
            const int32_t recordBatchCount = batchSamples / static_cast<int32_t>(effectiveK_);
            ProcessRecordBatch(taskStart, recordBase, recordBatchCount);
        }
        // grad_offset 是普通覆盖写，必须在 DMA atomic 作用域外执行。
        SetAtomicNone();
        CopyGradOffsetTile(taskStart, taskCount);
    }
};

template <bool softmax> __aicore__ inline void DeformableConv2dGradV4Kernel<softmax>::Process() {
    for (uint32_t taskIdx = taskStart_; taskIdx < taskEnd_; taskIdx += taskTileNum_) {
        const uint32_t taskCount = taskEnd_ - taskIdx < taskTileNum_ ? taskEnd_ - taskIdx : taskTileNum_;
        ProcessTaskTile(taskIdx, taskCount);
    }
    WaitFlag<HardEvent::MTE3_V>(COPY_GRADOFFSET_EVT);
    WaitFlag<HardEvent::MTE3_V>(MTE3_TO_VEC_EVT);
}

extern "C" __global__ __aicore__ void deformable_conv2d_grad_v4(
    GM_ADDR x, GM_ADDR offset, GM_ADDR gradY, GM_ADDR gradX, GM_ADDR gradOffset, GM_ADDR workspace, GM_ADDR tiling) {
    SetSysWorkspace(workspace);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        DeformableConv2dGradV4Kernel<false> op;
        op.Init(x, offset, gradY, gradX, gradOffset, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        DeformableConv2dGradV4Kernel<true> op;
        op.Init(x, offset, gradY, gradX, gradOffset, &tilingData, &pipe);
        op.Process();
    }
}
