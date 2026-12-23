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
#include "simt_api/device_functions.h"
using namespace AscendC;

static constexpr uint32_t PATTERN8_0 = 16843009; // 00000001 00000001 00000001 00000001
static constexpr uint32_t RANK_KIND = 3;
static constexpr uint32_t THREAD_NUM = 2048;

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void CopyInComputeSIMT(__gm__ float *depthGm_,
    __gm__ float *featGm_, __ubuf__ int32_t *ranksFeat_, __ubuf__ int32_t *ranksDepth_, __ubuf__ float *out_,
    uint32_t rank_simt, uint64_t rankOff) {
    int32_t xIdx = threadIdx.x;
    int32_t yIdx = threadIdx.y;
    int32_t xBlockDim = blockDim.x;
    int32_t yBlockDim = blockDim.y;

    for (int32_t i = yIdx; i < rank_simt; i += yBlockDim) {
        uint64_t rf = static_cast<uint64_t>(ranksFeat_[rankOff + i]) * xBlockDim;
        int32_t rd = ranksDepth_[rankOff + i];

        float depthVal = depthGm_[rd];
        float featVal = featGm_[rf + xIdx];

        out_[i * xBlockDim + xIdx] = featVal * depthVal;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void CopyInComputeFastSIMT(__gm__ float *depthGm_,
    __gm__ float *featGm_, __ubuf__ int32_t *ranksFeat_, __ubuf__ int32_t *ranksDepth_, __ubuf__ float *out_,
    uint32_t rank_simt, uint64_t rankOff) {
    int32_t xIdx = threadIdx.x;
    int32_t yIdx = threadIdx.y;
    int32_t xBlockDim = blockDim.x;
    int32_t yBlockDim = blockDim.y;

    for (int32_t i = yIdx; i < rank_simt; i += yBlockDim) {
        uint64_t rf = static_cast<uint64_t>(ranksFeat_[rankOff + i]) * (xBlockDim * 2);
        int32_t rd = ranksDepth_[rankOff + i];

        float depthVal = depthGm_[rd];
        float featVal0 = featGm_[rf + xIdx * 2];
        float featVal1 = featGm_[rf + xIdx * 2 + 1];
        out_[i * xBlockDim * 2 + xIdx * 2] = featVal0 * depthVal;
        out_[i * xBlockDim * 2 + xIdx * 2 + 1] = featVal1 * depthVal;
    }
}

template <bool with_depth> class BEVPoolV3Kernel {
  public:
    __aicore__ inline BEVPoolV3Kernel() = delete;

    __aicore__ inline ~BEVPoolV3Kernel() = default;

    __aicore__ inline BEVPoolV3Kernel(TPipe *pipe, GM_ADDR depth, GM_ADDR feat, GM_ADDR ranksDepth, GM_ADDR ranksFeat,
        GM_ADDR ranksBev, GM_ADDR out, const BEVPoolV3TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), channel_(tiling.channel) {
        InitTask(tiling);
        InitOffset();
        InitGM(depth, feat, ranksDepth, ranksFeat, ranksBev, out);
        InitBuffer();
    }

    __aicore__ inline void Process();
    __aicore__ inline void ProcessWithoutDepth();

  private:
    __aicore__ inline void InitTask(const BEVPoolV3TilingData &tiling) {
        int32_t avgTaskNum = tiling.avgTaskNum;
        int32_t tailTaskNum = tiling.tailTaskNum;
        totalTaskNum_ = tiling.totalTaskNum;
        avgRankNum_ = tiling.avgRankNum;
        tailRankNum_ = tiling.tailRankNum;
        rankStep_ = tiling.rankStep;
        bufferNum_ = tiling.bufferNum;
        // 前 tailtasknum 核 多处理一个task
        if (blkIdx_ < tailTaskNum) {
            taskStartIdx_ = blkIdx_ * (avgTaskNum + 1);
            taskEndIdx_ = taskStartIdx_ + avgTaskNum + 1;
        } else { // 后面的核按平均来，偏置为tailTaskNum
            taskStartIdx_ = blkIdx_ * avgTaskNum + tailTaskNum;
            taskEndIdx_ = taskStartIdx_ + avgTaskNum;
        }
    }

    __aicore__ inline void InitOffset() {
        rankSize_ = AlignUp(avgRankNum_, B32_DATA_NUM_PER_BLOCK);
        rankBevOffset_ = 0;
        if (with_depth) {
            rankFeatOffset_ = rankBevOffset_ + rankSize_;
            rankDepthOffset_ = rankFeatOffset_ + rankSize_;
            rankBatchSize_ = rankSize_ * RANK_KIND;
            srcS[0] = rankStep_;
            srcS[1] = 1;
            dstS[0] = rankStep_;
            dstS[1] = channel_;
        }
    }

    __aicore__ inline void InitGM(
        GM_ADDR depth, GM_ADDR feat, GM_ADDR ranksDepth, GM_ADDR ranksFeat, GM_ADDR ranksBev, GM_ADDR out) {
        if (with_depth) {
            depthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(depth));
            ranksDepthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranksDepth));
            ranksFeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranksFeat));
        }
        featGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(feat));
        ranksBevGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranksBev));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
    }

    __aicore__ inline void InitBuffer() {
        if (with_depth) {
            pipe_->InitBuffer(ranksBuf_, bufferNum_ * rankBatchSize_ * sizeof(int32_t));
            pipe_->InitBuffer(outBuf_, bufferNum_ * rankStep_ * channel_ * sizeof(float));

            ranksBev_ = ranksBuf_.Get<int32_t>();
            ranksFeat_ = ranksBev_[rankSize_];
            ranksDepth_ = ranksFeat_[rankSize_];

            out_ = outBuf_.Get<float>();
        } else {
            pipe_->InitBuffer(ranksNoDepBuf_, bufferNum_ * rankSize_ * sizeof(int32_t));
            pipe_->InitBuffer(inNoDepBuf_, bufferNum_ * rankSize_ * channel_ * sizeof(float));
        }
    }

    __aicore__ inline void CopyOut(uint8_t ping, uint32_t step, uint64_t off, uint64_t featOff);
    __aicore__ inline void ComputeOneRank(uint8_t bufId, uint32_t step, uint64_t offset, uint64_t featOff);
    __aicore__ inline void ProcessQuadRank(
        int32_t rankOffset, uint32_t step0, uint32_t step1, uint32_t step2, uint32_t step3, int32_t idx);
    __aicore__ inline void ProcessSingle(uint8_t ping, uint64_t taskIdx, uint32_t rankNum);

    __aicore__ inline void CopyInWithoutDepth(uint8_t ping, uint64_t taskIdx, uint32_t actualRankNum);
    __aicore__ inline void CopyOutWithoutDepth(uint8_t ping, uint32_t actualRankNum);

    __aicore__ inline void callSIMTFunc(GlobalTensor<float> depthGm, GlobalTensor<float> featGm,
        LocalTensor<int32_t> ranksFeat, LocalTensor<int32_t> ranksDepth, LocalTensor<float> out, uint32_t rank_simt,
        uint64_t rankOff);

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> depthGm_, featGm_, outGm_;
    GlobalTensor<int32_t> ranksDepthGm_, ranksFeatGm_, ranksBevGm_;
    TBuf<TPosition::VECCALC> ranksNoDepBuf_;
    TBuf<TPosition::VECCALC> inNoDepBuf_;

    TBuf<TPosition::VECCALC> ranksBuf_, featBuf_, depthBuf_, depthGatherTmpBuf_, depthCopyTmpBuf_, patternBuf_, outBuf_;

    LocalTensor<int32_t> ranksBev_, ranksFeat_, ranksDepth_;
    LocalTensor<float> featLocal_, depthLocal_, depthTmp_, depthGather_, out_;
    LocalTensor<uint32_t> patternLocal_;

    uint32_t taskStartIdx_, taskEndIdx_, totalTaskNum_;
    int32_t channel_;
    uint32_t rankSize_, avgRankNum_, tailRankNum_, rankBatchSize_;
    uint64_t rankDepthOffset_, rankFeatOffset_, rankBevOffset_;

    uint32_t srcS[2], dstS[2];
    uint32_t rankStep_, bufferNum_;
};

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::CopyOut(
    uint8_t ping, uint32_t step, uint64_t off, uint64_t featOff) {
    WaitFlag<HardEvent::V_MTE3>(ping);
    SetAtomicAdd<float>();
    for (int32_t j = 0; j < step; j++) {
        uint64_t rb = static_cast<uint64_t>(ranksBev_.GetValue(off + j)) * channel_;
        DataCopy(outGm_[rb], out_[featOff + j * channel_], channel_);
    }
    SetAtomicNone();
    SetFlag<HardEvent::MTE3_V>(ping);
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::callSIMTFunc(GlobalTensor<float> depthGm,
    GlobalTensor<float> featGm, LocalTensor<int32_t> ranksFeat, LocalTensor<int32_t> ranksDepth, LocalTensor<float> out,
    uint32_t rank_simt, uint64_t rankOff) {
    if (channel_ % 2 == 0) {
        Simt::VF_CALL<CopyInComputeFastSIMT>(Simt::Dim3{channel_ / 2, THREAD_NUM / channel_ * 2},
            (__gm__ float *)depthGm.GetPhyAddr(), (__gm__ float *)featGm.GetPhyAddr(),
            (__ubuf__ int32_t *)ranksFeat.GetPhyAddr(), (__ubuf__ int32_t *)ranksDepth.GetPhyAddr(),
            (__ubuf__ float *)out.GetPhyAddr(), rank_simt, rankOff);
    } else {
        Simt::VF_CALL<CopyInComputeSIMT>(Simt::Dim3{channel_, THREAD_NUM / channel_},
            (__gm__ float *)depthGm.GetPhyAddr(), (__gm__ float *)featGm.GetPhyAddr(),
            (__ubuf__ int32_t *)ranksFeat.GetPhyAddr(), (__ubuf__ int32_t *)ranksDepth.GetPhyAddr(),
            (__ubuf__ float *)out.GetPhyAddr(), rank_simt, rankOff);
    }
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::ComputeOneRank(
    uint8_t bufId, uint32_t step, uint64_t offset, uint64_t featOff) {
    if (unlikely(step == 0)) {
        return;
    }

    WaitFlag<HardEvent::MTE3_V>(bufId);
    callSIMTFunc(depthGm_, featGm_, ranksFeat_, ranksDepth_, out_[featOff], step, offset);
    SetFlag<HardEvent::V_MTE3>(bufId);
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::ProcessQuadRank(
    int32_t rankOffset, uint32_t step0, uint32_t step1, uint32_t step2, uint32_t step3, int32_t idx) {
    uint64_t offset0 = rankOffset + idx * rankStep_;
    uint64_t offset1 = offset0 + rankStep_;
    uint64_t offset2 = offset1 + rankStep_;
    uint64_t offset3 = offset2 + rankStep_;

    uint64_t featOffset0 = 0;
    uint64_t featOffset1 = rankStep_ * channel_;
    uint64_t featOffset2 = featOffset1 + rankStep_ * channel_;
    uint64_t featOffset3 = featOffset2 + rankStep_ * channel_;
    // 先把 4 个 rankStep 分片分别算进 4 份 out buffer。
    ComputeOneRank(0, step0, offset0, featOffset0);
    ComputeOneRank(1, step1, offset1, featOffset1);
    ComputeOneRank(2, step2, offset2, featOffset2);
    ComputeOneRank(3, step3, offset3, featOffset3);
    // 再分别从 4 份 out buffer atomic add 回 GM，逻辑对应原来的 Dual 版本。
    if (likely(step0 != 0)) {
        CopyOut(0, step0, offset0, featOffset0);
    }
    if (likely(step1 != 0)) {
        CopyOut(1, step1, offset1, featOffset1);
    }
    if (likely(step2 != 0)) {
        CopyOut(2, step2, offset2, featOffset2);
    }
    if (likely(step3 != 0)) {
        CopyOut(3, step3, offset3, featOffset3);
    }
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::ProcessSingle(
    uint8_t ping, uint64_t taskIdx, uint32_t actualRankNum) {
    int32_t rankOffset = ping * rankBatchSize_;

    WaitFlag<HardEvent::V_MTE2>(ping);
    DataCopyPad(ranksBev_[rankOffset], ranksBevGm_[taskIdx * avgRankNum_],
        {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
    DataCopyPad(ranksFeat_[rankOffset], ranksFeatGm_[taskIdx * avgRankNum_],
        {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
    DataCopyPad(ranksDepth_[rankOffset], ranksDepthGm_[taskIdx * avgRankNum_],
        {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
    SetFlag<HardEvent::MTE2_V>(ping);

    WaitFlag<HardEvent::MTE2_V>(ping);

    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);

    uint32_t cnt = (actualRankNum + rankStep_ - 1) / rankStep_;
    uint32_t tail = actualRankNum - (cnt - 1) * rankStep_;
    for (int32_t i = 0; i < cnt; i += bufferNum_) {
        uint32_t step0 = rankStep_;
        uint32_t step1 = rankStep_;
        uint32_t step2 = rankStep_;
        uint32_t step3 = rankStep_;
        uint32_t remain = cnt - i;

        if (remain == 1) {
            step0 = tail;
            step1 = 0;
            step2 = 0;
            step3 = 0;
        } else if (remain == 2) {
            step1 = tail;
            step2 = 0;
            step3 = 0;
        } else if (remain == 3) {
            step2 = tail;
            step3 = 0;
        } else if (unlikely(remain == 4)) {
            step3 = tail;
        }
        ProcessQuadRank(rankOffset, step0, step1, step2, step3, i);
    }
    SetFlag<HardEvent::V_MTE2>(ping);
}

template <bool with_depth> __aicore__ inline void BEVPoolV3Kernel<with_depth>::Process() {
    uint8_t ping = 0;
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::V_MTE2>(2);
    SetFlag<HardEvent::V_MTE2>(3);
    SetFlag<HardEvent::V_MTE2>(4);
    SetFlag<HardEvent::V_MTE2>(5);
    SetFlag<HardEvent::V_MTE2>(6);
    SetFlag<HardEvent::V_MTE2>(7);

    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    SetFlag<HardEvent::MTE3_V>(2);
    SetFlag<HardEvent::MTE3_V>(3);

    for (uint32_t i = taskStartIdx_; i < taskEndIdx_; ++i) {
        uint32_t actualRankNum = avgRankNum_;
        if (unlikely(i == totalTaskNum_ - 1)) {
            actualRankNum = tailRankNum_;
        }
        ProcessSingle(ping, i, actualRankNum);
        ping = (ping + 1) % bufferNum_;
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::V_MTE2>(3);
    WaitFlag<HardEvent::V_MTE2>(4);
    WaitFlag<HardEvent::V_MTE2>(5);
    WaitFlag<HardEvent::V_MTE2>(6);
    WaitFlag<HardEvent::V_MTE2>(7);

    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    WaitFlag<HardEvent::MTE3_V>(2);
    WaitFlag<HardEvent::MTE3_V>(3);
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::CopyInWithoutDepth(
    uint8_t ping, uint64_t taskIdx, uint32_t actualRankNum) {
    uint32_t rankOffset = ping * rankSize_;
    uint32_t inOffset = ping * rankSize_ * channel_;
    auto rankBev = ranksNoDepBuf_.Get<int32_t>()[rankOffset];
    auto inFeat = inNoDepBuf_.Get<float>()[inOffset];
    WaitFlag<HardEvent::MTE3_MTE2>(ping);
    DataCopyPad(
        rankBev, ranksBevGm_[taskIdx * avgRankNum_], {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
    DataCopyPad(inFeat, featGm_[taskIdx * avgRankNum_ * channel_],
        {1, uint32_t(actualRankNum * channel_ * sizeof(float)), 0, 0, 0}, {});
    // Scalar reads consume indices; MTE3 consumes the feature rows directly.
    SetFlag<HardEvent::MTE2_S>(ping);
    SetFlag<HardEvent::MTE2_MTE3>(ping);
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3Kernel<with_depth>::CopyOutWithoutDepth(uint8_t ping, uint32_t actualRankNum) {
    WaitFlag<HardEvent::MTE2_S>(ping);
    WaitFlag<HardEvent::MTE2_MTE3>(ping);
    uint32_t rankOffset = ping * rankSize_;
    uint32_t inOffset = ping * rankSize_ * channel_;
    auto rankBev = ranksNoDepBuf_.Get<int32_t>()[rankOffset];
    auto inFeat = inNoDepBuf_.Get<float>()[inOffset];
    SetAtomicAdd<float>();
    for (uint32_t row = 0; row < actualRankNum; ++row) {
        uint64_t offset = static_cast<uint64_t>(rankBev.GetValue(row)) * channel_;
        DataCopyPad(outGm_[offset], inFeat[row * channel_], {1, uint32_t(channel_ * sizeof(float)), 0, 0, 0});
    }
    SetAtomicNone();
    SetFlag<HardEvent::MTE3_MTE2>(ping);
}

template <bool with_depth> __aicore__ inline void BEVPoolV3Kernel<with_depth>::ProcessWithoutDepth() {
    for (uint32_t i = 0; i < bufferNum_; ++i) {
        SetFlag<HardEvent::MTE3_MTE2>(i);
    }
    CopyInWithoutDepth(0, taskStartIdx_, taskStartIdx_ == totalTaskNum_ - 1 ? tailRankNum_ : avgRankNum_);
    uint8_t ping = 0;
    for (uint32_t i = taskStartIdx_; i < taskEndIdx_; ++i) {
        uint32_t actualRankNum = avgRankNum_;
        if (unlikely(i == totalTaskNum_ - 1)) {
            actualRankNum = tailRankNum_;
        }
        uint8_t nextPing = 1 - ping;
        if (i + 1 < taskEndIdx_) {
            CopyInWithoutDepth(nextPing, i + 1, i + 1 == totalTaskNum_ - 1 ? tailRankNum_ : avgRankNum_);
        }
        CopyOutWithoutDepth(ping, actualRankNum);
        ping = nextPing;
    }
    for (uint32_t i = 0; i < bufferNum_; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(i);
    }
}

extern "C" __global__ __aicore__ void bev_pool_v3(GM_ADDR depth, GM_ADDR feat, GM_ADDR ranksDepth, GM_ADDR ranksFeat,
    GM_ADDR ranksBev, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(bevPoolTiling, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        BEVPoolV3Kernel<false> kernel(&pipe, depth, feat, ranksDepth, ranksFeat, ranksBev, out, bevPoolTiling);
        kernel.ProcessWithoutDepth();
    } else if (TILING_KEY_IS(1)) {
        BEVPoolV3Kernel<true> kernel(&pipe, depth, feat, ranksDepth, ranksFeat, ranksBev, out, bevPoolTiling);
        kernel.Process();
    }
}
