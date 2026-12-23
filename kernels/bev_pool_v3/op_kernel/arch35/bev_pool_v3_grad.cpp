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
using namespace AscendC;

static constexpr uint32_t RANK_KIND = 3;
static constexpr uint32_t BUFFER_NUM = 2;

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t THREAD_NUM = 1024;
static constexpr uint32_t CHANNEL_THREADS = 8;

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ComputeGradWithDepthSIMT(__gm__ float *gradOutGm,
    __gm__ float *depthGm, __gm__ float *featGm, __gm__ int32_t *ranksDepthGm, __gm__ int32_t *ranksFeatGm,
    __gm__ int32_t *ranksBevGm, __gm__ float *gradDepthGm, __gm__ float *gradFeatGm, uint64_t rankStart,
    uint64_t rankNum, uint32_t channel) {
    constexpr uint32_t RANKS_PER_WARP = WARP_SIZE / CHANNEL_THREADS;
    uint32_t xIdx = threadIdx.x;
    uint32_t rankInWarp = threadIdx.y % RANKS_PER_WARP;
    // Four ranks share a warp; all lanes must participate in tail reductions.
    for (uint64_t i = threadIdx.y - rankInWarp; i < rankNum; i += blockDim.y) {
        uint64_t rankIdx = rankStart + i + rankInWarp;
        bool validRank = i + rankInWarp < rankNum;
        int64_t rankDepth = 0;
        float gradDepth = 0.0f;
        if (validRank) {
            rankDepth = ranksDepthGm[rankIdx];
            int64_t rankFeat = static_cast<int64_t>(ranksFeatGm[rankIdx]) * channel;
            int64_t rankBev = static_cast<int64_t>(ranksBevGm[rankIdx]) * channel;
            float depth = depthGm[rankDepth];
            for (uint32_t channelIdx = xIdx; channelIdx < channel; channelIdx += CHANNEL_THREADS) {
                float gradOut = gradOutGm[rankBev + channelIdx];
                float feat = featGm[rankFeat + channelIdx];
                float product = gradOut * feat;
                gradDepth = gradDepth + product;
                Simt::AtomicAdd(gradFeatGm + rankFeat + channelIdx, gradOut * depth);
            }
        }
        for (uint32_t group = 0; group < RANKS_PER_WARP; ++group) {
            float sum = Simt::WarpReduceAddSync(rankInWarp == group ? gradDepth : 0.0f);
            if (validRank && rankInWarp == group && xIdx == 0) {
                Simt::AtomicAdd(gradDepthGm + rankDepth, sum);
            }
        }
    }
}

template <bool with_depth> class BEVPoolV3GradKernel {
  public:
    __aicore__ inline BEVPoolV3GradKernel() = delete;

    __aicore__ inline ~BEVPoolV3GradKernel() = default;

    __aicore__ inline BEVPoolV3GradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR depth, GM_ADDR feat, GM_ADDR ranksDepth,
        GM_ADDR ranksFeat, GM_ADDR ranksBev, GM_ADDR gradDepth, GM_ADDR gradFeat, const BEVPoolGradV3TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), channel_(tiling.channel) {
        InitTask(tiling);
        InitGM(gradOut, depth, feat, ranksDepth, ranksFeat, ranksBev, gradDepth, gradFeat);
        InitBuffer();
    }

    __aicore__ inline void Process();
    __aicore__ inline void ProcessWithoutDepth();

  private:
    __aicore__ inline void InitTask(const BEVPoolGradV3TilingData &tiling) {
        int32_t avgTaskNum = tiling.avgTaskNum;
        int32_t tailTaskNum = tiling.tailTaskNum;
        totalTaskNum_ = tiling.totalTaskNum;
        avgRankNum_ = tiling.avgRankNum;
        tailRankNum_ = tiling.tailRankNum;
        if (blkIdx_ < tailTaskNum) {
            taskStartIdx_ = blkIdx_ * (avgTaskNum + 1);
            taskEndIdx_ = taskStartIdx_ + avgTaskNum + 1;
        } else {
            taskStartIdx_ = blkIdx_ * avgTaskNum + tailTaskNum;
            taskEndIdx_ = taskStartIdx_ + avgTaskNum;
        }
    }

    __aicore__ inline void InitGM(GM_ADDR gradOut, GM_ADDR depth, GM_ADDR feat, GM_ADDR ranksDepth, GM_ADDR ranksFeat,
        GM_ADDR ranksBev, GM_ADDR gradDepth, GM_ADDR gradFeat) {
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        featGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(feat));
        ranksBevGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranksBev));
        gradFeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradFeat));
        if (with_depth) {
            depthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(depth));
            ranksDepthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranksDepth));
            ranksFeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranksFeat));
            gradDepthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradDepth));
        }
    }

    __aicore__ inline void InitBuffer() {
        if (!with_depth) {
            pipe_->InitBuffer(featGradBuf_, BUFFER_NUM * avgRankNum_ * channel_ * sizeof(float));
            featGradLocal_ = featGradBuf_.Get<float>();
        }
    }

    __aicore__ inline void ProcessSingleWithoutDepth(uint8_t ping, uint64_t taskIdx, uint32_t rankNum);

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> gradOutGm_, depthGm_, featGm_, gradDepthGm_, gradFeatGm_;
    GlobalTensor<int32_t> ranksDepthGm_, ranksFeatGm_, ranksBevGm_;

    LocalTensor<float> featGradLocal_;

    uint32_t taskStartIdx_, taskEndIdx_, totalTaskNum_;
    int32_t channel_;
    uint32_t avgRankNum_, tailRankNum_, rankBatchSize_;

    TBuf<TPosition::VECCALC> featGradBuf_;
};

template <bool with_depth> __aicore__ inline void BEVPoolV3GradKernel<with_depth>::Process() {
    uint64_t rankStart = static_cast<uint64_t>(taskStartIdx_) * avgRankNum_;
    uint64_t rankNum = static_cast<uint64_t>(taskEndIdx_ - taskStartIdx_) * avgRankNum_;
    if (taskEndIdx_ == totalTaskNum_) {
        rankNum -= avgRankNum_ - tailRankNum_;
    }
    Simt::VF_CALL<ComputeGradWithDepthSIMT>(Simt::Dim3{CHANNEL_THREADS, THREAD_NUM / CHANNEL_THREADS},
        (__gm__ float *)gradOutGm_.GetPhyAddr(), (__gm__ float *)depthGm_.GetPhyAddr(),
        (__gm__ float *)featGm_.GetPhyAddr(), (__gm__ int32_t *)ranksDepthGm_.GetPhyAddr(),
        (__gm__ int32_t *)ranksFeatGm_.GetPhyAddr(), (__gm__ int32_t *)ranksBevGm_.GetPhyAddr(),
        (__gm__ float *)gradDepthGm_.GetPhyAddr(), (__gm__ float *)gradFeatGm_.GetPhyAddr(), rankStart, rankNum,
        channel_);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(2048) inline void GatherGradWithoutDepthSIMT(__gm__ float2 *gradOutGm,
    __gm__ int32_t *ranksBevGm, __ubuf__ float2 *gradFeatUb, uint64_t rankStart, uint32_t actualRankNum,
    uint32_t channel2) {
    uint32_t xIdx = threadIdx.x;
    uint32_t yIdx = threadIdx.y;

    for (uint32_t i = yIdx; i < actualRankNum; i += blockDim.y) {
        uint64_t rankIdx = rankStart + i;
        uint64_t bevIdx = static_cast<uint64_t>(ranksBevGm[rankIdx]);

        uint64_t gradOutOffset = bevIdx * channel2 + xIdx;
        uint64_t gradFeatOffset = i * channel2 + xIdx;

        gradFeatUb[gradFeatOffset] = gradOutGm[gradOutOffset];
    }
}

template <bool with_depth>
__aicore__ inline void BEVPoolV3GradKernel<with_depth>::ProcessSingleWithoutDepth(
    uint8_t ping, uint64_t taskIdx, uint32_t actualRankNum) {
    if (actualRankNum == 0) {
        return;
    }
    uint32_t channel2 = channel_ >> 1;
    uint32_t rankThreadNum = 2048 / channel2;
    if (rankThreadNum > actualRankNum) {
        rankThreadNum = actualRankNum;
    }
    uint64_t rankStart = taskIdx * avgRankNum_;
    uint32_t ubElemOffset = static_cast<uint32_t>(ping) * avgRankNum_ * channel_;
    WaitFlag<HardEvent::MTE3_V>(ping);
    Simt::VF_CALL<GatherGradWithoutDepthSIMT>(Simt::Dim3{channel2, rankThreadNum},
        (__gm__ float2 *)gradOutGm_.GetPhyAddr(), (__gm__ int32_t *)ranksBevGm_.GetPhyAddr(),
        (__ubuf__ float2 *)featGradLocal_[ubElemOffset].GetPhyAddr(), rankStart, actualRankNum, channel2);
    SetFlag<HardEvent::V_MTE3>(ping);

    WaitFlag<HardEvent::V_MTE3>(ping);
    DataCopy(gradFeatGm_[rankStart * channel_], featGradLocal_[ubElemOffset], channel_ * actualRankNum);
    SetFlag<HardEvent::MTE3_V>(ping);
}

template <bool with_depth> __aicore__ inline void BEVPoolV3GradKernel<with_depth>::ProcessWithoutDepth() {
    uint8_t ping = 0;
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    for (uint32_t i = taskStartIdx_; i < taskEndIdx_; ++i) {
        uint32_t actualRankNum = avgRankNum_;
        if (unlikely(i == totalTaskNum_ - 1)) {
            actualRankNum = tailRankNum_;
        }
        ProcessSingleWithoutDepth(ping, i, actualRankNum);
        ping = 1 - ping;
    }

    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}

extern "C" __global__ __aicore__ void bev_pool_v3_grad(GM_ADDR gradOut, GM_ADDR depth, GM_ADDR feat, GM_ADDR ranksDepth,
    GM_ADDR ranksFeat, GM_ADDR ranksBev, GM_ADDR gradDepth, GM_ADDR gradFeat, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(bevPoolTiling, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        BEVPoolV3GradKernel<false> kernel(
            &pipe, gradOut, depth, feat, ranksDepth, ranksFeat, ranksBev, gradDepth, gradFeat, bevPoolTiling);
        kernel.ProcessWithoutDepth();
    } else if (TILING_KEY_IS(1)) {
        BEVPoolV3GradKernel<true> kernel(
            &pipe, gradOut, depth, feat, ranksDepth, ranksFeat, ranksBev, gradDepth, gradFeat, bevPoolTiling);
        kernel.Process();
    }
}
