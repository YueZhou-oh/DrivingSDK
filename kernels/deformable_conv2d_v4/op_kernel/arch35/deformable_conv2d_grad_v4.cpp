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
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/math_functions.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr uint32_t SIMT_THREAD_NUM = 512;
constexpr uint32_t SIMT_WARP_SIZE = 32;
constexpr uint32_t SIMT_RECORD_THREADS = SIMT_THREAD_NUM / SIMT_WARP_SIZE;

template <bool softmax>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void DeformConvV4GradSimtScalar(__gm__ const float *xGm,
    __gm__ const float *offsetGm, __gm__ const float *gradYGm, __gm__ float *gradXGm, __gm__ float *gradOffsetGm,
    __gm__ const DeformableConv2dGradV4TilingData *tilingGm, uint32_t recordBase, uint32_t recordStride) {
    const uint32_t c = tilingGm->c;
    const uint32_t hIn = tilingGm->hIn;
    const uint32_t wIn = tilingGm->wIn;
    const uint32_t wOut = tilingGm->wOut;
    const uint32_t paddedOffsetDim = tilingGm->paddedOffsetDim;
    const uint32_t kH = tilingGm->kH;
    const uint32_t kW = tilingGm->kW;
    const uint32_t groupChannels = tilingGm->groupChannels;
    const uint32_t effectiveK = tilingGm->effectiveK;
    const uint32_t centerIndex = tilingGm->centerIndex;
    const int32_t halfW = tilingGm->halfW;
    const int32_t halfH = tilingGm->halfH;
    const uint32_t group = tilingGm->group;
    const uint32_t featureMapSize = tilingGm->featureMapSize;
    const uint32_t batchImageSize = tilingGm->batchImageSize;
    const uint32_t rowStride = tilingGm->rowStride;
    const uint32_t offsetValidLength = tilingGm->offsetValidLength;
    const int32_t padH = tilingGm->padH;
    const int32_t padW = tilingGm->padW;
    const int32_t strideH = tilingGm->strideH;
    const int32_t strideW = tilingGm->strideW;
    const int32_t dilationH = tilingGm->dilationH;
    const int32_t dilationW = tilingGm->dilationW;
    const float offsetScale = tilingGm->offsetScale;
    const bool removeCenter = tilingGm->removeCenter;
    const uint32_t recordCount = tilingGm->recordCount;

    const uint32_t channelLane = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t record = recordBase + static_cast<uint32_t>(threadIdx.y); record < recordCount;
         record += recordStride) {
        const uint32_t task = record / group;
        const uint32_t groupIdx = static_cast<uint32_t>(record % group);
        const uint32_t batch = task / featureMapSize;
        const uint32_t q = task % featureMapSize;
        const uint32_t hOutIdx = q / wOut;
        const uint32_t wOutIdx = q % wOut;

        const uint32_t offsetGroupBase = task * paddedOffsetDim + groupIdx * offsetValidLength;
        const uint32_t gradYBase = task * c + groupIdx * groupChannels;
        const uint32_t xBatchBase = batch * batchImageSize + groupIdx * groupChannels;
        const uint32_t maskBase = offsetGroupBase + 2U * effectiveK;
        const uint32_t gradOffsetGroupBase = offsetGroupBase;
        const uint32_t gradMaskBase = maskBase;

        float softmaxMax = 0.0f;
        float softmaxInvSum = 1.0f;
        if (softmax) {
            softmaxMax = offsetGm[maskBase];
            for (uint32_t k = 1; k < effectiveK; ++k) {
                const float mask = offsetGm[maskBase + k];
                if (mask > softmaxMax) {
                    softmaxMax = mask;
                }
            }

            float expSum = 0.0f;
            for (uint32_t k = 0; k < effectiveK; ++k) {
                const float expMask = expf(offsetGm[maskBase + k] - softmaxMax);
                expSum += expMask;
            }
            softmaxInvSum = 1.0f / expSum;
        }

        const float p0W =
            static_cast<float>(static_cast<int64_t>(halfW) - padW + static_cast<int64_t>(wOutIdx) * strideW);
        const float p0H =
            static_cast<float>(static_cast<int64_t>(halfH) - padH + static_cast<int64_t>(hOutIdx) * strideH);
        const float p0WPrime = p0W - static_cast<float>(halfW) * offsetScale;
        const float p0HPrime = p0H - static_cast<float>(halfH) * offsetScale;

        for (uint32_t k = 0; k < effectiveK; ++k) {
            uint32_t kernelIndex = k;
            if (removeCenter && kernelIndex >= centerIndex) {
                ++kernelIndex;
            }
            const uint32_t kernelW = kernelIndex / kH;
            const uint32_t kernelH = kernelIndex % kH;

            const float dx = offsetGm[offsetGroupBase + 2U * k];
            const float dy = offsetGm[offsetGroupBase + 2U * k + 1U];
            const float kernelOffsetW = static_cast<float>(static_cast<int64_t>(kernelW) * dilationW);
            const float kernelOffsetH = static_cast<float>(static_cast<int64_t>(kernelH) * dilationH);
            const float wIm = p0WPrime + (kernelOffsetW + dx) * offsetScale;
            const float hIm = p0HPrime + (kernelOffsetH + dy) * offsetScale;

            const uint32_t gradWIndex = gradOffsetGroupBase + 2U * k;
            const uint32_t gradHIndex = gradWIndex + 1U;
            if (!(hIm > -1.0f && hIm < static_cast<float>(hIn) && wIm > -1.0f && wIm < static_cast<float>(wIn))) {
                if (channelLane == 0) {
                    gradOffsetGm[gradWIndex] = 0.0f;
                    gradOffsetGm[gradHIndex] = 0.0f;
                    gradOffsetGm[gradMaskBase + k] = 0.0f;
                }
                continue;
            }

            const float hLowF = Simt::Floor(hIm);
            const float wLowF = Simt::Floor(wIm);
            const int32_t hLow = static_cast<int32_t>(hLowF);
            const int32_t wLow = static_cast<int32_t>(wLowF);
            const int32_t hHigh = hLow + 1;
            const int32_t wHigh = wLow + 1;
            const float lh = hIm - hLowF;
            const float lw = wIm - wLowF;
            const float hh = 1.0f - lh;
            const float hw = 1.0f - lw;
            const float w1 = hh * hw;
            const float w2 = hh * lw;
            const float w3 = lh * hw;
            const float w4 = lh * lw;
            const bool valid1 = hLow >= 0 && wLow >= 0;
            const bool valid2 = hLow >= 0 && wHigh < static_cast<int32_t>(wIn);
            const bool valid3 = hHigh < static_cast<int32_t>(hIn) && wLow >= 0;
            const bool valid4 = hHigh < static_cast<int32_t>(hIn) && wHigh < static_cast<int32_t>(wIn);

            float mask;
            if (softmax) {
                mask = expf(offsetGm[maskBase + k] - softmaxMax) * softmaxInvSum;
            } else {
                mask = offsetGm[maskBase + k];
            }

            float gradW = 0.0f;
            float gradH = 0.0f;
            float gradA = 0.0f;
            const uint32_t topLeft =
                xBatchBase + static_cast<uint32_t>(hLow) * wIn * c + static_cast<uint32_t>(wLow) * c;
            const uint32_t topRight = topLeft + c;
            const uint32_t bottomLeft = topLeft + rowStride;
            const uint32_t bottomRight = bottomLeft + c;

            for (uint32_t d = channelLane; d < groupChannels; d += SIMT_WARP_SIZE) {
                const float gd = gradYGm[gradYBase + d];
                const float v1 = valid1 ? xGm[topLeft + d] : 0.0f;
                const float v2 = valid2 ? xGm[topRight + d] : 0.0f;
                const float v3 = valid3 ? xGm[bottomLeft + d] : 0.0f;
                const float v4 = valid4 ? xGm[bottomRight + d] : 0.0f;

                gradW += gd * (-hh * v1 + hh * v2 - lh * v3 + lh * v4);
                gradH += gd * (-hw * v1 - lw * v2 + hw * v3 + lw * v4);
                gradA += gd * (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);

                if (valid1) {
                    (void)asc_atomic_add(gradXGm + topLeft + d, gd * mask * w1);
                }
                if (valid2) {
                    (void)asc_atomic_add(gradXGm + topRight + d, gd * mask * w2);
                }
                if (valid3) {
                    (void)asc_atomic_add(gradXGm + bottomLeft + d, gd * mask * w3);
                }
                if (valid4) {
                    (void)asc_atomic_add(gradXGm + bottomRight + d, gd * mask * w4);
                }
            }

            const float totalGradW = Simt::WarpReduceAddSync(gradW);
            const float totalGradH = Simt::WarpReduceAddSync(gradH);
            const float totalGradA = Simt::WarpReduceAddSync(gradA);
            if (channelLane == 0) {
                gradOffsetGm[gradWIndex] = offsetScale * mask * totalGradW;
                gradOffsetGm[gradHIndex] = offsetScale * mask * totalGradH;
                gradOffsetGm[gradMaskBase + k] = totalGradA;
            }
        }

        if (softmax && channelLane == 0) {
            float weightedSum = 0.0f;
            for (uint32_t k = 0; k < effectiveK; ++k) {
                const float attention = expf(offsetGm[maskBase + k] - softmaxMax) * softmaxInvSum;
                weightedSum += attention * gradOffsetGm[gradMaskBase + k];
            }
            for (uint32_t k = 0; k < effectiveK; ++k) {
                const float attention = expf(offsetGm[maskBase + k] - softmaxMax) * softmaxInvSum;
                const float gradA = gradOffsetGm[gradMaskBase + k];
                gradOffsetGm[gradMaskBase + k] = attention * gradA - attention * weightedSum;
            }
        }
    }
}

template <bool softmax>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void DeformConvV4GradSimtPair(__gm__ const float *xGm,
    __gm__ const float *offsetGm, __gm__ const float *gradYGm, __gm__ float *gradXGm, __gm__ float *gradOffsetGm,
    __gm__ const DeformableConv2dGradV4TilingData *tilingGm, uint32_t recordBase, uint32_t recordStride) {
    const uint32_t c = tilingGm->c;
    const uint32_t hIn = tilingGm->hIn;
    const uint32_t wIn = tilingGm->wIn;
    const uint32_t wOut = tilingGm->wOut;
    const uint32_t paddedOffsetDim = tilingGm->paddedOffsetDim;
    const uint32_t kH = tilingGm->kH;
    const uint32_t group = tilingGm->group;
    const uint32_t groupChannels = tilingGm->groupChannels;
    const uint32_t effectiveK = tilingGm->effectiveK;
    const uint32_t centerIndex = tilingGm->centerIndex;
    const uint32_t featureMapSize = tilingGm->featureMapSize;
    const uint32_t batchImageSize = tilingGm->batchImageSize;
    const uint32_t rowStride = tilingGm->rowStride;
    const uint32_t offsetValidLength = tilingGm->offsetValidLength;
    const int32_t halfW = tilingGm->halfW;
    const int32_t halfH = tilingGm->halfH;
    const int32_t padW = tilingGm->padW;
    const int32_t padH = tilingGm->padH;
    const int32_t strideW = tilingGm->strideW;
    const int32_t strideH = tilingGm->strideH;
    const int32_t dilationW = tilingGm->dilationW;
    const int32_t dilationH = tilingGm->dilationH;
    const float offsetScale = tilingGm->offsetScale;
    const bool removeCenter = tilingGm->removeCenter;
    const uint32_t recordCount = tilingGm->recordCount;

    const uint32_t channel = static_cast<uint32_t>(threadIdx.x) * 2U;
    const bool activeChannel = channel < groupChannels;
    __gm__ const float2 *x2Gm = reinterpret_cast<__gm__ const float2 *>(xGm);
    __gm__ const float2 *gradY2Gm = reinterpret_cast<__gm__ const float2 *>(gradYGm);
    const float2 zero = {0.0f, 0.0f};

    for (uint32_t record = recordBase + static_cast<uint32_t>(threadIdx.y); record < recordCount;
         record += recordStride) {
        const uint32_t task = record / group;
        const uint32_t groupIdx = record % group;
        const uint32_t batch = task / featureMapSize;
        const uint32_t q = task % featureMapSize;
        const uint32_t hOutIdx = q / wOut;
        const uint32_t wOutIdx = q % wOut;
        const uint32_t offsetGroupBase = task * paddedOffsetDim + groupIdx * offsetValidLength;
        const uint32_t gradYBase = task * c + groupIdx * groupChannels;
        const uint32_t xBatchBase = batch * batchImageSize + groupIdx * groupChannels;
        const uint32_t maskBase = offsetGroupBase + 2U * effectiveK;

        const float2 gd = activeChannel ? gradY2Gm[(gradYBase + channel) >> 1U] : zero;

        float softmaxMax = 0.0f;
        float softmaxInvSum = 1.0f;
        if (softmax) {
            softmaxMax = offsetGm[maskBase];
            for (uint32_t k = 1; k < effectiveK; ++k) {
                const float mask = offsetGm[maskBase + k];
                if (mask > softmaxMax) {
                    softmaxMax = mask;
                }
            }
            float expSum = 0.0f;
            for (uint32_t k = 0; k < effectiveK; ++k) {
                expSum += expf(offsetGm[maskBase + k] - softmaxMax);
            }
            softmaxInvSum = 1.0f / expSum;
        }

        const float p0W =
            static_cast<float>(static_cast<int64_t>(halfW) - padW + static_cast<int64_t>(wOutIdx) * strideW);
        const float p0H =
            static_cast<float>(static_cast<int64_t>(halfH) - padH + static_cast<int64_t>(hOutIdx) * strideH);
        const float p0WPrime = p0W - static_cast<float>(halfW) * offsetScale;
        const float p0HPrime = p0H - static_cast<float>(halfH) * offsetScale;

        for (uint32_t k = 0; k < effectiveK; ++k) {
            uint32_t kernelIndex = k;
            if (removeCenter && kernelIndex >= centerIndex) {
                ++kernelIndex;
            }
            const uint32_t kernelW = kernelIndex / kH;
            const uint32_t kernelH = kernelIndex % kH;
            const float dx = offsetGm[offsetGroupBase + 2U * k];
            const float dy = offsetGm[offsetGroupBase + 2U * k + 1U];
            const float wIm =
                p0WPrime + (static_cast<float>(static_cast<int64_t>(kernelW) * dilationW) + dx) * offsetScale;
            const float hIm =
                p0HPrime + (static_cast<float>(static_cast<int64_t>(kernelH) * dilationH) + dy) * offsetScale;

            if (!(hIm > -1.0f && hIm < static_cast<float>(hIn) && wIm > -1.0f && wIm < static_cast<float>(wIn))) {
                if (channel == 0) {
                    gradOffsetGm[offsetGroupBase + 2U * k] = 0.0f;
                    gradOffsetGm[offsetGroupBase + 2U * k + 1U] = 0.0f;
                    gradOffsetGm[maskBase + k] = 0.0f;
                }
                continue;
            }

            const float hLowF = Simt::Floor(hIm);
            const float wLowF = Simt::Floor(wIm);
            const int32_t hLow = static_cast<int32_t>(hLowF);
            const int32_t wLow = static_cast<int32_t>(wLowF);
            const int32_t hHigh = hLow + 1;
            const int32_t wHigh = wLow + 1;
            const float lh = hIm - hLowF;
            const float lw = wIm - wLowF;
            const float hh = 1.0f - lh;
            const float hw = 1.0f - lw;
            const float w1 = hh * hw;
            const float w2 = hh * lw;
            const float w3 = lh * hw;
            const float w4 = lh * lw;
            const bool valid1 = hLow >= 0 && wLow >= 0;
            const bool valid2 = hLow >= 0 && wHigh < static_cast<int32_t>(wIn);
            const bool valid3 = hHigh < static_cast<int32_t>(hIn) && wLow >= 0;
            const bool valid4 = hHigh < static_cast<int32_t>(hIn) && wHigh < static_cast<int32_t>(wIn);

            float mask;
            if (softmax) {
                mask = expf(offsetGm[maskBase + k] - softmaxMax) * softmaxInvSum;
            } else {
                mask = offsetGm[maskBase + k];
            }

            const uint32_t topLeft =
                xBatchBase + static_cast<uint32_t>(hLow) * wIn * c + static_cast<uint32_t>(wLow) * c;
            const uint32_t topRight = topLeft + c;
            const uint32_t bottomLeft = topLeft + rowStride;
            const uint32_t bottomRight = bottomLeft + c;

            const float2 v1 = activeChannel && valid1 ? x2Gm[(topLeft + channel) >> 1U] : zero;
            const float2 v2 = activeChannel && valid2 ? x2Gm[(topRight + channel) >> 1U] : zero;
            const float2 v3 = activeChannel && valid3 ? x2Gm[(bottomLeft + channel) >> 1U] : zero;
            const float2 v4 = activeChannel && valid4 ? x2Gm[(bottomRight + channel) >> 1U] : zero;

            const float gradW1 = gd.x * (-hh * v1.x + hh * v2.x - lh * v3.x + lh * v4.x);
            const float gradW2 = gd.y * (-hh * v1.y + hh * v2.y - lh * v3.y + lh * v4.y);
            const float gradH1 = gd.x * (-hw * v1.x - lw * v2.x + hw * v3.x + lw * v4.x);
            const float gradH2 = gd.y * (-hw * v1.y - lw * v2.y + hw * v3.y + lw * v4.y);
            const float gradA1 = gd.x * (w1 * v1.x + w2 * v2.x + w3 * v3.x + w4 * v4.x);
            const float gradA2 = gd.y * (w1 * v1.y + w2 * v2.y + w3 * v3.y + w4 * v4.y);
            const float gradW = gradW1 + gradW2;
            const float gradH = gradH1 + gradH2;
            const float gradA = gradA1 + gradA2;

            if (activeChannel && valid1) {
                (void)asc_atomic_add(gradXGm + topLeft + channel, gd.x * mask * w1);
                (void)asc_atomic_add(gradXGm + topLeft + channel + 1U, gd.y * mask * w1);
            }
            if (activeChannel && valid2) {
                (void)asc_atomic_add(gradXGm + topRight + channel, gd.x * mask * w2);
                (void)asc_atomic_add(gradXGm + topRight + channel + 1U, gd.y * mask * w2);
            }
            if (activeChannel && valid3) {
                (void)asc_atomic_add(gradXGm + bottomLeft + channel, gd.x * mask * w3);
                (void)asc_atomic_add(gradXGm + bottomLeft + channel + 1U, gd.y * mask * w3);
            }
            if (activeChannel && valid4) {
                (void)asc_atomic_add(gradXGm + bottomRight + channel, gd.x * mask * w4);
                (void)asc_atomic_add(gradXGm + bottomRight + channel + 1U, gd.y * mask * w4);
            }

            const float totalGradW = Simt::WarpReduceAddSync(gradW);
            const float totalGradH = Simt::WarpReduceAddSync(gradH);
            const float totalGradA = Simt::WarpReduceAddSync(gradA);
            if (channel == 0) {
                gradOffsetGm[offsetGroupBase + 2U * k] = offsetScale * mask * totalGradW;
                gradOffsetGm[offsetGroupBase + 2U * k + 1U] = offsetScale * mask * totalGradH;
                gradOffsetGm[maskBase + k] = totalGradA;
            }
        }

        if (softmax && channel == 0) {
            float weightedSum = 0.0f;
            for (uint32_t k = 0; k < effectiveK; ++k) {
                const float attention = expf(offsetGm[maskBase + k] - softmaxMax) * softmaxInvSum;
                weightedSum += attention * gradOffsetGm[maskBase + k];
            }
            for (uint32_t k = 0; k < effectiveK; ++k) {
                const float attention = expf(offsetGm[maskBase + k] - softmaxMax) * softmaxInvSum;
                const float gradA = gradOffsetGm[maskBase + k];
                gradOffsetGm[maskBase + k] = attention * gradA - attention * weightedSum;
            }
        }
    }
}

template <bool softmax, bool usePair> class DeformableConv2dGradV4Kernel {
  public:
    __aicore__ inline DeformableConv2dGradV4Kernel() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR offset, GM_ADDR gradY, GM_ADDR gradX, GM_ADDR gradOffset, GM_ADDR tiling) {
        InitGM(x, offset, gradY, gradX, gradOffset);
        InitTiling(tiling);
    }

    __aicore__ inline void Process() {
        if (usePair) {
            Simt::VF_CALL<DeformConvV4GradSimtPair<softmax>>(Simt::Dim3{SIMT_WARP_SIZE, SIMT_RECORD_THREADS}, xPtr_,
                offsetPtr_, gradYPtr_, gradXPtr_, gradOffsetPtr_, tilingPtr_,
                static_cast<uint32_t>(GetBlockIdx()) * SIMT_RECORD_THREADS,
                static_cast<uint32_t>(GetBlockNum()) * SIMT_RECORD_THREADS);
        } else {
            Simt::VF_CALL<DeformConvV4GradSimtScalar<softmax>>(Simt::Dim3{SIMT_WARP_SIZE, SIMT_RECORD_THREADS}, xPtr_,
                offsetPtr_, gradYPtr_, gradXPtr_, gradOffsetPtr_, tilingPtr_,
                static_cast<uint32_t>(GetBlockIdx()) * SIMT_RECORD_THREADS,
                static_cast<uint32_t>(GetBlockNum()) * SIMT_RECORD_THREADS);
        }
        PipeBarrier<PIPE_ALL>();
    }

  protected:
    __gm__ float *xPtr_;
    __gm__ float *offsetPtr_;
    __gm__ float *gradYPtr_;
    __gm__ float *gradXPtr_;
    __gm__ float *gradOffsetPtr_;
    __gm__ const DeformableConv2dGradV4TilingData *tilingPtr_;

  private:
    __aicore__ inline void InitTiling(GM_ADDR tiling) {
        tilingPtr_ = reinterpret_cast<__gm__ const DeformableConv2dGradV4TilingData *>(tiling);
    }

    __aicore__ inline void InitGM(GM_ADDR x, GM_ADDR offset, GM_ADDR gradY, GM_ADDR gradX, GM_ADDR gradOffset) {
        xPtr_ = reinterpret_cast<__gm__ float *>(x);
        offsetPtr_ = reinterpret_cast<__gm__ float *>(offset);
        gradYPtr_ = reinterpret_cast<__gm__ float *>(gradY);
        gradXPtr_ = reinterpret_cast<__gm__ float *>(gradX);
        gradOffsetPtr_ = reinterpret_cast<__gm__ float *>(gradOffset);
    }
};
}

extern "C" __global__ __aicore__ void deformable_conv2d_grad_v4(
    GM_ADDR x, GM_ADDR offset, GM_ADDR gradY, GM_ADDR gradX, GM_ADDR gradOffset, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    const bool usePair = tilingData.groupChannels == SIMT_WARP_SIZE * 2U;

    if (TILING_KEY_IS(0) && usePair) {
        DeformableConv2dGradV4Kernel<false, true> op;
        op.Init(x, offset, gradY, gradX, gradOffset, tiling);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        DeformableConv2dGradV4Kernel<false, false> op;
        op.Init(x, offset, gradY, gradX, gradOffset, tiling);
        op.Process();
    } else if (TILING_KEY_IS(1) && usePair) {
        DeformableConv2dGradV4Kernel<true, true> op;
        op.Init(x, offset, gradY, gradX, gradOffset, tiling);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        DeformableConv2dGradV4Kernel<true, false> op;
        op.Init(x, offset, gradY, gradX, gradOffset, tiling);
        op.Process();
    }
}
