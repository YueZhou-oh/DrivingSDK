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

#ifndef _DYNAMIC_SCATTER_GRAD_MEAN_H_
#define _DYNAMIC_SCATTER_GRAD_MEAN_H_

#include "dynamic_scatter_grad_base.h"

namespace DynamicScatterGrad {
using namespace AscendC;

template <typename T> class DynamicScatterGradMean : public DynamicScatterGradBase<T> {
  public:
    __aicore__ inline DynamicScatterGradMean() {}
    __aicore__ inline void Init(GM_ADDR grad_voxel_feats, GM_ADDR prefix_sum_point_per_voxel, GM_ADDR argsort_coor,
        GM_ADDR grad_point_feats, DynamicScatterGradTilingData *tilingData, TPipe *in_pipe) {
        this->BaseInit(
            grad_voxel_feats, prefix_sum_point_per_voxel, argsort_coor, grad_point_feats, tilingData, in_pipe);
        this->pipe->InitBuffer(pointNumDupBuf, this->featDimAligned * sizeof(T));
        this->pipe->InitBuffer(pointGradBuf, this->featDimAligned * sizeof(T));
    }

    __aicore__ inline void Process() {
        Compute();
        this->ReleaseEvent();
    }

  private:
    __aicore__ inline void Compute() {
        LocalTensor<T> pointGradLocal = pointGradBuf.template Get<T>();
        LocalTensor<T> pointNumDupLocal = pointNumDupBuf.template Get<T>();
        LocalTensor<T> voxelGradLocal = this->voxelGradBuf.template Get<T>();
        LocalTensor<int32_t> prefixSumLocal = this->prefixSumBuf.template Get<int32_t>();
        LocalTensor<int32_t> argsortCoorLocal = this->argsortCoorBuf.template Get<int32_t>();

        for (uint32_t voxel_idx = 0; voxel_idx < this->voxelNum; voxel_idx++) {
            DataCopy(voxelGradLocal, this->voxelGradGm[voxel_idx * this->featDim], this->copyFeatParams);
            this->GetPointNum(voxel_idx, prefixSumLocal);
            uint32_t aligned_point_num = AlignUp(this->pointNum, this->alignedNum);
            this->copyArgsortCoorParams.blockLen = aligned_point_num / this->alignedNum;

            SetFlag<HardEvent::S_V>(this->eventIdSToV);
            WaitFlag<HardEvent::S_V>(this->eventIdSToV);
            Duplicate(pointNumDupLocal, static_cast<T>(static_cast<int32_t>(this->pointNum)), this->featDimAligned);
            Div(pointGradLocal, voxelGradLocal, pointNumDupLocal, this->featDimAligned);
            SetFlag<HardEvent::V_MTE3>(0);

            SetFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
            WaitFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
            DataCopy(argsortCoorLocal, this->argsortCoorGm[this->startPoint], this->copyArgsortCoorParams);

            SetFlag<HardEvent::MTE2_S>(this->eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(this->eventIdMte2ToS);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (uint32_t idx = 0; idx < this->pointNum; idx++) {
                this->point_idx = argsortCoorLocal.GetValue(idx);
                this->CopyPointGradOut(pointGradLocal);
            }
            SetFlag<HardEvent::MTE3_MTE2>(this->eventIdMTE3ToMTE2);
            WaitFlag<HardEvent::MTE3_MTE2>(this->eventIdMTE3ToMTE2);
        }
    }

  private:
    TBuf<TPosition::VECCALC> pointNumDupBuf, pointGradBuf;
};
} // namespace DynamicScatterGrad
#endif // _DYNAMIC_SCATTER_GRAD_MEAN_H_
