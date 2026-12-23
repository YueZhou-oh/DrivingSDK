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

#ifndef _DYNAMIC_SCATTER_MEAN_H_
#define _DYNAMIC_SCATTER_MEAN_H_

#include "dynamic_scatter_base.h"

namespace DynamicScatter {
using namespace AscendC;

template <typename T> class DynamicScatterMean : public DynamicScatterBase<T> {
  public:
    __aicore__ inline DynamicScatterMean() {}
    __aicore__ inline void Init(GM_ADDR point_feats, GM_ADDR prefix_sum_point_per_voxel, GM_ADDR argsort_coor,
        GM_ADDR voxel_feats, DynamicScatterTilingData *tilingData, TPipe *in_pipe) {
        this->BaseInit(point_feats, prefix_sum_point_per_voxel, argsort_coor, voxel_feats, tilingData, in_pipe);
        this->pipe->InitBuffer(pointNumDupBuf, this->featsDimAligned * sizeof(T));
    }

    __aicore__ inline void Process() {
        Compute();
        this->ReleaseEvent();
    }

  private:
    __aicore__ inline void Compute() {
        LocalTensor<T> pointFeatsLocal = this->pointFeatsBuf.template Get<T>();
        LocalTensor<int32_t> prefixSumLocal = this->prefixSumBuf.template Get<int32_t>();
        LocalTensor<T> pointNumDupLocal = pointNumDupBuf.template Get<T>();
        LocalTensor<int32_t> argsortCoorLocal = this->argsortCoorBuf.template Get<int32_t>();

        for (uint32_t voxelIdx = 0; voxelIdx < this->voxelNum; voxelIdx++) {
            this->GetPointNum(voxelIdx, prefixSumLocal);
            this->alignedPointNum = AlignUp(this->pointNum, this->alignedNum);
            this->copyArgsortCoorParams.blockLen = this->alignedPointNum / this->alignedNum;

            SetFlag<HardEvent::S_V>(this->eventIdSToV);
            WaitFlag<HardEvent::S_V>(this->eventIdSToV);
            Duplicate(pointNumDupLocal, static_cast<T>(static_cast<int32_t>(this->pointNum)), this->featsDimAligned);

            SetFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
            WaitFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
            DataCopy(argsortCoorLocal, this->argsortCoorGm[this->startPoint], this->copyArgsortCoorParams);

            SetFlag<HardEvent::MTE2_S>(this->eventIdMTE2ToS);
            WaitFlag<HardEvent::MTE2_S>(this->eventIdMTE2ToS);
            for (uint32_t idx = 0; idx < this->pointNum; idx++) {
                this->pointIdx = argsortCoorLocal.GetValue(idx);
                SetFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
                WaitFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
                DataCopy(pointFeatsLocal, this->pointFeatsGm[this->pointIdx * this->featsDim], this->copyFeatParams);
                SetFlag<HardEvent::MTE2_V>(this->eventIdMTE2ToV);
                WaitFlag<HardEvent::MTE2_V>(this->eventIdMTE2ToV);
                Div(pointFeatsLocal, pointFeatsLocal, pointNumDupLocal, this->featsDimAligned);
                SetFlag<HardEvent::V_MTE3>(this->eventIdVToMTE3);
                WaitFlag<HardEvent::V_MTE3>(this->eventIdVToMTE3);
                this->CopyFeatsOut(voxelIdx, pointFeatsLocal, false);
                SetFlag<HardEvent::MTE3_MTE2>(this->eventIdMTE3ToMTE2);
                WaitFlag<HardEvent::MTE3_MTE2>(this->eventIdMTE3ToMTE2);
            }
        }
    }

  private:
    TBuf<TPosition::VECCALC> pointNumDupBuf;
};
} // namespace DynamicScatter
#endif // _DYNAMIC_SCATTER_MEAN_H_
