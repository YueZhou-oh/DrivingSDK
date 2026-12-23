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
    }

    __aicore__ inline void Process() {
        Compute();
        this->ReleaseEvent();
    }

  private:
    __aicore__ inline void Compute() {
        for (uint32_t voxelIdx = 0; voxelIdx < this->voxelNum; voxelIdx++) {
            uint32_t startPoint, pointNum;
            this->GetPointNum(voxelIdx, startPoint, pointNum);
            bool isFirst = true;
            uint32_t idx = 0;
            while (idx < pointNum) {
                LocalTensor<T> pointFeatsLocal = this->pointFeatsBuf.template AllocTensor<T>();
                uint32_t ubIdx = 0;
                while (ubIdx < this->availablePointNum && idx < pointNum) {
                    this->pointIdx = this->argsortCoorGm[startPoint].GetValue(idx);
                    DataCopy(pointFeatsLocal[ubIdx * this->featsDimAligned],
                        this->pointFeatsGm[this->pointIdx * this->featsDim], this->copyFeatParams);
                    ubIdx++;
                    idx++;
                }
                this->pointFeatsBuf.EnQue(pointFeatsLocal);
                this->pointFeatsBuf.DeQue();
                pipe_barrier(PIPE_ALL);

                BinaryReducesSum<T>(pointFeatsLocal, ubIdx, this->featsDimAligned);
                Muls<T>(pointFeatsLocal, pointFeatsLocal,
                    static_cast<T>(1) / static_cast<T>(static_cast<int32_t>(pointNum)), this->featsDimAligned);
                this->pointFeatsBuf.EnQue(pointFeatsLocal);
                this->pointFeatsBuf.DeQue();
                if (isFirst) {
                    this->CopyFeatsOut(voxelIdx, pointFeatsLocal, AtomicOp::NONE);
                    isFirst = false;
                } else {
                    this->CopyFeatsOut(voxelIdx, pointFeatsLocal, AtomicOp::ADD);
                }
                this->pointFeatsBuf.FreeTensor(pointFeatsLocal);
            }
        }
    }

  private:
    TBuf<TPosition::VECCALC> pointNumDupBuf;
};
} // namespace DynamicScatter
#endif // _DYNAMIC_SCATTER_MEAN_H_
