# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
"""

import torch


def npu_batch_matmul(projection_mat, pts_extend):
    pts_extend = pts_extend.transpose(-1, -2).contiguous()
    broadcast_shape = [max(a, b) for a, b in zip(projection_mat.shape, pts_extend.shape)]
    projection_mat = projection_mat.expand(broadcast_shape).contiguous()
    pts_extend = pts_extend.expand(broadcast_shape).contiguous()
    dtpye = projection_mat.dtype
    if dtpye == torch.float16:
        result = torch.mul(projection_mat.float(), pts_extend.float())
        result = result.sum(dim=-1, keepdim=True)
        return result.to(dtpye)
    else:
        result = torch.mul(projection_mat, pts_extend)
        result = result.sum(dim=-1, keepdim=True)
        return result
