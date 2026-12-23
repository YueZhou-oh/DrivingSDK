# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) OpenMMLab. All rights reserved.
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
Modification by: Huawei Developers
Modification date: 2024-06-04
Modification Description:
Modification 1. Add support for Ascend NPU
"""

from torch.autograd import Function

import mx_driving._C


class AdsFurthestPointSamplingWithDistFunction(Function):
    @staticmethod
    def forward(ctx, points_dist, num_points):
        B, N = points_dist.size()[:2]
        # The kernel only decreases nearest distances with Min, so each point starts at the distance sentinel.
        nearest_temp = points_dist.new_zeros([B, N]).fill_(1e10)
        result = mx_driving._C.furthest_point_sampling_with_dist(points_dist, nearest_temp, num_points)
        return result


furthest_point_sample_with_dist = AdsFurthestPointSamplingWithDistFunction.apply
