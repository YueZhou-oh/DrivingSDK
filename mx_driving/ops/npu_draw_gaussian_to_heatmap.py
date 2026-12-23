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
Modification date: 2025-03-04
Modification Description:
Modification 1. Add support for Ascend NPU
"""

from torch.autograd import Function

import mx_driving._C


class DrawGaussianToHeatmapFunction(Function):
    @staticmethod
    def forward(ctx, mask, cur_class_id, center_int, radius, feature_map_size_x, feature_map_size_y, num_classes):
        heatmap = mx_driving._C.npu_draw_gaussian_to_heatmap(
            mask, cur_class_id, center_int, radius, feature_map_size_x, feature_map_size_y, num_classes
        )
        return heatmap


npu_draw_gaussian_to_heatmap = DrawGaussianToHeatmapFunction.apply
