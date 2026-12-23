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

# These imports are the public API of this legacy compatibility module.
# ruff: noqa: F401

import warnings

from .ops.npu_points_in_box import npu_points_in_box
from .ops.npu_points_in_box_all import npu_points_in_box_all
from .ops.npu_points_in_box_all import points_in_boxes_all
from .ops.roipoint_pool3d import roipoint_pool3d
from .modules.roi_point_pool_3d import RoIPointPool3d

warnings.warn(
    "This package is deprecated and will be removed in future. Please use `mx_driving.api` instead.", DeprecationWarning
)
