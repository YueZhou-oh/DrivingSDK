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

from .ops.boxes_overlap_bev import boxes_overlap_bev, npu_boxes_overlap_bev
from .ops.nms3d_normal import nms3d_normal, npu_nms3d_normal
from .ops.nms3d import nms3d, npu_nms3d
from .ops.rotated_iou import npu_rotated_iou
from .ops.rotated_overlaps import npu_rotated_overlaps
from .ops.roi_align_rotated import roi_align_rotated
from .ops.box_iou import box_iou_quadri
from .ops.border_align import border_align
from .ops.roiaware_pool3d import roiaware_pool3d
from .ops.pixel_group import pixel_group

warnings.warn(
    "This package is deprecated and will be removed in future. Please use `mx_driving.api` instead.", DeprecationWarning
)
