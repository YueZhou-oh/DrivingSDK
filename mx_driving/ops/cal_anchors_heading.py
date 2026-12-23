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

import torch

import mx_driving._C


class CalAnchorsHeading(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchors, origin_pos=None):
        if origin_pos is None:
            batch_size = anchors.shape[0]
            origin_pos = torch.zeros((batch_size, 2), dtype=torch.float32, device=anchors.device)

        if torch.numel(anchors) == 0 or torch.numel(origin_pos) == 0:
            raise Exception("Error! Input Tensor can not be a empty Tensor.\n")  # pylint: disable=broad-exception-raised

        heading = mx_driving._C.cal_anchors_heading(anchors, origin_pos)
        return heading


cal_anchors_heading = CalAnchorsHeading.apply
