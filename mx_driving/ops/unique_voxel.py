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


class UniqueVoxelFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voxels):
        num_voxels_, uni_voxels, uni_indices, argsort_indices, uni_argsort_indices = mx_driving._C.unique_voxel(voxels)
        return num_voxels_, uni_voxels, uni_indices, argsort_indices, uni_argsort_indices


unique_voxel = UniqueVoxelFunction.apply
