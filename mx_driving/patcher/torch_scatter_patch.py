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
"""Torch scatter operations patches for NPU."""

from typing import List

from mx_driving.patcher.patch import AtomicPatch, BasePatch, Patch


class TorchScatter(Patch):
    """Torch scatter operations patch (scatter_sum, scatter_mean, scatter_max)."""

    name = "torch_scatter"
    legacy_name = "scatter"
    target_module = "torch_scatter"

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        # replacement_wrapper: convert src to float and index to int32
        def scatter_wrapper(npu_func):
            def wrapper(src, index, dim=-1, out=None, dim_size=None):
                import torch

                return npu_func(src.float(), index.to(torch.int32), out, dim, dim_size)

            return wrapper

        return [
            # Patch torch_scatter.scatter submodule
            AtomicPatch(
                "torch_scatter.scatter.scatter_sum",
                "mx_driving.scatter_add",
                replacement_wrapper=scatter_wrapper,
            ),
            AtomicPatch(
                "torch_scatter.scatter.scatter_mean",
                "mx_driving.scatter_mean",
                replacement_wrapper=scatter_wrapper,
            ),
            AtomicPatch(
                "torch_scatter.scatter.scatter_max",
                "mx_driving.scatter_max",
                replacement_wrapper=scatter_wrapper,
            ),
            # Patch torch_scatter top-level module (re-exports)
            AtomicPatch(
                "torch_scatter.scatter_sum",
                "mx_driving.scatter_add",
                replacement_wrapper=scatter_wrapper,
            ),
            AtomicPatch(
                "torch_scatter.scatter_mean",
                "mx_driving.scatter_mean",
                replacement_wrapper=scatter_wrapper,
            ),
            AtomicPatch(
                "torch_scatter.scatter_max",
                "mx_driving.scatter_max",
                replacement_wrapper=scatter_wrapper,
            ),
        ]
