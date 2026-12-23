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

from torch.autograd import Function

import mx_driving._C


class ScatterMeanFunction(Function):
    @staticmethod
    # pylint: disable=too-many-arguments
    def forward(ctx, src, index, out=None, dim=0, dim_size=None):
        func = mx_driving._C.npu_scatter_mean
        res, count = func(src, index, out, dim, dim_size)
        ctx.dim = dim
        ctx.save_for_backward(index, count)
        return res

    @staticmethod
    def backward(ctx, grad_out):
        dim = ctx.dim
        index, count = ctx.saved_tensors
        result = mx_driving._C.npu_scatter_mean_grad(grad_out, index, count, dim)
        return result, None, None, None, None


scatter_mean = ScatterMeanFunction.apply
