# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Copyright (c) OpenMMLab. All rights reserved.
"""A5-only runtime functions; shared Sparse4D functions live in model_patch."""
# pylint: disable=redefined-builtin

from itertools import chain
from types import ModuleType
from typing import Any, Optional, Union

import torch
from torch.autograd.function import once_differentiable


def data_parallel(_target: ModuleType, _options: dict):
    """Use the A5-compatible DataParallel forward implementation."""

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        with torch.autograd.profiler.record_function("DataParallel.forward"):
            if not self.device_ids:
                return self.module(*inputs, **kwargs)

            for tensor in chain(self.module.parameters(), self.module.buffers()):
                if tensor.device != self.src_device_obj:
                    raise RuntimeError(
                        "module must have its parameters and buffers "
                        f"on device {self.src_device_obj} (device_ids[0]) but found one of "
                        f"them on device: {tensor.device}"
                    )

            inputs, module_kwargs = self.scatter(inputs, kwargs, self.device_ids)
            if not inputs and not module_kwargs:
                inputs = ((),)
                module_kwargs = ({},)

            if len(self.device_ids) == 1:
                return self.module(*inputs[0], **module_kwargs[0])
            replicas = self.replicate(self.module, self.device_ids[: len(inputs)])
            outputs = self.parallel_apply(replicas, inputs, module_kwargs)
            return self.gather(outputs, self.output_device)

    return {"DataParallel.forward": forward}


def focal_loss(_target: ModuleType, _options: dict):
    """Use the A5 fused focal-loss implementation."""
    import mx_driving._C

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        target: Union[torch.LongTensor, torch.cuda.LongTensor],
        gamma: float = 2.0,
        alpha: float = 0.25,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        assert target.dtype == torch.long
        assert input.dim() == 2
        assert target.dim() == 1
        assert input.size(0) == target.size(0)
        if weight is None:
            weight = input.new_empty(0)
        else:
            assert weight.dim() == 1
            assert input.size(1) == weight.size(0)
        ctx.reduction_dict = {"none": 0, "mean": 1, "sum": 2}
        assert reduction in ctx.reduction_dict
        ctx.gamma = float(gamma)
        ctx.alpha = float(alpha)
        ctx.reduction = ctx.reduction_dict[reduction]

        output = input.new_zeros(input.size())
        mx_driving._C.sigmoid_focal_loss(input, target, weight, output, ctx.gamma, ctx.alpha)
        if ctx.reduction == ctx.reduction_dict["mean"]:
            output = output.sum() / input.size(0)
        elif ctx.reduction == ctx.reduction_dict["sum"]:
            output = output.sum()
        ctx.save_for_backward(input, target, weight)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        input, target, weight = ctx.saved_tensors
        grad_input = input.new_zeros(input.size())
        mx_driving._C.sigmoid_focal_loss_backward(input, target, weight, grad_input, ctx.gamma, ctx.alpha)
        grad_input *= grad_output
        if ctx.reduction == ctx.reduction_dict["mean"]:
            grad_input /= input.size(0)
        return grad_input, None, None, None, None, None

    return {
        "SigmoidFocalLossFunction.forward": forward,
        "SigmoidFocalLossFunction.backward": backward,
    }
