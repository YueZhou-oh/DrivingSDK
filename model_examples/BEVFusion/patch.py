# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Copyright (c) OpenMMLab. All rights reserved.
# Copyright (c) 2020 Bias Variance Labs. All rights reserved.
# Copyright (c) 2026 Jiefeng Chen. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
# gaussian_radius is adapted from MMDetection3D v1.2.0 under Apache-2.0.
# See Third_Party_Open_Source_Software_Notice for attribution and license text.
"""Runtime adaptations for the MMEngine-based BEVFusion example.

Imported by the tools entry points patched in bevfusion(.a5).patch before
mmdet3d is imported; project model changes stay in those git patches.
"""

import math
import os

import torch
from torch_npu.contrib import transfer_to_npu  # noqa: F401

import mx_driving
from mx_driving.patcher import (
    AtomicPatch,
    Patch,
    SparseConv3D,
    default_patcher,
)


class MMCVCompatibility(Patch):
    """Satisfy mmdet3d v1.2.0's import-time MMCV version constraint."""

    name = "bevfusion_mmcv_compatibility"
    apply_before_collect = True

    @classmethod
    def patches(cls, options=None):
        return [AtomicPatch("mmcv.__version__", target_wrapper=lambda original: "2.0.1")]


class BEVFusionSparseBootstrap(SparseConv3D):
    # SparseBasicBlock inherits SparseModule while mmdet3d is being imported.
    # Install the SDK types before collecting patches that import mmdet3d.
    name = "bevfusion_sparse_bootstrap"
    apply_before_collect = True


def gaussian_radius(det_size, min_overlap=0.5):
    """Get radius of gaussian."""
    height, width = det_size

    a1 = 1
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(b1**2 - 4 * a1 * c1)
    r1 = (b1 + sq1) / 2

    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = math.sqrt(b2**2 - 4 * a2 * c2)
    r2 = (b2 + sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = math.sqrt(b3**2 - 4 * a3 * c3)
    r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)


class BEVFusionThirdParty(Patch):
    """Replace third-party operators and every alias that binds them."""

    name = "bevfusion_third_party"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "mmcv.ops.focal_loss.sigmoid_focal_loss",
                mx_driving.sigmoid_focal_loss,
                aliases=[
                    "mmcv.ops.sigmoid_focal_loss",
                    "mmdet.models.losses.focal_loss._sigmoid_focal_loss",
                ],
            ),
            AtomicPatch(
                "mmcv.ops.box_iou_rotated",
                mx_driving.box_iou_rotated,
                aliases=["mmdet3d.structures.bbox_3d.base_box3d.box_iou_rotated"],
            ),
            AtomicPatch(
                "mmcv.ops.points_in_boxes_all",
                mx_driving.points_in_boxes_all,
                aliases=["mmdet3d.structures.bbox_3d.base_box3d.points_in_boxes_all"],
            ),
            AtomicPatch(
                "mmdet3d.models.utils.gaussian.gaussian_radius",
                gaussian_radius,
                aliases=[
                    "mmdet3d.models.utils.gaussian_radius",
                    "mmdet3d.models.gaussian_radius",
                    "mmdet3d.models.dense_heads.centerpoint_head.gaussian_radius",
                ],
            ),
        ]


class BEVFusionBatchNorm(Patch):
    """2D-input batch_norm workaround for amp runs on A2 (BATCH_NORM_PATCH=1)."""

    name = "bevfusion_batch_norm"

    @staticmethod
    def _create_wrapper(original_fn):
        # pylint: disable=redefined-builtin,too-many-arguments
        def wrapper(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
            cudnn_enabled,
        ):
            if input.dim() == 2:
                input_dtype = input.dtype
                transformed_input = input.unsqueeze(0).transpose(1, 2).unsqueeze(2)

                if input_dtype != torch.float32:
                    transformed_input = transformed_input.float()
                    output = original_fn(
                        transformed_input,
                        weight,
                        bias,
                        running_mean,
                        running_var,
                        training,
                        momentum,
                        eps,
                        cudnn_enabled,
                    )
                    output = output.squeeze(2).transpose(1, 2).squeeze(0).to(input_dtype)
                else:
                    output = original_fn(
                        transformed_input,
                        weight,
                        bias,
                        running_mean,
                        running_var,
                        training,
                        momentum,
                        eps,
                        cudnn_enabled,
                    )
                    output = output.squeeze(2).transpose(1, 2).squeeze(0)

                return output

            return original_fn(
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
                cudnn_enabled,
            )

        return wrapper

    @classmethod
    def patches(cls, options=None):
        return [AtomicPatch("torch.batch_norm", target_wrapper=cls._create_wrapper)]


def _device_is_a2() -> bool:
    """Whether the current NPU belongs to the A2 (Ascend 910) family."""
    import torch_npu

    return "910" in torch_npu.npu.get_device_name(0)


def transfer_to_bevfusion():
    """Apply adaptations once; performance mode retains the 1000-step brake."""
    model_patcher = default_patcher.add(MMCVCompatibility, BEVFusionSparseBootstrap, BEVFusionThirdParty)
    # Only A2 (910 family) hardware needs the 2D-input batch_norm workaround;
    # A5 (950) stays free of it so device-specific patches stay decoupled.
    if os.environ.get("BATCH_NORM_PATCH", "0") == "1" and _device_is_a2():
        model_patcher = model_patcher.add(BEVFusionBatchNorm)
    if os.environ.get("PERFORMANCE_MODE", "0") == "1":
        model_patcher.brake_at(int(os.environ.get("BEVFUSION_BRAKE_AT", "1000")))
    return model_patcher.apply(allow_internal_format=True)


patcher = transfer_to_bevfusion()
