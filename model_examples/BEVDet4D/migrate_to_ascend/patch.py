# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Copyright (c) OpenMMLab. All rights reserved.
"""BEVDet4D runtime patches for NPU execution."""
# pylint: disable=bad-staticmethod-argument

from __future__ import annotations

import os
from typing import List

import numpy as np
import torch

from mx_driving.patcher import (
    AtomicPatch,
    BatchMatmul,
    Patch,
    Patcher,
    ResNetFP16,
    ResNetMaxPool,
    TensorIndex,
)


def _split_disabled_patches(values) -> set[str]:
    """Read comma/space separated patch names used by the model entrypoint."""
    names = set()
    for value in values or ():
        names.update(item for item in str(value).replace(",", " ").split() if item)
    return names


def _bev_pool_v2_compat(
    depth,
    feat,
    ranks_depth,
    ranks_feat,
    ranks_bev,
    bev_feat_shape,
    *_unused,
):
    """Keep import-time compatibility while dispatching to BEVPoolV3."""
    from mx_driving.point import bev_pool_v3

    return bev_pool_v3(
        depth,
        feat,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        bev_feat_shape,
    )


class _TRTBEVPoolV2Compat:
    """Compatibility object for the unused BEVDetTRT definition."""

    apply = staticmethod(_bev_pool_v2_compat)


class BEVDetConfigPatch(Patch):
    """Apply BEVDet4D settings after ``Config.fromfile``."""

    name = "bevdet4d_config"

    @staticmethod
    def _wrap_fromfile(original):
        def fromfile(filename, *args, **kwargs):
            cfg = original(filename, *args, **kwargs)
            cfg.device = "npu"

            if hasattr(cfg, "dist_params"):
                cfg.dist_params["backend"] = "hccl"
            else:
                cfg.dist_params = dict(backend="hccl")

            if os.path.basename(str(filename)) == "bevdet-stbase-4d-stereo-512x1408-cbgs.py":
                batch_size = int(os.environ.get("BEVDET4D_BATCH_SIZE", "8"))
                cfg.data.samples_per_gpu = batch_size
                cfg.log_config = dict(
                    interval=int(os.environ.get("BEVDET4D_LOG_INTERVAL", "1")),
                    hooks=[
                        dict(type="TextLoggerHook"),
                        dict(type="TensorboardLoggerHook"),
                    ],
                )
                cfg.log_level = "INFO"
            return cfg

        return fromfile

    @classmethod
    def patches(cls, options=None) -> List[AtomicPatch]:
        return [AtomicPatch("mmcv.Config.fromfile", target_wrapper=cls._wrap_fromfile)]


class BEVDetDataPatch(Patch):
    """Adapt the BEVDet4D data pipeline for NPU execution."""

    name = "bevdet4d_data"

    @staticmethod
    def _load_annotations(self, results):
        from mmdet3d.core.bbox import LiDARInstance3DBoxes

        gt_boxes, gt_labels = results["ann_infos"]
        gt_boxes = torch.as_tensor(np.asarray(gt_boxes), dtype=torch.float32)
        gt_labels = torch.as_tensor(np.asarray(gt_labels))
        if len(gt_boxes) == 0:
            gt_boxes = torch.zeros(0, 9)
        results["gt_bboxes_3d"] = LiDARInstance3DBoxes(
            gt_boxes,
            box_dim=gt_boxes.shape[-1],
            origin=(0.5, 0.5, 0.5),
        )
        results["gt_labels_3d"] = gt_labels
        return results

    @staticmethod
    def _object_range_filter(self, input_dict):
        from mmdet3d.core.bbox import (
            CameraInstance3DBoxes,
            DepthInstance3DBoxes,
            LiDARInstance3DBoxes,
        )

        boxes = input_dict["gt_bboxes_3d"]
        if isinstance(boxes, (LiDARInstance3DBoxes, DepthInstance3DBoxes)):
            bev_range = self.pcd_range[[0, 1, 3, 4]]
        elif isinstance(boxes, CameraInstance3DBoxes):
            bev_range = self.pcd_range[[0, 2, 3, 5]]
        else:
            raise TypeError(f"Unsupported box type: {type(boxes)!r}")

        labels = input_dict["gt_labels_3d"]
        mask = boxes.in_range_bev(bev_range)
        cpu_mask = mask.detach().cpu().numpy().astype(np.bool_)

        if "gt_bboxes_ignore" in input_dict:
            input_dict["gt_bboxes_ignore"] = input_dict["gt_bboxes_ignore"][cpu_mask]
        boxes = boxes[mask]
        labels = labels[cpu_mask]
        boxes.limit_yaw(offset=0.5, period=2 * np.pi)
        input_dict["gt_bboxes_3d"] = boxes
        input_dict["gt_labels_3d"] = labels
        return input_dict

    @staticmethod
    def _bev_transform(self, gt_boxes, rotate_angle, scale_ratio, flip_dx, flip_dy, tran_bda):
        """Build augmentation matrices without nesting scalar tensors."""
        angle = torch.as_tensor(
            rotate_angle / 180 * np.pi,
            dtype=gt_boxes.dtype,
            device=gt_boxes.device,
        )
        sine, cosine = torch.sin(angle), torch.cos(angle)
        zero = torch.zeros((), dtype=gt_boxes.dtype, device=gt_boxes.device)
        one = torch.ones((), dtype=gt_boxes.dtype, device=gt_boxes.device)
        rotation = torch.stack(
            (
                torch.stack((cosine, -sine, zero)),
                torch.stack((sine, cosine, zero)),
                torch.stack((zero, zero, one)),
            )
        )
        scale = torch.as_tensor(scale_ratio, dtype=gt_boxes.dtype, device=gt_boxes.device)
        scale_matrix = torch.eye(3, dtype=gt_boxes.dtype, device=gt_boxes.device) * scale
        flip_matrix = torch.eye(3, dtype=gt_boxes.dtype, device=gt_boxes.device)
        if flip_dx:
            flip_matrix[0, 0] = -1
        if flip_dy:
            flip_matrix[1, 1] = -1
        rotation = flip_matrix @ (scale_matrix @ rotation)

        if gt_boxes.shape[0] > 0:
            gt_boxes[:, :3] = (rotation @ gt_boxes[:, :3].unsqueeze(-1)).squeeze(-1)
            gt_boxes[:, 3:6] *= scale
            gt_boxes[:, 6] += angle
            if flip_dx:
                gt_boxes[:, 6] = torch.pi - gt_boxes[:, 6]
            if flip_dy:
                gt_boxes[:, 6] = -gt_boxes[:, 6]
            gt_boxes[:, 7:] = (rotation[:2, :2] @ gt_boxes[:, 7:].unsqueeze(-1)).squeeze(-1)
            translation = torch.as_tensor(
                tran_bda,
                dtype=gt_boxes.dtype,
                device=gt_boxes.device,
            ).reshape(-1)
            gt_boxes[:, :3] += translation
        return gt_boxes, rotation

    @classmethod
    def patches(cls, options=None) -> List[AtomicPatch]:
        return [
            AtomicPatch(
                "mmdet3d.datasets.pipelines.loading.LoadAnnotations.__call__",
                cls._load_annotations,
            ),
            AtomicPatch(
                "mmdet3d.datasets.pipelines.transforms_3d.ObjectRangeFilter.__call__",
                cls._object_range_filter,
            ),
            AtomicPatch(
                "mmdet3d.datasets.pipelines.loading.BEVAug.bev_transform",
                cls._bev_transform,
            ),
        ]


class BEVDetParallelPatch(Patch):
    """Use the NPU mmcv parallel wrappers without editing model entry files."""

    name = "bevdet4d_parallel"

    @staticmethod
    def _data_parallel(module, *args, **kwargs):
        from mmcv.device.npu import NPUDataParallel

        return NPUDataParallel(module.npu(), *args, **kwargs)

    @classmethod
    def patches(cls, options=None) -> List[AtomicPatch]:
        return [
            AtomicPatch("mmcv.parallel.MMDataParallel", cls._data_parallel),
            AtomicPatch(
                "mmcv.parallel.MMDistributedDataParallel",
                "mmcv.device.npu.NPUDistributedDataParallel",
            ),
            # mmdet3d.apis.train imports these classes into local aliases.
            # Patching only mmcv.parallel is too late for those references.
            AtomicPatch(
                "mmdet3d.apis.train.MMDataParallel",
                "mmcv.device.npu.NPUDataParallel",
            ),
            AtomicPatch(
                "mmdet3d.apis.train.MMDistributedDataParallel",
                "mmcv.device.npu.NPUDistributedDataParallel",
            ),
        ]


class BEVDetViewTransformerPatch(Patch):
    """BEVPoolV3 and BEVDet4D geometry patches."""

    name = "bevdet4d_view_transformer"

    @staticmethod
    def _get_lidar_coor(self, sensor2ego, ego2global, cam2imgs, post_rots, post_trans, bda):
        del ego2global
        batch, cameras, _, _ = sensor2ego.shape
        points = self.frustum.to(sensor2ego) - post_trans.view(batch, cameras, 1, 1, 1, 3)
        _, _, depth, height, width, _ = points.shape
        points = points.view(batch, cameras, depth * height * width, 3, 1)
        points = torch.inverse(post_rots).view(batch, cameras, 1, 3, 3).matmul(points)
        points = torch.cat(
            (points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]),
            3,
        )
        combine = sensor2ego[:, :, :3, :3].matmul(torch.inverse(cam2imgs))
        points = combine.view(batch, cameras, 1, 3, 3).matmul(points).squeeze(-1)
        points += sensor2ego[:, :, :3, 3].view(batch, cameras, 1, 3)
        points = bda[:, :3, :3].view(batch, 1, 1, 3, 3).matmul(points.unsqueeze(-1)).squeeze(-1)
        points += bda[:, :3, 3].view(batch, 1, 1, 3)
        return points.view(batch, cameras, depth, height, width, 3)

    @staticmethod
    def _init_acceleration_v2(self, coor):
        ranks_bev, ranks_depth, ranks_feat = self.voxel_pooling_prepare_v2(coor)
        self.ranks_bev = ranks_bev.int().contiguous()
        self.ranks_feat = ranks_feat.int().contiguous()
        self.ranks_depth = ranks_depth.int().contiguous()

    @staticmethod
    def _voxel_pooling_v2(self, coor, depth, feat):
        from mx_driving.point import bev_pool_v3

        ranks_bev, ranks_depth, ranks_feat = self.voxel_pooling_prepare_v2(coor)
        if ranks_feat is None:
            print("warning ---> no points within the predefined bev receptive field")
            dummy = torch.zeros(
                size=[
                    feat.shape[0],
                    feat.shape[2],
                    int(self.grid_size[2]),
                    int(self.grid_size[0]),
                    int(self.grid_size[1]),
                ]
            ).to(feat)
            return torch.cat(dummy.unbind(dim=2), 1)

        feat = feat.permute(0, 1, 3, 4, 2)
        bev_feat_shape = (
            depth.shape[0],
            int(self.grid_size[2]),
            int(self.grid_size[1]),
            int(self.grid_size[0]),
            feat.shape[-1],
        )
        bev_feat = bev_pool_v3(
            depth,
            feat,
            ranks_depth,
            ranks_feat,
            ranks_bev,
            bev_feat_shape,
        )
        if self.collapse_z:
            bev_feat = torch.cat(bev_feat.unbind(dim=2), 1)
        return bev_feat

    @staticmethod
    def _voxel_pooling_prepare_v2(self, coor):
        batch, cameras, depth, height, width, _ = coor.shape
        num_points = batch * cameras * depth * height * width
        ranks_depth = torch.arange(num_points, dtype=torch.int, device=coor.device)
        ranks_feat = torch.arange(num_points // depth, dtype=torch.int, device=coor.device)
        ranks_feat = ranks_feat.reshape(batch, cameras, 1, height, width)
        ranks_feat = ranks_feat.expand(batch, cameras, depth, height, width).flatten()

        coor = (coor - self.grid_lower_bound.to(coor)) / self.grid_interval.to(coor)
        coor = coor.long().view(num_points, 3)
        batch_idx = (
            torch.arange(batch, device=coor.device)
            .reshape(batch, 1)
            .expand(batch, num_points // batch)
            .reshape(num_points, 1)
            .to(coor)
        )
        coor = torch.cat((coor, batch_idx), 1)
        kept = (
            (coor[:, 0] >= 0)
            & (coor[:, 0] < self.grid_size[0])
            & (coor[:, 1] >= 0)
            & (coor[:, 1] < self.grid_size[1])
            & (coor[:, 2] >= 0)
            & (coor[:, 2] < self.grid_size[2])
        )
        # Avoid ``torch.any(kept)`` here: reducing a device tensor causes an
        # NPU synchronization on every view-transform call.  Filtering first
        # preserves the empty-region behavior without a device-side scalar
        # reduction; the resulting leading dimension is host-visible metadata.
        coor = coor[kept]
        ranks_depth = ranks_depth[kept]
        ranks_feat = ranks_feat[kept]
        if coor.shape[0] == 0:
            return None, None, None
        ranks_bev = coor[:, 3] * (self.grid_size[2] * self.grid_size[1] * self.grid_size[0])
        ranks_bev += coor[:, 2] * (self.grid_size[1] * self.grid_size[0])
        ranks_bev += coor[:, 1] * self.grid_size[0] + coor[:, 0]
        return (
            ranks_bev.int().contiguous(),
            ranks_depth.int().contiguous(),
            ranks_feat.int().contiguous(),
        )

    @staticmethod
    def _view_transform_core(self, input_data, depth, tran_feat):
        from mx_driving.point import bev_pool_v3

        batch, cameras, _, height, width = input_data[0].shape
        if self.accelerate:
            feat = tran_feat.view(batch, cameras, self.out_channels, height, width)
            feat = feat.permute(0, 1, 3, 4, 2)
            depth = depth.view(batch, cameras, self.D, height, width)
            bev_feat_shape = (
                depth.shape[0],
                int(self.grid_size[2]),
                int(self.grid_size[1]),
                int(self.grid_size[0]),
                feat.shape[-1],
            )
            bev_feat = bev_pool_v3(
                depth,
                feat,
                self.ranks_depth,
                self.ranks_feat,
                self.ranks_bev,
                bev_feat_shape,
            )
            bev_feat = bev_feat.squeeze(2)
        else:
            coor = self.get_lidar_coor(*input_data[1:7])
            bev_feat = self.voxel_pooling_v2(
                coor,
                depth.view(batch, cameras, self.D, height, width),
                tran_feat.view(batch, cameras, self.out_channels, height, width),
            )
        return bev_feat, depth

    @staticmethod
    def _depthnet_gen_grid(self, metas, batch, cameras, depth, height, width, image_h, image_w):
        frustum = metas["frustum"]
        points = frustum - metas["post_trans"].view(batch, cameras, 1, 1, 1, 3)
        original_shape = points.shape
        points = points.view(batch, cameras, -1, 3)
        points = torch.inverse(metas["post_rots"]).view(batch, cameras, 1, 3, 3).matmul(points.unsqueeze(-1))
        points = torch.cat(
            (points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]),
            3,
        )
        rotations = metas["k2s_sensor"][:, :, :3, :3].contiguous()
        translations = metas["k2s_sensor"][:, :, :3, 3].contiguous()
        combine = rotations.matmul(torch.inverse(metas["intrins"]))
        points = combine.view(batch, cameras, 1, 3, 3).matmul(points)
        points += translations.view(batch, cameras, 1, 3, 1)
        negative_mask = points.view(original_shape)[..., 2, 0] < 1e-3
        points = metas["intrins"].view(batch, cameras, 1, 3, 3).matmul(points)
        points = points[..., :2, :] / points[..., 2:3, :]
        points = metas["post_rots"][..., :2, :2].view(batch, cameras, 1, 2, 2).matmul(points)
        points = points.squeeze(-1)
        points += metas["post_trans"][..., :2].view(batch, cameras, 1, 2)
        new_shape = list(original_shape)
        new_shape[-1] = 2
        points = points.view(new_shape)
        px = points[..., 0] / (image_w - 1.0) * 2.0 - 1.0
        py = points[..., 1] / (image_h - 1.0) * 2.0 - 1.0
        px[negative_mask] = -2
        py[negative_mask] = -2
        grid = torch.stack([px, py], dim=-1)
        return grid.view(batch * cameras, depth * height, width, 2)

    @staticmethod
    def _wrap_bevdet4d_gen_grid(original):
        def gen_grid(self, input_data, sensor2keyegos, bda, bda_adj=None):
            if getattr(bda, "ndim", 0) == 3 and bda.shape[-1] == 4:
                bda = bda[..., :3, :3]
            if getattr(bda_adj, "ndim", 0) == 3 and bda_adj.shape[-1] == 4:
                bda_adj = bda_adj[..., :3, :3]
            return original(self, input_data, sensor2keyegos, bda, bda_adj=bda_adj)

        return gen_grid

    @classmethod
    def patches(cls, options=None) -> List[AtomicPatch]:
        prefix = "mmdet3d.models.necks.view_transformer"
        return [
            AtomicPatch(f"{prefix}.LSSViewTransformer.get_lidar_coor", cls._get_lidar_coor),
            AtomicPatch(
                f"{prefix}.LSSViewTransformer.init_acceleration_v2",
                cls._init_acceleration_v2,
            ),
            AtomicPatch(f"{prefix}.LSSViewTransformer.voxel_pooling_v2", cls._voxel_pooling_v2),
            AtomicPatch(
                f"{prefix}.LSSViewTransformer.voxel_pooling_prepare_v2",
                cls._voxel_pooling_prepare_v2,
            ),
            AtomicPatch(
                f"{prefix}.LSSViewTransformer.view_transform_core",
                cls._view_transform_core,
            ),
            AtomicPatch(f"{prefix}.DepthNet.gen_grid", cls._depthnet_gen_grid),
            AtomicPatch(
                "mmdet3d.models.detectors.bevdet.BEVDet4D.gen_grid",
                target_wrapper=cls._wrap_bevdet4d_gen_grid,
            ),
        ]


class BEVDetSwinFP16Patch(Patch):
    """Stable FP16 paths for the BEVDet Swin backbone."""

    name = "bevdet4d_swin_fp16"

    @staticmethod
    def _swin_forward(self, x):
        with torch.autocast(device_type="npu", dtype=torch.float16):
            x = self.patch_embed(x)
            hw_shape = (self.patch_embed.DH, self.patch_embed.DW)
            if self.use_abs_pos_embed:
                x = x + self.absolute_pos_embed
            x = self.drop_after_pos(x)
            outputs = []
            for index, stage in enumerate(self.stages):
                x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
                if index == 0 and self.return_stereo_feat:
                    out = out.view(-1, *out_hw_shape, self.num_features[index])
                    outputs.append(out.permute(0, 3, 1, 2).contiguous())
                if index in self.out_indices:
                    out = getattr(self, f"norm{index}")(out)
                    out = out.view(-1, *out_hw_shape, self.num_features[index])
                    outputs.append(out.permute(0, 3, 1, 2).contiguous())
                elif self.output_missing_index_as_none:
                    outputs.append(None)
            return [out.float() if out is not None else None for out in outputs]

    @staticmethod
    def _window_msa_forward(self, x, mask=None):
        batch, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(
                batch,
                tokens,
                3,
                self.num_heads,
                channels // self.num_heads,
            )
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        query = query * self.scale
        attention = query @ key.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        attention = attention + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            windows = mask.shape[0]
            attention = attention.view(
                batch // windows,
                windows,
                self.num_heads,
                tokens,
                tokens,
            ) + mask.unsqueeze(1).unsqueeze(0)
            attention = attention.view(-1, self.num_heads, tokens, tokens)
        attention = self.softmax(attention.float()).to(value.dtype)
        attention = self.attn_drop(attention)
        x = (attention @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))

    @classmethod
    def patches(cls, options=None) -> List[AtomicPatch]:
        prefix = "mmdet3d.models.backbones.swin"
        return [
            AtomicPatch(f"{prefix}.SwinTransformer.forward", cls._swin_forward),
            AtomicPatch(f"{prefix}.WindowMSA.forward", cls._window_msa_forward),
        ]


class BEVDetFp16SkipGuardPatch(Patch):
    # Drop one optimizer step when gradients contain inf/nan (fp16 overflow).

    name = "bevdet4d_fp16_skip_guard"

    _TRACE_ITERS = 50

    @staticmethod
    def _has_nonfinite(grads):
        stacked = torch.stack(torch._foreach_norm(grads))
        return bool(torch.isinf(stacked).any().item() or torch.isnan(stacked).any().item())

    @classmethod
    def patches(cls, options=None) -> List[AtomicPatch]:
        return [
            AtomicPatch(
                "mmcv.runner.hooks.optimizer.OptimizerHook.after_train_iter",
                cls._after_train_iter,
            ),
        ]

    @staticmethod
    def _after_train_iter(self, runner):
        runner.optimizer.zero_grad()
        runner.outputs["loss"].backward()

        named = [
            (name, param)
            for name, param in runner.model.named_parameters()
            if param.requires_grad and param.grad is not None
        ]
        if not named:
            return
        grads = [param.grad for _, param in named]

        if BEVDetFp16SkipGuardPatch._has_nonfinite(grads):
            bad, finite_max = [], 0.0
            for name, param in named:
                grad = param.grad
                if torch.isfinite(grad).all():
                    if grad.numel():
                        finite_max = max(finite_max, float(grad.abs().max().item()))
                else:
                    bad.append(name)
            runner.log_buffer.update({"grad_norm": float("inf")}, runner.outputs["num_samples"])
            runner.logger.warning(
                f"[fp16-skip-guard] iter {runner.iter}: NON-FINITE grads, "
                f"step skipped; bad_tensors={len(bad)}/{len(named)}; "
                f"max_finite_grad={finite_max:.6g}; bad={bad[:4]}"
            )
            runner.optimizer.zero_grad()
            return

        if runner.iter < BEVDetFp16SkipGuardPatch._TRACE_ITERS:
            max_abs = max(float(param.grad.abs().max().item()) for _, param in named)
            runner.logger.info(
                f"[fp16-skip-guard] iter {runner.iter}: clean, max|grad|={max_abs:.6g} (fp16 ceiling 65504)"
            )

        if self.grad_clip is not None:
            grad_norm = self.clip_grads(runner.model.parameters())
            if grad_norm is not None:
                runner.log_buffer.update({"grad_norm": float(grad_norm)}, runner.outputs["num_samples"])
        runner.optimizer.step()


# Model-specific patches available for selective disable.
BEVDET4D_RUNTIME_PATCHES = (
    BEVDetConfigPatch,
    BEVDetDataPatch,
    BEVDetParallelPatch,
    BEVDetViewTransformerPatch,
)
_BEVDET4D_PATCH_NAMES = {patch_cls.name for patch_cls in BEVDET4D_RUNTIME_PATCHES}
_BEVDET4D_PATCH_NAMES.update(("bevdet4d_swin_fp16", "bevdet4d_fp16_skip_guard", BatchMatmul.name))


def _disabled_bevdet4d_patches_from_env() -> set[str]:
    """Read patch names from ``BEVDET4D_PATCH_DISABLE``."""
    raw = os.environ.get("BEVDET4D_PATCH_DISABLE", "")
    if not raw:
        return set()
    parts = [part.strip() for part in raw.replace(" ", ",").split(",") if part.strip()]
    if "*" in parts:
        return set(_BEVDET4D_PATCH_NAMES)
    disabled = set(parts) & _BEVDET4D_PATCH_NAMES
    return disabled


def configure_patcher(
    patcher: Patcher,
    performance: bool = False,
    fp16: bool = False,
    disable_patches=None,
) -> Patcher:
    """Register BEVDet4D patches before importing the model entrypoint."""
    patcher.disallow_internal_format()

    # BEVDet4D supplies its own geometry and indexing path. BatchMatmul remains
    # enabled through the SDK default patcher.
    patcher.disable(TensorIndex)
    patcher.skip_import("mmdet3d.models.detectors.dal")
    patcher.replace_import(
        "mmdet3d.ops.bev_pool_v2.bev_pool",
        exports={
            "bev_pool_v2": _bev_pool_v2_compat,
            "TRTBEVPoolv2": _TRTBEVPoolV2Compat,
        },
    )
    patcher.add(*BEVDET4D_RUNTIME_PATCHES)
    if fp16:
        patcher.disable(ResNetMaxPool).add(ResNetFP16, BEVDetSwinFP16Patch, BEVDetFp16SkipGuardPatch)
    if performance:
        patcher.brake_at(int(os.environ.get("BEVDET4D_BRAKE_AT", "250")))
    disabled = _split_disabled_patches(disable_patches)
    disabled.update(_disabled_bevdet4d_patches_from_env())
    if disabled:
        patcher.disable(*disabled)
    return patcher
