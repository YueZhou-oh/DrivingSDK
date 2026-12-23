# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Sparse4D runtime migration based on the Driving SDK Patcher 2.0 API.

The upstream HorizonRobotics/Sparse4D checkout is kept unchanged.  The large
model-specific functions live in ``model_patch.py`` and are registered as
explicit compatibility patches; framework patches use the native Patcher 2.0
classes directly.
"""

from __future__ import annotations

from contextvars import ContextVar
import importlib
import os
from pathlib import Path
import sys

from mx_driving.patcher import (
    AtomicPatch,
    CollectionsCompat,
    Patch,
    Patcher,
)


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _deformable_aggregation(
    feature_maps,
    spatial_shape,
    scale_start_index,
    sampling_locations,
    weights,
):
    """Dispatch the upstream function to the Driving SDK fused operator."""
    from mx_driving.fused import npu_deformable_aggregation

    return npu_deformable_aggregation(
        feature_maps,
        spatial_shape,
        scale_start_index,
        sampling_locations,
        weights,
    )


class _DeformableAggregationFunction:
    """Import-time compatibility for the upstream CUDA autograd symbol."""

    apply = staticmethod(_deformable_aggregation)


def _wrap_sparse4d_init(original):
    """Bind the upstream feature formatter before constructing the clean model."""

    def sparse4d_init(self, *args, **kwargs):
        module = importlib.import_module("projects.mmdet3d_plugin.models.sparse4d")
        module.feature_maps_format = importlib.import_module("projects.mmdet3d_plugin.ops").feature_maps_format
        module.DAF_VALID = True
        return original(self, *args, **kwargs)

    return sparse4d_init


def _training_sample_count(dataset_cfg):
    """Count annotation records for Sparse4D, including repeat/concat configs."""
    if isinstance(dataset_cfg, (list, tuple)):
        return sum(_training_sample_count(dataset) for dataset in dataset_cfg)
    if "dataset" in dataset_cfg:
        return int(dataset_cfg.get("times", 1)) * _training_sample_count(dataset_cfg["dataset"])
    if "datasets" in dataset_cfg:
        return _training_sample_count(dataset_cfg["datasets"])
    ann_file = dataset_cfg.get("ann_file")
    if not ann_file:
        raise ValueError("Cannot infer Sparse4D dataset size; set SPARSE4D_ITERS_PER_EPOCH explicitly")
    from mmcv import load

    annotations = load(ann_file)
    if isinstance(annotations, dict):
        annotations = annotations.get("infos", annotations.get("data_list"))
    if not isinstance(annotations, (list, tuple)):
        raise ValueError("Unsupported Sparse4D annotations; set SPARSE4D_ITERS_PER_EPOCH explicitly")
    load_interval = int(dataset_cfg.get("load_interval", 1))
    if load_interval <= 0:
        raise ValueError("Sparse4D load_interval must be positive")
    return len(annotations[::load_interval])


class Sparse4DConfigPatch(Patch):
    """Apply config-only changes at load time instead of editing the config."""

    name = "sparse4d_config"

    @staticmethod
    def _wrap_fromfile(original):
        def fromfile(filename, *args, **kwargs):
            cfg = original(filename, *args, **kwargs)
            # Match the merged model configuration, not its filename. Custom
            # configs inheriting Sparse4D must receive the same CLI overrides.
            if (cfg.get("model") or {}).get("type") == "Sparse4D":
                cfg.device = "npu"
                batch_size = int(
                    os.environ.get("SPARSE4D_BATCH_SIZE", cfg.get("batch_size", cfg.data.get("samples_per_gpu", 6)))
                )
                # torchrun's WORLD_SIZE includes all nodes; SPARSE4D_NUM_NPU is per node.
                npu_count = int(
                    os.environ.get("WORLD_SIZE", os.environ.get("SPARSE4D_NUM_NPU", cfg.get("num_gpus", 8)))
                )
                if batch_size <= 0 or npu_count <= 0:
                    raise ValueError("Sparse4D batch size and device count must be positive")
                cfg.total_batch_size = batch_size * npu_count
                cfg.num_gpus = npu_count
                cfg.batch_size = batch_size
                configured_iters = os.environ.get("SPARSE4D_ITERS_PER_EPOCH")
                if configured_iters is not None:
                    cfg.num_iters_per_epoch = int(configured_iters)
                else:
                    cfg.num_iters_per_epoch = max(1, _training_sample_count(cfg.data.train) // cfg.total_batch_size)
                if cfg.num_iters_per_epoch <= 0:
                    raise ValueError("SPARSE4D_ITERS_PER_EPOCH must be positive")
                cfg.data.samples_per_gpu = batch_size
                workers = os.environ.get("SPARSE4D_WORKERS_PER_GPU")
                if workers is not None:
                    cfg.data.workers_per_gpu = int(workers)
                cfg.log_config = dict(cfg.log_config)
                cfg.log_config["interval"] = int(os.environ.get("SPARSE4D_LOG_INTERVAL", "1"))
                configured_epochs = os.environ.get("SPARSE4D_MAX_EPOCHS")
                max_epochs = (
                    int(configured_epochs) if configured_epochs is not None else int(cfg.get("num_epochs", 100))
                )
                if max_epochs <= 0:
                    raise ValueError("Sparse4D num_epochs must be positive")
                cfg.num_epochs = max_epochs
                if cfg.runner["type"] == "IterBasedRunner":
                    cfg.runner["max_iters"] = int(cfg.num_iters_per_epoch * max_epochs)
                cfg.checkpoint_config["interval"] = int(cfg.num_iters_per_epoch * cfg.checkpoint_epoch_interval)
                if hasattr(cfg, "evaluation"):
                    cfg.evaluation = dict(cfg.evaluation)
                    cfg.evaluation["interval"] = int(cfg.num_iters_per_epoch * max_epochs + 1)
            return cfg

        return fromfile

    @classmethod
    def patches(cls, options=None):
        return [AtomicPatch("mmcv.Config.fromfile", target_wrapper=cls._wrap_fromfile)]


_TRAIN_LOADER_CONTEXT = ContextVar("sparse4d_train_loader", default=False)


def _patch_build_dataloader(original):
    """Mark the upstream training call; validation and test keep their defaults."""

    def build_dataloader(*args, **kwargs):
        shuffle = kwargs.get("shuffle", args[5] if len(args) > 5 else True)
        token = _TRAIN_LOADER_CONTEXT.set(bool(shuffle))
        try:
            return original(*args, **kwargs)
        finally:
            _TRAIN_LOADER_CONTEXT.reset(token)

    return build_dataloader


def _patch_dataloader(original):
    """Apply the old training-only worker settings at the DataLoader boundary."""

    def dataloader(*args, **kwargs):
        if _TRAIN_LOADER_CONTEXT.get():
            # The upstream builder passes pin_memory=False explicitly. Override
            # it here because forwarding through builder creates duplicate kwargs.
            kwargs["pin_memory"] = os.environ.get("SPARSE4D_PIN_MEMORY", "1") == "1"
            if kwargs.get("num_workers", 0) > 0:
                kwargs["persistent_workers"] = os.environ.get("SPARSE4D_PERSISTENT_WORKERS", "1") == "1"
            else:
                kwargs.pop("persistent_workers", None)
        return original(*args, **kwargs)

    return dataloader


def _patch_init_dist(original):
    def init_dist(launcher, backend="nccl", **kwargs):
        return original(launcher, backend="hccl", **kwargs)

    return init_dist


class Sparse4DDeformableAggregationPatch(Patch):
    """Route both imported DAF aliases to the same NPU operator."""

    name = "sparse4d_deformable_aggregation"

    @classmethod
    def patches(cls, options=None):
        # The invasive implementation bound DAF directly to this function.
        # Resolve it once when applying the patch, not on every model forward.
        from mx_driving.fused import npu_deformable_aggregation

        return [
            AtomicPatch(
                "projects.mmdet3d_plugin.models.blocks.DAF",
                npu_deformable_aggregation,
            ),
            AtomicPatch(
                "projects.mmdet3d_plugin.ops.deformable_aggregation_function",
                npu_deformable_aggregation,
            ),
        ]


class Sparse4DDataLoaderPatch(Patch):
    """Preserve the original pinned and persistent worker settings."""

    name = "sparse4d_data_loader"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "projects.mmdet3d_plugin.datasets.builder.DataLoader",
                target_wrapper=_patch_dataloader,
            ),
            AtomicPatch(
                # mmdet_train calls its imported alias; patch that call site.
                "projects.mmdet3d_plugin.apis.mmdet_train.build_dataloader",
                target_wrapper=_patch_build_dataloader,
            ),
        ]


class Sparse4DParallelPatch(Patch):
    """Replace mmcv parallel wrappers before the upstream entry imports them."""

    name = "sparse4d_parallel"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "mmcv.parallel.MMDataParallel",
                "mmcv.device.npu.NPUDataParallel",
            ),
            AtomicPatch(
                "mmcv.parallel.MMDistributedDataParallel",
                "mmcv.device.npu.NPUDistributedDataParallel",
            ),
        ]


class Sparse4DDistPatch(Patch):
    """Use HCCL for the upstream distributed entry."""

    name = "sparse4d_dist"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "mmcv.runner.init_dist",
                target_wrapper=_patch_init_dist,
            ),
        ]


class Sparse4DEvalHookPatch(Patch):
    """Keep the low-priority evaluation hook from the original migration."""

    name = "sparse4d_eval_hook"

    @staticmethod
    def _wrap_register_hook(original):
        def register_hook(runner, hook, priority="NORMAL"):
            if priority == "NORMAL" and any(
                cls.__name__ in {"EvalHook", "DistEvalHook", "CustomDistEvalHook"} for cls in type(hook).__mro__
            ):
                priority = "LOW"
            return original(runner, hook, priority=priority)

        return register_hook

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "mmcv.runner.base_runner.BaseRunner.register_hook",
                target_wrapper=cls._wrap_register_hook,
            )
        ]


class Sparse4DModelOpsPatch(Patch):
    """Restore the CUDA ops module exports without editing upstream files."""

    name = "sparse4d_model_ops"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "projects.mmdet3d_plugin.models.sparse4d.Sparse4D.__init__",
                target_wrapper=_wrap_sparse4d_init,
            )
        ]


def _is_a5():
    """Select the A5 model patches from the device unless explicitly set."""
    configured = os.environ.get("SPARSE4D_A5")
    if configured is not None:
        if configured not in {"0", "1"}:
            raise ValueError("SPARSE4D_A5 must be 0 or 1")
        return configured == "1"
    try:
        import torch_npu

        return "950" in torch_npu.npu.get_device_name(0)
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Unable to detect the Ascend device. Activate the Python/CANN environment "
            "or set SPARSE4D_A5=1 for A5, SPARSE4D_A5=0 for A2/A3 explicitly."
        ) from exc


def _atomic_model_patches(module_name, builder_name, attributes, *, a5_variant=True, a5_only=False):
    """Build patches from shared model functions or A5-only functions."""
    replacements = {}

    def wrapper_for(attribute):
        def wrapper(original):
            if not replacements:
                if a5_only and a5_variant and _is_a5():
                    from . import model_patch_a5 as source
                else:
                    from . import model_patch as source
                module = importlib.import_module(module_name)
                options = {"a5": bool(a5_variant and _is_a5())}
                replacements.update(getattr(source, builder_name)(module, options))
            return replacements[attribute]

        return wrapper

    return [
        AtomicPatch(f"{module_name}.{attribute}", target_wrapper=wrapper_for(attribute)) for attribute in attributes
    ]


class Sparse4DModelBlocksPatch(Patch):
    """Keep NPU-safe random weights."""

    name = "sparse4d_models_blocks"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "projects.mmdet3d_plugin.models.blocks",
            "models_blocks",
            ("DeformableFeatureAggregation._get_weights",),
        )


class Sparse4DProjectPointsPatch(Patch):
    """Reduce projection matmul overhead in the model blocks."""

    name = "sparse4d_project_points"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "projects.mmdet3d_plugin.models.blocks",
            "models_blocks",
            ("DeformableFeatureAggregation.project_points",),
        )


class Sparse4DDetectionBlocksPatch(Patch):
    """Sparse box refinement and keypoint NPU kernels."""

    name = "sparse4d_detection_blocks"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "projects.mmdet3d_plugin.models.detection3d.detection3d_blocks",
            "detection_blocks",
            (
                "SparseBox3DRefinementModule.forward",
                "SparseBox3DKeyPointsGenerator.forward",
                "SparseBox3DKeyPointsGenerator.anchor_projection",
            ),
        )


class Sparse4DDetectionLossesPatch(Patch):
    """Detach centerness target as in the original NPU training path."""

    name = "sparse4d_detection_losses"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "projects.mmdet3d_plugin.models.detection3d.losses",
            "detection_losses",
            ("SparseBox3DLoss.forward",),
        )


class Sparse4DDetectionTargetPatch(Patch):
    """Sparse box target encoding and cost reductions."""

    name = "sparse4d_detection_target"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "projects.mmdet3d_plugin.models.detection3d.target",
            "detection_target",
            (
                "SparseBox3DTarget._cls_cost",
                "SparseBox3DTarget._box_cost",
                "SparseBox3DTarget.encode_reg_target",
                "SparseBox3DTarget.get_dn_anchors",
            ),
        )


class Sparse4DHeadPatch(Patch):
    """Preserve the original optimized head forward and loss."""

    name = "sparse4d_head"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "projects.mmdet3d_plugin.models.sparse4d_head",
            "sparse4d_head",
            ("Sparse4DHead.forward", "Sparse4DHead.loss"),
        )


class Sparse4DOptimizerHookPatch(Patch):
    """Use the original fused gradient clipping and FP16 optimizer hook."""

    name = "sparse4d_optimizer_hook"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "mmcv.runner.hooks.optimizer",
            "mmcv_optimizer",
            ("OptimizerHook.clip_grads", "Fp16OptimizerHook.after_train_iter"),
            a5_variant=False,
        )


def _wrap_fused_optimizer(original):
    from .model_patch import get_fused_optimizer

    return get_fused_optimizer("mmcv.runner")


class Sparse4DFusedOptimizerPatch(Patch):
    """Patch both mmcv and Sparse4D's imported optimizer binding."""

    name = "sparse4d_fused_optimizer"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch("mmcv.runner.build_optimizer", target_wrapper=_wrap_fused_optimizer),
            AtomicPatch(
                "projects.mmdet3d_plugin.apis.mmdet_train.build_optimizer",
                target_wrapper=_wrap_fused_optimizer,
            ),
        ]


class Sparse4DDataParallelPatch(Patch):
    """A5 DataParallel compatibility."""

    name = "sparse4d_data_parallel"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "torch.nn.parallel.data_parallel",
            "data_parallel",
            ("DataParallel.forward",),
            a5_only=True,
        )


class Sparse4DFocalLossPatch(Patch):
    """A5 fused focal-loss forward and backward."""

    name = "sparse4d_focal_loss"

    @classmethod
    def patches(cls, options=None):
        return _atomic_model_patches(
            "mmcv.ops.focal_loss",
            "focal_loss",
            ("SigmoidFocalLossFunction.forward", "SigmoidFocalLossFunction.backward"),
            a5_only=True,
        )


SPARSE4D_GENERIC_PATCHES = (CollectionsCompat,)


# All Sparse4D runtime patches are registered together.  The optional subset
# below is the only set controlled by SPARSE4D_PATCH_DISABLE; this distinction
# describes disable semantics rather than implementation/module ownership.
SPARSE4D_RUNTIME_PATCHES = (
    Sparse4DConfigPatch,
    Sparse4DDeformableAggregationPatch,
    Sparse4DDataLoaderPatch,
    Sparse4DParallelPatch,
    Sparse4DDistPatch,
    Sparse4DEvalHookPatch,
    Sparse4DModelOpsPatch,
    Sparse4DModelBlocksPatch,
    Sparse4DDetectionLossesPatch,
    Sparse4DOptimizerHookPatch,
    Sparse4DFusedOptimizerPatch,
    Sparse4DProjectPointsPatch,
    Sparse4DDetectionBlocksPatch,
    Sparse4DDetectionTargetPatch,
    Sparse4DHeadPatch,
)
SPARSE4D_A5_RUNTIME_PATCHES = (Sparse4DDataParallelPatch, Sparse4DFocalLossPatch)
SPARSE4D_OPTIONAL_PATCHES = (
    Sparse4DProjectPointsPatch,
    Sparse4DDetectionBlocksPatch,
    Sparse4DDetectionTargetPatch,
    Sparse4DHeadPatch,
)
SPARSE4D_A5_OPTIONAL_PATCHES = (Sparse4DFocalLossPatch,)
_SPARSE4D_IMPORT_PATCH_NAME = "sparse4d_import_compat"


def _disabled_sparse4d_patches_from_env(extra=()):
    """Parse environment and CLI patch names; ``*`` disables optional patches."""
    raw = os.environ.get("SPARSE4D_PATCH_DISABLE", "")
    if not raw and not extra:
        return set()
    optional_names = {cls.name for cls in SPARSE4D_OPTIONAL_PATCHES}
    if _is_a5():
        optional_names.update(cls.name for cls in SPARSE4D_A5_OPTIONAL_PATCHES)
    requested = {item.strip() for item in raw.split(",") if item.strip()}
    requested.update(item.strip() for item in extra if item.strip())
    if "*" in requested:
        return optional_names | (requested - {"*"})
    return requested


def configure_patcher(patcher: Patcher, performance=False, disabled_patches=()):
    """Configure native framework patches and model-specific runtime patches."""
    # ``default_patcher`` already owns the framework/native classes. Adding
    # them here would wrap TensorIndex/BatchMatmul/DDP twice and change both
    # timing and numerical behavior. Register only Sparse4D-specific patches.
    # Prevent the upstream CUDA extension from being imported while
    # ``projects.mmdet3d_plugin.ops`` is initialized.  The replacement keeps
    # the symbol expected by the upstream ``ops.__init__`` module but routes
    # calls to the Driving SDK fused NPU implementation.
    patcher.disallow_internal_format()
    disabled = _disabled_sparse4d_patches_from_env(disabled_patches)
    if _SPARSE4D_IMPORT_PATCH_NAME not in disabled:
        patcher.replace_import(
            "projects.mmdet3d_plugin.ops.deformable_aggregation",
            exports={"DeformableAggregationFunction": _DeformableAggregationFunction},
        )
    for name in disabled:
        patcher.disable(name)
    patcher.add(*SPARSE4D_GENERIC_PATCHES)
    patcher.add(*SPARSE4D_RUNTIME_PATCHES)
    if _is_a5():
        patcher.add(*SPARSE4D_A5_RUNTIME_PATCHES)
    if performance:
        patcher.brake_at(int(os.environ.get("SPARSE4D_BRAKE_AT", "500")))
    return patcher
