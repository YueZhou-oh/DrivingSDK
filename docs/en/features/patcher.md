# One-Click Patcher (Quick Start)

This document is a quick-start guide for One-Click Patcher. It focuses on functional usage: what it is, why you need it, and how to get a model running as quickly as possible. For the underlying logic, implementation principles, and interface details, see [One-Click Patcher (Feature Details)](./patcher_features.md).

## Relationship to the Feature Details Document

| Document | Focus | Applicable Scenario |
|------|------|--------------|
| This document (Quick Start) | Functional usage: what it is, why you need it, and how to get running as quickly as possible | First-time use, and when you need to integrate a model quickly |
| [One-Click Patcher (Feature Details)](./patcher_features.md) | The underlying logic, implementation principles, and specific interface descriptions of each feature (parameters, examples, and notes) | When you need to configure a feature in depth or troubleshoot why it does not take effect |

> This document keeps only minimal working examples. To learn the principles and all parameters of a feature in detail, see the corresponding section of [One-Click Patcher (Feature Details)](./patcher_features.md).

## Overview

### Background and Challenges

Open-source autonomous driving models are usually built on the **CUDA ecosystem**. The chip architecture of the Ascend NPU differs fundamentally from that of GPUs: the operator implementations, memory management, and software stack invocation methods are all different. When you migrate an open-source model to the Ascend platform, you need to:

- Replace CUDA-specific operators with NPU implementations.
- Handle incompatible third-party libraries, such as `flash_attn` and `torch_scatter`.
- Adjust the data formats and precision policies.
- Modify the distributed training logic.

These adaptation tasks are scattered across many files. The traditional approach is to modify the model source code directly, which causes the following problems:

| Problem | Description |
|------|------|
| Messy code management | The original code is mixed with the adaptation code, making maintenance difficult |
| Difficult upgrades | You need to re-adapt after upstream updates |
| High cost of third-party library changes | After you modify custom operators of libraries such as `mmcv`, you must recompile those libraries |

Therefore, migrating the model by directly modifying its source code increases the time spent on model migration and maintenance, and reduces the ease of use of the model on the Ascend platform. To improve migration efficiency and model usability, Driving SDK provides the One-Click Patcher feature.

### Solution

**One-Click Patcher** is a runtime replacement framework based on the Monkey Patch mechanism. It dynamically replaces attributes such as modules, classes, functions, or methods at runtime to achieve **zero-intrusion migration from CUDA to NPU**, without changing a single character of the original code.

Specifically, One-Click Patcher solves the following problems:

| Problem | Solution |
|------|----------|
| Large migration workload and high barrier to entry | Encapsulate common adaptations as predefined patches that can be applied with one line of code. |
| Modifying third-party library source code requires recompilation | Replace at runtime, without modifying or recompiling the source code of libraries such as `mmcv`. |
| Adaptation code is coupled with the original code | Patches are independent of the model code, and the source code is fully decoupled from the migration code. |
| Migration experience is hard to reuse | Consolidate verified adaptation solutions into predefined patches that new models can reuse directly. |
| Lack of practical features for the Ascend environment | Built-in tools such as performance collection (Profiling) and early stop of training (Brake) |

## Out-of-the-Box `default_patcher`

### What Is `default_patcher`

`default_patcher` is a Patcher instance preconfigured by the framework. It already contains common NPU optimization patches, that is, patches for libraries such as `mmcv`, `torch`, and `numpy`. For details, see the [predefined patch list](#predefined-patch-list).

> [!NOTICE]
>
> `default_patcher` does not guarantee complete migration for all models. Some models may require additional custom patches to handle specific CUDA dependencies or operator replacements.

### Minimal Integration

```python
# Top of train.py (before all other imports)
from mx_driving.patcher import default_patcher
default_patcher.apply()

from tools.train import main
main()
```

### Extending on Top of `default_patcher`

When a model has proprietary CUDA operators that need additional handling, you can define a custom patch and add it to `default_patcher`:

```python
from mx_driving.patcher import default_patcher, Patch, AtomicPatch
from mx_driving.patcher.patch import with_imports

class MyCustomPatch(Patch):
    """Custom patch description"""

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "target_module.target_function",
                cls._replacement,
            ),
        ]

    @staticmethod
    @with_imports("module")  # Declares the external modules that the function depends on
    def _replacement(...):
        """Replacement function implementation"""
        ...

default_patcher.add(MyCustomPatch)
default_patcher.apply()
```

> [!NOTE]
>
> - `Patch.name` is optional.
> - If you do not define it explicitly, the class name is used by default.
> - `disable()` accepts both a string name and a `Patch` class or patch instance directly.
> - To replace a conflicting patch that is already enabled in `default_patcher`, you are advised to call `disable()` on the default patch first, and then `add()` the new patch.
> - To learn the principles and complete usage of parameters such as `precheck`, `runtime_check`, and `with_imports`, see [One-Click Patcher (Feature Details): Patch Mechanism](./patcher_features.md#patch-mechanism).

## Common Entries at a Glance

### Quick Overview of Common Features

```python
from mx_driving.patcher import default_patcher, AtomicPatch

default_patcher.skip_import("<cuda_module>")                     # Skip the CUDA module
default_patcher.replace_import("<old_module>", "<new_module>")   # Replace the entire module
default_patcher.inject_import("<src>", "<name>", "<target>")     # Inject an import
default_patcher.add(AtomicPatch("<target>", replacement))        # Add a patch
default_patcher.with_profiling("<output_dir>")                   # Collect performance data
default_patcher.with_precision_debugger(dump_path="<dump_dir>")  # Collect precision data
default_patcher.brake_at(<step>)                                 # Stop training early
default_patcher.allow_internal_format()                          # Allow the NPU internal format
default_patcher.apply()                                          # Apply all patches
```

### How to Choose Import Control

The three types of import control solve three different problems:

| Scenario | Recommended API | Typical Example |
|------|---------|----------|
| The module does not exist in the Ascend environment at all, but the subsequent execution path never really runs it | skip_import() | `flash_attn` and `torch_scatter` are only imported at the top of the file, and the real execution path is taken over by NPU patches |
| The problem occurs at the module import boundary, and you need to replace the entire module entry | replace_import() | DiffusionDrive switches the exports of `projects.mmdet3d_plugin.ops.deformable_aggregation` to the NPU implementation |
| A class or function is defined in a submodule, but the parent module does not export it correctly, causing `from pkg import Name` to fail | inject_import() | DiffusionDrive adds classes such as `V1SparseDrive` and `V1SparseDriveHead` back to `projects.mmdet3d_plugin.models` |

A real `configure_patcher()` snippet usually uses all three at the same time:

```python
patcher.skip_import("flash_attn", "torch_scatter")
patcher.replace_import(
    "projects.mmdet3d_plugin.ops.deformable_aggregation",
    DeformableAggregationFunction=_DeformableAggregationFunction,
)
patcher.inject_import(
    "projects.mmdet3d_plugin.models.sparsedrive_v1",
    "V1SparseDrive",
    "projects.mmdet3d_plugin.models",
)
```

> To learn the complete usage, behavior descriptions, and implementation principles of the three APIs in detail, see [One-Click Patcher (Feature Details): Import Control](./patcher_features.md#import-control).

## Core Concepts and Execution Process

### Core Concepts: `AtomicPatch`, `Patch`, and `Patcher`

| Concept | Description |
|------|------|
| **AtomicPatch** | The smallest patch unit. It performs a single `target` → `replacement` replacement |
| **Patch** | A composite patch that organizes multiple related AtomicPatch units, for example, the `forward` and `backward` of one operator |
| **Patcher** | The patch manager. It collects, organizes, and applies all patches, and provides auxiliary features such as import control |
| **default_patcher** | A preconfigured Patcher instance that already contains common predefined patches and works out of the box |

The execution semantics of an `AtomicPatch` are as follows:

target (the original attribute path, for example, `mmcv.ops.msda.forward`) → replacement (the NPU-optimized version)

In the places where the original model code calls `mmcv.ops.msda.forward()`, the NPU version is actually executed after `apply()`, while the code text does not change at all.

> For the complete interface description and parameter details of each patch unit, see [One-Click Patcher (Feature Details): Patch Units](./patcher_features.md#patch-units).

### How Patches Take Effect (Execution Process)

One-Click Patcher works in the following environment chain:

<img src="./figures/patcher_env.png" alt="Patcher environment" width="100%">

What happens behind `apply()`:

<img src="./figures/patcher_behind_apply.png" alt="Applying the Patcher" width="100%">

> [!NOTICE]
>
> `apply()` must be called before all other `import` statements. Patcher applies patches by replacing module attributes. If the target module has already been imported and its attributes have been referenced by other modules, the patch will not take effect.
> To learn the underlying implementation mechanism of Patcher in depth, see [One-Click Patcher (Feature Details): Patch Mechanism](./patcher_features.md#patch-mechanism).

### A Minimal Replacement Example

The following example shows how to replace a CUDA implementation with an NPU-optimized implementation. Assume that the target module `my_model.ops.gaussian` contains the following CUDA function:

```python
# File: my_model/ops/gaussian.py (original CUDA implementation)
import math
import torch

def compute_gaussian_weights(distances, sigma):
    """Computes Gaussian kernel weights (CUDA version)"""
    variance = 2.0 * sigma * sigma
    weights = torch.exp(-distances * distances / variance)
    norm_factor = 1.0 / (sigma * math.sqrt(2 * math.pi))
    return weights * norm_factor
```

On the NPU, you can use the fused operators provided by `torch_npu` to improve performance:

```python
# NPU-optimized version
import math
import torch_npu

def compute_gaussian_weights(distances, sigma):
    """Computes Gaussian kernel weights (NPU-optimized version)"""
    variance = 2.0 * sigma * sigma
    weights = torch_npu.npu_exp(-distances * distances / variance)  # Uses the fused NPU operator
    norm_factor = 1.0 / (sigma * math.sqrt(2 * math.pi))
    return weights * norm_factor
```

Use `Patch` + `AtomicPatch` to complete the replacement:

```python
from mx_driving.patcher import default_patcher, Patch, AtomicPatch
from mx_driving.patcher.patch import with_imports
import torch

class GaussianWeightsPatch(Patch):
    """NPU optimization for Gaussian kernel weight computation"""
    name = "gaussian_weights"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "my_model.ops.gaussian.compute_gaussian_weights",
                cls._compute_gaussian_weights_npu,
            ),
        ]

    @staticmethod
    @with_imports("math", "torch_npu")  # Declares the external modules that the function depends on
    def _compute_gaussian_weights_npu(distances, sigma):
        """NPU-optimized implementation"""
        variance = 2.0 * sigma * sigma
        weights = torch_npu.npu_exp(-distances * distances / variance)  # noqa: F821
        norm_factor = 1.0 / (sigma * math.sqrt(2 * math.pi))  # noqa: F821
        return weights * norm_factor

default_patcher.add(GaussianWeightsPatch)
default_patcher.apply()
```

> To learn about advanced capabilities such as `with_imports`, `precheck`, `runtime_check`, and `target_wrapper` in detail, see [One-Click Patcher (Feature Details): Patch Mechanism](./patcher_features.md#patch-mechanism).

## Predefined Patch List

The framework includes verified NPU adaptation patches that new models can reuse directly.

> [!NOTE]
>
> ✅ means the patch is already included in `default_patcher` and takes effect when `apply()` is called.
> ❌ means you need to add the patch manually through `patcher.add()`.
>
> `NumpyCompat` is an early compatibility patch among the default patches. It restores removed aliases such as `np.bool`, `np.float`, and `np.int`, preventing third-party libraries from failing early at import time due to NumPy compatibility issues.

| Module | Patch Name | Description | `default_patcher` |
|------|----------|------|:---------------:|
| **mmcv** | MultiScaleDeformableAttention | Multi-scale deformable attention | ✅ |
| | DeformConv | Deformable convolution | ✅ |
| | ModulatedDeformConv | Modulated deformable convolution | ✅ |
| | SparseConv3D | 3D sparse convolution | ✅ |
| | Stream | CUDA stream management | ✅ |
| | DDP | Distributed data parallel | ✅ |
| | Voxelization | Voxelization | ❌ |
| | OptimizerHooks | Optimizer hooks (`mmcv` 1.x) | ❌ |
| **mmengine** | OptimizerWrapper | Optimizer wrapper | ❌ |
| **mmdet** | PseudoSampler | Pseudo sampler | ❌ |
| | ResNetAddRelu | ResNet with fused ReLU | ✅ |
| | ResNetMaxPool | ResNet max pooling | ✅ |
| | ResNetFP16 | ResNet FP16 support | ❌ |
| **mmdet3d** | NuScenesDataset | NuScenes dataset | ✅ |
| | NuScenesMetric | NuScenes evaluation metrics | ✅ |
| **numpy** | NumpyCompat | NumPy compatibility fix | ✅ |
| **torch** | TensorIndex | Tensor indexing optimization | ✅ |
| | BatchMatmul | Batch matrix multiplication | ✅ |
| **torch_scatter** | TorchScatter | NPU implementation of scatter operations | ❌ |
| **transformers** | TransformersNPU | `transformers` NPU composite patch (>=4.51.0) | ❌ |
| **diffusers** | DiffusersNPU | `diffusers` NPU composite patch (==0.35.1) | ❌ |

## File Organization of Migration Code

To ensure that zero intrusion is truly achieved, you are advised to place all migration-related code in a separate `migrate_to_ascend/` folder to physically decouple the source code (the original model code) from the migration code (the NPU adaptation code):

```shell
my_model/                          ← Source Code
├── configs/                         Not modified at all
├── projects/
│   ├── models/
│   └── ops/
├── tools/
│   ├── train.py                     Original training script
│   └── test.py
│
├── migrate_to_ascend/             ← Migration Code
│   ├── patch.py                     Patch definitions and patcher configuration
│   ├── train.py                     Ascend training entry (based on the original train.py, with patcher code added at the top)
│   ├── test.py                      Ascend test entry (based on the original test.py, with patcher code added at the top)
│   ├── train_8p.sh                  8-device distributed training script
│   └── requirements.txt             Ascend environment dependencies
│
├── README.md
└── setup.py
```

Advantages of this organization:

| Advantage | Description |
|------|------|
| **Zero intrusion** | No file in the `my_model/` directory is modified. |
| **One-click migration** | Copy the `migrate_to_ascend/` folder into the open-source model repository and it runs directly. |
| **Dual-stack coexistence** | The same repository and the same branch can support both CUDA and Ascend environments at the same time. |
| **Independent management** | Version control of the migration code does not interfere with the original model code. |

**Training Entry Example** (`migrate_to_ascend/train.py`):

```python
from mx_driving.patcher import default_patcher
from migrate_to_ascend.patch import configure_patcher

configure_patcher(default_patcher)
default_patcher.apply()

from tools.train import main
main()
```

For real project references, see the `migrate_to_ascend/` directories of [DiffusionDrive](../../../model_examples/DiffusionDrive/README.md) and [PanoOcc](../../../model_examples/PanoOcc/README.md).

## Next Steps: Advanced Feature Entry Points

After integration is complete, you can enable the following supporting capabilities as needed. For parameter descriptions and implementation principles of each feature, see [One-Click Patcher (Feature Details)](./patcher_features.md):

| Feature | One-Sentence Description | Feature Details |
|------|-----------|----------|
| Performance collection `with_profiling` | Collects NPU performance data in the training loop | [with_profiling: Performance Profiling](./patcher_features.md#with_profiling-performance-profiling) |
| Precision collection `with_precision_debugger` | Integrates msprobe to collect API and Module precision data | [with_precision_debugger: Precision Collection](./patcher_features.md#with_precision_debugger-precision-collection) |
| Early training stop `brake_at` | Stops training at a specified step, for debugging or performance testing | [brake_at: Early Training Stop](./patcher_features.md#brake_at-early-training-stop) |
| NPU internal format `allow_internal_format` | Allows the NPU internal data layout, which may improve performance but requires precision verification | [allow_internal_format: NPU Internal Format Control](./patcher_features.md#allow_internal_format-npu-internal-format-control) |
| Logging configuration | Four-level logging control and distributed rank filtering | [Logging Configuration](./patcher_features.md#logging-configuration) |
| Patch status view `print_info` | Views the patch application status and code differences | [Patch Status View](./patcher_features.md#patch-status-view) |

## Troubleshooting

| Problem | Troubleshooting Point |
|------|----------|
| The patch does not take effect | Check whether `apply()` is called before the target module is imported (see the timing requirement in [How Patches Take Effect (Execution Process)](#how-patches-take-effect-execution-process)) |
| `replace_import` does not take effect | The target module may have already entered `sys.modules`. This API skips modules that are already imported and emits a warning |
| A custom patch is not applied | Confirm that `Patch.name` is unique and has not been disabled with `disable()`. Check whether `precheck` returns `False` |
| Precision anomalies | Confirm that `allow_internal_format` is enabled only after functional verification passes. Re-verify precision after you replace operators |

> For further troubleshooting, see [One-Click Patcher (Feature Details): Usage Notes](./patcher_features.md#usage-notes).
