# One-Click Patcher (Feature Details)

This document provides a detailed description of the underlying logic, implementation principles, and interfaces of each One-Click Patcher feature, including feature classification, parameter descriptions, code examples, and usage notes.

> This document focuses on the detailed configuration of each feature. For the basic concepts and a quick start, see [One-Click Patcher (Quick Start)](./patcher.md). This document assumes that you already understand the basic usage of `default_patcher`.

## Relationship to the Quick Start Document

| Document | Positioning | Scope | Intended Readers |
|------|------|----------|----------|
| [One-Click Patcher (Quick Start)](./patcher.md) | Quick start | What Patcher is, why to use it, basic usage of `default_patcher`, core concepts (`AtomicPatch`/`Patch`/`Patcher`), the predefined patch list, and migration code organization | First-time users who need to get up and running quickly |
| This document (Feature Details) | Feature reference | The underlying logic, implementation principles, and interface specifics of each feature, including parameters, examples, notes, and usage guidance | Users who need in-depth configuration or troubleshooting |

> The two documents are complementary. `patcher.md` answers "how to get started", while this document answers "how to configure each feature and why it is implemented this way". When you reference feature details, you are advised to point to the corresponding section of this document first.

## Feature Overview

### Functional Domains

Patcher features fall into three domains by responsibility:

| Domain | Features | Problem Solved |
|--------|------|-----------|
| Import control | `skip_import`, `replace_import`, `inject_import` | CUDA dependencies, missing modules, and missing exports during the import stage of a model |
| Patch mechanism | `AtomicPatch`, `Patch`, `RegistryPatch`, and patch parameters | Function and class replacement at runtime |
| Utility tools | Version detection, performance profiling, precision collection, early training stop, logging, status view, and so on | Supporting capabilities for migration and tuning |

The architecture layers are as follows:

<img src="./figures/patcher_feature_structure.png" alt="Patcher layered architecture diagram" width="100%">

### Reading Guide

| Scenario | Recommended Sections |
|----------|----------|
| Quickly integrate a model | [Import Control](#import-control) → [Quick Model Integration](#quick-model-integration) |
| Troubleshoot a patch that does not take effect | [Patch Parameters](#patch-parameters-aliases-precheck-runtime_check) → [Usage Notes](#usage-notes) |
| Deeply customize a patch | [Patch Units](#patch-units), [Lazy Imports and Function Wrapping](#lazy-imports-and-function-wrapping-with_imports-target_wrapper-replacement_wrapper) → [Advanced Usage](#advanced-usage) |
| Supporting capabilities for migration and tuning | [Utility Tools](#utility-tools) |

## Import Control

Import control solves three common problems that occur during the **import stage** of a model. Each problem maps to one API, as shown in the following table:

| Common Problem During the Import Stage | Corresponding API |
|-----|-----------|
| A CUDA-specific module does not exist in the current environment | [`skip_import()`](#skip_import-skipping-unavailable-modules) |
| The original module itself should be taken over as a whole by another module | [`replace_import()`](#replace_import-replacing-module-imports) |
| The parent module omits a class or function, which makes `from pkg import Name` fail | [`inject_import()`](#inject_import-injecting-missing-imports) |

### `skip_import`: Skipping Unavailable Modules

**Purpose**: When you run an open-source model and encounter a `ModuleNotFoundError` whose module belongs to the CUDA ecosystem, such as `flash_attn` or `torch_scatter`, and the module does not exist in the Ascend environment and does not need to be installed, you can use `skip_import` to skip these unavailable modules. Imports of unavailable modules may be scattered across multiple files in the model code. If you delete them one by one, you modify the original code. `skip_import` can intercept these import requests without changing the source code and return harmless stub objects, which reduces intrusive modification of the original code.

**Syntax**: `patcher.skip_import("source")`, where `source` is the unavailable module.

**Behavior**: Imports of the skipped module and all its submodules succeed, but the returned value is a stub object. Attribute access returns another stub, and function calls return `None`.

**Example**:

```python
patcher.skip_import("flash_attn", "torch_scatter")

# The following imports now succeed without errors:
from flash_attn.flash_attn_interface import flash_attn_func  # -> Stub
from flash_attn.any.deep.path import anything                # -> Stub
import torch_scatter                                          # -> Stub
```

For more detailed usage examples, see the [DiffusionDrive model](../../../model_examples/DiffusionDrive/README.md) and the [PanoOcc model](../../../model_examples/PanoOcc/README.md).

**Notes**:

- This API applies only to modules that are imported but whose original implementation is never reached at runtime.
- If downstream logic depends on the computing capability provided by the module, `skip_import()` only lets the import pass. It does not supply the missing functionality. In that case, you should use `replace_import()` instead.

### `replace_import`: Replacing Module Imports

**Purpose**: This API replaces a CUDA operator module with an NPU implementation. Unlike `skip_import`, the module replaced by `replace_import` provides a real, usable implementation.

**Syntax**: `replace_import(source, target)`, where `target` is the replacement module for `source`. Three usages are supported:

| Usage | Syntax | Applicable Scenario |
|------|------|----------|
| Full-module replacement | replace_import("old.module", "new.module") | Default recommendation, most direct |
| Export table only | replace_import("old.module", replace_with.module(...)) | Replace only part of the exports (advanced usage) |
| Use one module as a template and override its exports | replace_import("old.module", replace_with.module("new.module", ...)) | Inherit a template and override specific exports (advanced usage) |

**Behavior**:

- `replace_import()` prefers to preserve the real parent package and namespace package. It no longer pollutes the parent package with an empty stub. Both `import pkg.mod` and `from pkg import mod` are supported paths.
- If the target module already exists in `sys.modules`, `replace_import()` skips it and emits a warning. This is the most common reason it appears ineffective.
- When you use `base_module` or `replace_with.module("new.module")`, the stand-in module is a **snapshot copy** of the exports from the source module with `exports` overrides layered on top. It is not a live proxy to the original module.

**Example**:

```python
# Option 1: Replace with another module entirely (the default recommendation)
patcher.replace_import("cuda_ops.special_op", "mx_driving.npu_ops")

# Option 2: Replace specific exports in a module
# When code runs from projects.ops.cuda_op import MyFunction, it gets NPUImpl
from mx_driving.patcher import replace_with

patcher.replace_import(
    "projects.ops.cuda_op",
    replace_with.module(
        MyFunction=NPUImpl,
        AnotherFunc=NPUAnotherImpl,
    ),
)

# Option 3: Use another module as a template and override specific exports
patcher.replace_import(
    "old.module",
    replace_with.module("new.module", SpecialFunc=custom_impl),
)
```

Compatible syntax (this syntax is not recommended. Use option 1, option 2, or option 3 instead):

```python
patcher.replace_import("projects.ops.cuda_op", MyFunction=NPUImpl)
patcher.replace_import("old.module", base_module="new.module", exports={"SpecialFunc": custom_impl})
```

For more detailed usage examples, see the [DiffusionDrive model](../../../model_examples/DiffusionDrive/README.md).

**Notes**

- The problem occurs at the module import boundary, not after a function has already been imported successfully.

```python
# Correct: call replace_import first, then import the target module
patcher.replace_import("pkg.cuda_op", "pkg.npu_op")
from pkg.cuda_op import run

# Counterexample: the target module is already in sys.modules, so replace_import has no effect
from pkg.cuda_op import run
patcher.replace_import("pkg.cuda_op", "pkg.npu_op")
```

- Downstream code consumes the module exports through `from pkg.cuda_op import MyKernel`.

> [!NOTE]
>
> If what you actually need is "the module can import fine, and only a certain function or class needs a different implementation", prefer `AtomicPatch()` (see [Patch Units](#patch-units)). Its semantics are more direct.

**Implementation Principle for Replacing Part of the Exports**:

```python
from mx_driving.patcher import replace_with

patcher.replace_import(
    "pkg.cuda_op",
    replace_with.module(MyKernel=MyNpuKernel),
)
```

This usage does not patch the `pkg.cuda_op.MyKernel` attribute. Instead, it works as follows:

1. Create a new stand-in module, `pkg.cuda_op`.
2. Attach exports such as `MyKernel=MyNpuKernel` to the stand-in module.
3. When code later runs `import pkg.cuda_op` or `from pkg.cuda_op import MyKernel`, it receives the exports from the stand-in module.

From an implementation perspective, this usage is equivalent to:

```python
# User code
from pkg.cuda_op import MyKernel

# What replace_import does not do:
# pkg.cuda_op.MyKernel = MyNpuKernel
#
# Instead, it is more like this:
# fake_module = ModuleType("pkg.cuda_op")
# fake_module.MyKernel = MyNpuKernel
# sys.modules["pkg.cuda_op"] = fake_module
```

### `inject_import`: Injecting Missing Imports

**Purpose**: An open-source model omits some imports itself, for example a class is not exported in `__init__.py`, which causes an `ImportError` at runtime. `inject_import` can fix the problem without modifying the model code.

**Syntax**: `inject_import(source, name, target)`, which means "inject `name` from the `source` module into the exports of the `target` module".

**Behavior**:

- `inject_import()` runs immediately when called. It does not wait for `apply()`.
- If the target module already has an attribute with the same name, it does not overwrite the original value.
- If the target module defines `__all__`, the injected name is added to `__all__` whenever possible.

**Example**:

```python
# Scenario: MyClass is defined in a.b.c, but the __init__.py file of a.b forgets to export it
# This makes from a.b import MyClass fail
patcher.inject_import("a.b.c", "MyClass", "a.b")
# After the fix: from a.b import MyClass works

# Scenario: NPU migration needs to add extra classes to the target module
patcher.inject_import(
    "mx_driving.npu_ops",        # Source module where the class is defined
    "NPUSpecialOp",              # Name to inject
    "projects.ops",              # Target module to inject into
)
```

For more detailed usage examples, see the [DiffusionDrive model](../../../model_examples/DiffusionDrive/README.md).

## Patch Mechanism

The patch mechanism contains three subdomains: patch units, patch parameters, and lazy imports and function wrapping.

### Patch Units

There are three patch units, ordered from finest to coarsest granularity:

| Patch Unit | Purpose | Typical Scenario |
|----------|------|----------|
| AtomicPatch | Performs a single `target` → `replacement` substitution. This is the smallest patch unit | Replace a single function or class |
| Patch | Groups multiple related `AtomicPatch` instances together | Deep-learning operators often need both a forward and a backward method replaced |
| RegistryPatch | Registers a class with the `mmcv`/`mmengine` Registry | Register optimizer hooks, operators, and so on |

**`AtomicPatch`**:

Syntax:

```python
# Minimal form: specify the target path and the replacement function
AtomicPatch("mmcv.ops.func", npu_func)

# Replacement in string form (lazy resolution to avoid circular imports)
AtomicPatch("module.func", "mx_driving.ops.npu_func")
```

For the full parameter list, see [Patch Parameter Quick Reference](#patch-parameter-quick-reference):

```python
AtomicPatch(
    target="mmcv.ops.msda.forward",     # Original attribute path to replace
    replacement=npu_forward,             # Replacement implementation (must provide at least one of replacement and target_wrapper)
    aliases=["mmcv.ops.MSDA.forward"],   # List of alias paths
    precheck=lambda: mmcv_version.is_v2x,  # Check before applying
    runtime_check=check_dtype,           # Runtime condition dispatch
    target_wrapper=wrap_fn,              # Wrap the original function
    replacement_wrapper=add_logging,     # Wrap the replacement
)
```

**`Patch`**:

Syntax:

```python
from mx_driving.patcher import Patch, AtomicPatch
from mx_driving.patcher.patch import with_imports

class MyOpPatch(Patch):
    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch("module.Op.forward", cls._forward),
            AtomicPatch("module.Op.backward", cls._backward),
        ]

    @staticmethod
    @with_imports(("torch_npu", "npu_op"))
    def _forward(ctx, x):
        return npu_op(x)  # noqa: F821

    @staticmethod
    def _backward(ctx, grad):
        return grad
```

Additional notes on `Patch`:

- `Patch.name` is optional. If you do not define it explicitly, the class name is used by default. For example, the default name in the preceding example is `MyOpPatch`.
- If you need a stable external identifier, you are advised to define `name` explicitly, for example when a patch can be disabled by user configuration, must migrate across versions, or must align with `legacy_name`.
- `patcher.disable()` accepts three kinds of arguments: a string name, a `Patch` class, or a patch instance. The recommended form is `patcher.disable(MyOpPatch)`.

**`RegistryPatch`**:

Syntax:

```python
from mx_driving.patcher import RegistryPatch

RegistryPatch(
    "mmcv.runner.HOOKS",      # Registry path
    MyOptimizerHook,          # Class to register
    name="OptimizerHook",     # Registration name
    force=True,               # Force overwrite of an existing registration
)
```

### Patch Parameters: `aliases`, `precheck`, `runtime_check`

The three parameters control "which paths to replace", "whether to apply the patch", and "whether to use the replacement implementation".

**`aliases`: Handling Module Re-Exports**

**Purpose**: You wrote an `AtomicPatch` for a certain target, but the patch did not take effect. This is usually because the open-source model imports the target through `from ... import ...`, `import ... as ...`, or an `__init__.py` re-export, which means the target exists under multiple paths. If the model code uses an alias path rather than the original definition path, replacing only the original path is not enough. In that case, use `aliases` to specify all alias paths for the target.

**Example**:

```python
# Example: the __init__.py of mmcv.ops contains
# from .multi_scale_deform_attn import MultiScaleDeformableAttnFunction
# This gives the same class two access paths

AtomicPatch(
    # Original definition path of the target
    "mmcv.ops.multi_scale_deform_attn.MultiScaleDeformableAttnFunction.forward",
    npu_forward,
    aliases=[
        # Alias path after the target is re-exported through __init__.py
        "mmcv.ops.MultiScaleDeformableAttnFunction.forward",
    ],
)
```

**`precheck`: Pre-Application Checks**

**Purpose**: This runs when `patcher.apply()` is called. If it returns `False`, the patch is skipped and no replacement occurs. It is commonly used for version constraints.

<img src="./figures/patcher_apply_check.png" alt="Patcher pre-application condition check" width="40%">

**Example**:

```python
from mx_driving.patcher import mmcv_version

AtomicPatch(
    "mmcv.ops.msda.forward",
    npu_forward,
    precheck=lambda: mmcv_version.is_v2x,  # Apply only for mmcv 2.x
)
```

**`runtime_check`: Runtime Condition Dispatch**

**Purpose**: This runs every time a patched function is called. It dynamically chooses whether to call the replacement function (the NPU implementation) or the original function. The parameters must match those of the target function.

<img src="./figures/patcher_replace_check.png" alt="Patcher runtime condition dispatch" width="45%">

**Example**:

```python
def check_fp32(input_tensor, weight, bias=None):
    """Use the NPU optimization only for FP32 tensors."""
    return input_tensor.dtype == torch.float32

AtomicPatch(
    "module.conv",
    npu_conv,
    runtime_check=check_fp32,
)
```

### Lazy Imports and Function Wrapping: `with_imports`, `target_wrapper`, `replacement_wrapper`

**`with_imports`: Lazy Import Decorator**

**Purpose**: When you write a replacement function, you usually need to import NPU-related modules such as `torch_npu`. Writing `import` statements directly inside the function body creates three problems:

- **Circular import**: The module that defines the replacement function imports the target module during import time, which may trigger an `ImportError`.
- **Lazy import**: Some modules can only be imported at a specific time, such as after `apply()` runs. Importing them at the top of the module fails.
- **Inconsistent code style**: If you put `import` statements inside the function body, the replacement function looks noticeably different from the original function, which hurts readability.

`with_imports` declares dependencies through a decorator and performs the imports when the function is called for the first time, injecting them into the global namespace of the function. This keeps the style of the replacement function consistent with that of the original function.

**Syntax**:

```python
from mx_driving.patcher.patch import with_imports

@with_imports(
    "module_name",                    # Import the entire module: import module_name
    ("module", "attr"),               # Import from a module: from module import attr
    ("module", "attr", "alias"),      # Import with an alias: from module import attr as alias
)
def my_function():
    pass
```

**Examples**:

```python
# String form: import the entire module
@with_imports("torch_npu", "math")
def forward(x, sigma):
    return torch_npu.npu_exp(x) * math.sqrt(sigma)  # noqa: F821

# Tuple form: import a specific name from a module
@with_imports(("torch_npu", "npu_fusion_attention"))
def attention(q, k, v):
    return npu_fusion_attention(q, k, v, head_num=8)  # noqa: F821

# Import with an alias
@with_imports(("torch_npu.npu_ops", "npu_matmul", "matmul"))
def compute(a, b):
    return matmul(a, b)  # noqa: F821

# Mixed form
@with_imports(
    "math",
    ("torch_npu", "npu_fusion_attention"),
    ("module.constants", "SCALE_FACTOR"),
)
def _forward(self, q, k, v):
    return npu_fusion_attention(q, k, v) * SCALE_FACTOR  # noqa: F821

# Use an @ expression to add a lazy decorator to the replacement
@with_imports(
    ("torch", "no_grad"),
    "@no_grad()",
)
def inference(x):
    return x
```

> The `# noqa: F821` comment suppresses IDE and lint warnings about undefined variables, because these variables are injected at runtime.

**Notes**:

- `@with_imports` must be placed after `@staticmethod` or `@classmethod`, that is, closer to the function definition.
- Do not stack multiple layers of `@with_imports` on the same function. The current implementation emits a warning, and you are advised to merge them into a single decorator call.
- The `apply_decorators` parameter is still supported, but new code is better off using the `@decorator_expr` form, which is closer to ordinary Python decorators.

**`target_wrapper`: Original Function Wrapper**

**Purpose**: This adds logic on top of the original function, such as synchronization or logging, rather than replacing it completely. When you use it, **do not provide `replacement`**.

```python
def add_stream_sync(original):
    def wrapper(self, *args, **kwargs):
        import torch_npu
        torch_npu.npu.synchronize()
        result = original(self, *args, **kwargs)
        torch_npu.npu.synchronize()
        return result
    return wrapper

AtomicPatch("model.Module.forward", target_wrapper=add_stream_sync)
```

> [!NOTE]
>
> If you provide both `replacement` and `target_wrapper`, `replacement` takes precedence and `target_wrapper` does not take effect.

**`replacement_wrapper`: Replacement Function Wrapper**

**Purpose**: This adds extra wrapping to the replacement function, such as logging or timing. A comparison with `target_wrapper`:

| Comparison | `target_wrapper` | `replacement_wrapper` |
| ---- | -------------- | ------------------- |
| Wrapped object | Original function | Replacement function |
| Can access the original function | Yes, passed as an argument | No |

```python
def add_logging(func):
    def wrapper(*args, **kwargs):
        print("calling npu_func")
        return func(*args, **kwargs)
    return wrapper

AtomicPatch("module.func", npu_func, replacement_wrapper=add_logging)
```

### Patch Parameter Quick Reference

| Parameter | Purpose | When to Use |
|------|------|----------|
| target | Original attribute path to replace | Required |
| replacement | Replacement implementation (a function or a string path) | Provide at least one of `replacement` and `target_wrapper` |
| aliases | List of alias paths for the target | When the target is re-exported through `__init__.py` and so on |
| precheck | Pre-application condition check. If it returns `False`, the patch is skipped | When conditional application is required, such as version constraints |
| runtime_check | Runtime condition dispatch that dynamically selects the replacement or the original function | When the implementation must be selected according to input conditions |
| target_wrapper | Wraps the original function | When you add logic on top of the original function |
| replacement_wrapper | Wraps the replacement function | When you add logging, timing, and so on to the replacement implementation |

## Utility Tools

### Version Detection

When you write `precheck`, you often need to inspect the version of a dependency library. The framework provides convenient version-detection utilities:

```python
from mx_driving.patcher import mmcv_version
from mx_driving.patcher.version import get_version, check_version

# mmcv version detection
if mmcv_version.is_v1x:
    print("mmcv 1.x detected")
if mmcv_version.is_v2x:
    print("mmcv 2.x detected")
if mmcv_version.has_mmcv:
    print(f"mmcv version: {mmcv_version.version}")

# General version detection
torch_version = get_version("torch")  # Returns the version string, such as "2.1.0"
is_torch_2x = check_version("torch", major=2)  # Check the major version number
is_torch_2_1 = check_version("torch", major=2, minor=1)  # Check the major and minor version numbers
```

Common usage (apply different patches according to the mmcv version):

```python
AtomicPatch(
    "mmcv.ops.msda.forward",
    npu_forward_v2,
    precheck=lambda: mmcv_version.is_v2x,
)

AtomicPatch(
    "mmcv.ops.msda.forward",
    npu_forward_v1,
    precheck=lambda: mmcv_version.is_v1x,
)
```

### `with_profiling`: Performance Profiling

Collect NPU performance data during the training loop and generate a profiling report.

```python
patcher.with_profiling(
    "/output/prof",    # Output directory
    level=1,           # 0 = minimum, 1 = NPU + CPU, 2 = include call stacks
    skip_first=100,    # Skip the first N iterations
    wait=1,            # Number of iterations to wait before recording
    warmup=5,          # Number of warmup iterations
    active=10,         # Number of iterations during which data is recorded
    repeat=2,          # Number of times to repeat the whole process
)
```

**Total Iterations** = `skip_first + (wait + warmup + active) × (repeat + 1)`.

### `with_precision_debugger`: Precision Collection

Integrate the msprobe PrecisionDebugger through a lightweight step adapter to collect precision comparison data without replacing the training loop of the framework. The automatic injection scope is the same as that of `with_profiling()`: currently, the adapted mmcv 1.x Runner and MMEngine TrainLoop are supported. A pure-PyTorch custom `for` loop is not wrapped automatically by Patcher.

First install the optional dependency that matches your current CANN, PyTorch, and TorchNPU versions:

```bash
python -m pip install mindstudio-probe
```

```python
patcher.with_precision_debugger(
    dump_path="./msprobe_dump",
    task="statistics",
    level="L1",
    step=[0],
    rank=[],
    seed=1234,
    seed_mode=True,
)
```

Parameters:

- `config_path`: Optional path to the msprobe `config.json`. If you do not pass it, the direct parameter mode is used.
- `dump_path`: Required in the direct parameter mode. It specifies the output directory for the collection results.
- `task`: Defaults to `statistics`. The current implementation accepts `statistics`, `tensor`, `acc_check`, `nan_check`, `structure`, `diff_check`, and `exception_dump`.
- `level`: Defaults to `L1`, and `L1` or `mix` is commonly used. `L0` and `mix` require a model, which Patcher passes in automatically in the supported mmcv and mmengine training loops.
- `step`: Defaults to `[]`. You are advised to limit it to `[0]` or a small number of steps at first.
- `rank`: Defaults to `[]`. For multi-device training, you can configure `[0, "1-3"]`.
- `async_dump`, `dump_enable`, `extra_info`, `precision`, `risk_level`, and `custom_op_namespaces`: Passed through as fields of the msprobe configuration.
- `scope`, `api_list`, `data_mode`, `summary_mode`, and `tensor_list`: Written into the section corresponding to the current `task`. `api_list` corresponds to the `list` field in the configuration.
- `seed`: If you pass it, `msprobe.pytorch.seed_all` is called at the beginning of `apply()`, before all patches, model weight initialization, and dataloader construction.
- `seed_mode`: `mode` parameter passed to `seed_all`. Defaults to `True`.

PrecisionDebugger is always instantiated at the end of `apply()`, after all patches take effect. msprobe wraps the torch APIs it supports at instantiation time. Therefore, `apply()` should run before the project code binds direct references such as `from torch import matmul`.

Typical training entry point:

```python
from mx_driving.patcher import default_patcher
from migrate_to_ascend.patch import configure_patcher

configure_patcher(default_patcher)
default_patcher.with_precision_debugger(
    dump_path="./msprobe_dump",
    task="statistics",
    level="mix",
    step=[0],
    rank=[],
    seed=1234,
).apply()

from tools.train import main
main()
```

If a project module caches a class or function that Patcher will replace at import or build time, let Patcher take effect first, then import the project module and build the model. The scenario in BEVFusion that caches a type through `from mmcv.ops import SparseConvTensor` has been verified. Whether the registry is used is not a criterion by itself. When you use the builder context, put the related project imports, model construction, and training inside the context:

```python
builder = PatcherBuilder().with_precision_debugger(
    dump_path="./msprobe_dump",
    step=[0],
    rank=[],
)

with builder.build():
    import projects.my_model
    model = build_model()
    train(model)
```

If you already have an msprobe configuration file, you can also use the `config_path` mode:

```python
default_patcher.with_precision_debugger("./config.json", seed=1234).apply()
```

> [!NOTE]
> Do not mix the `config_path` mode and the direct parameter mode. After you pass `config_path`, write the other msprobe configuration fields in the configuration file.

Minimal `statistics` configuration file example:

```json
{
  "task": "statistics",
  "dump_path": "./msprobe_dump",
  "rank": [],
  "step": [0],
  "level": "L1",
  "async_dump": false,
  "extra_info": true,
  "statistics": {
    "scope": [],
    "list": [],
    "tensor_list": [],
    "data_mode": ["all"],
    "summary_mode": "statistics"
  }
}
```

Notes:

- `dump_path` is a required field in the configuration file. It specifies the output directory for the collection results.
- For single-device training, you are advised to set `rank` to `[]`.
- `step` can be an empty list, or you can configure a single step or a range string, such as `[0, 1, "4-6"]`.
- For multi-device training, you can specify the collection scope through `rank`, such as `[0, "1-3"]`.
- Patcher performs only basic configuration validation. msprobe handles the full semantics.
- When it is enabled, `start(model)`, `stop()`, and `step()` are called before and after training iterations. The model is passed in automatically by the supported mmcv and mmengine training loops. If the training framework does not expose the model object, the call falls back to `start()`.
- A pure-PyTorch custom loop has no runner or model convention. After `apply()`, you can obtain the same controller through `patcher.precision_debugger` and call `start(model)`, `stop()`, and `step()` yourself.
- When it is disabled by default, msprobe is not imported. Therefore, the original training process is unaffected. When it is enabled, the import and instantiation of msprobe both complete inside `apply()`. A missing dependency or an invalid configuration raises an error directly at `apply()`.

When you collect per-layer model data, the meanings of `level` are as follows:

- `L0`: Collects module-level data of `torch.nn.Module`, which requires passing in the model. Patcher handles it automatically.
- `L1`: Collects API-level data without the model hierarchy.
- `mix`: Collects both module-level and API-level data, which is suitable for layer-by-layer localization.

You are advised to run one step with `statistics + mix` first to obtain the module names:

```python
patcher.with_precision_debugger(
    dump_path="./msprobe_dump",
    task="statistics",
    level="mix",
    step=[0],
    rank=[],
    data_mode=["all"],
    summary_mode="statistics",
)
```

If you want to collect only a few layers, fill the module names from `dump.json` or `construct.json` into `api_list`:

```python
patcher.with_precision_debugger(
    dump_path="./msprobe_dump",
    task="statistics",
    level="mix",
    step=[0],
    rank=[],
    api_list=["Module.module.backbone.layer1.0.Conv2d.forward.0"],
    data_mode=["all"],
    summary_mode="statistics",
)
```

The second `module` in `Module.module...` usually comes from DDP or DataParallel wrapping. The actual name is determined by the files generated during the first collection. For real tensor data, you can use `task="tensor"`, but you are advised to limit `step`, `rank`, `scope`, or `api_list` to avoid writing excessive data to the drive.

Collection result verification:

```text
msprobe_dump/
└── step0/
    └── proc<pid>/ or rank<id>/
        ├── dump.json
        ├── stack.json
        └── construct.json
```

- The presence of `dump.json` indicates that the current step has generated a collection result that can be used for a subsequent comparison.
- Whether `stack.json` and `construct.json` are generated depends on `extra_info`, `level`, and the msprobe version.
- For first-time verification, you are advised to collect only a few steps and ranks to avoid writing excessive data to the drive.

The current real-NPU end-to-end verification scope is single-device `statistics + L1 + step=[0]`. The `tensor` and `mix` tasks, multi-device rank filtering, and combinations with profiling or brake have not yet completed real-NPU end-to-end verification. The following chained configuration interface is already implemented, but you should verify each combination separately in the target environment before formal use:

```python
(
    patcher
    .with_profiling("./prof", level=1)
    .with_precision_debugger(dump_path="./msprobe_dump", step=[0])
    .brake_at(2)
)
```

### `brake_at`: Early Training Stop

Stop training at a specified step for debugging or performance testing.

```python
patcher.brake_at(1000)  # Stop at step 1000
```

### `allow_internal_format`: NPU Internal Format Control

NPU internal format is a data-layout optimization for Ascend NPU. It may improve the performance of some operators, but it may also introduce accuracy issues in some scenarios.

- **Default behavior**: Disable the internal format to ensure maximum compatibility.

```python
patcher.allow_internal_format()       # Enable it. It may improve performance, but you need to verify accuracy
patcher.disallow_internal_format()    # Disable it. This is the default
```

- **Recommendation**: Keep the default during the first migration. Try enabling it only after functionality verification passes.

### Logging Configuration

Logging currently has four layers of control. It is best to understand them separately:

| Layer | Interface | Purpose |
|------|------|------|
| Logger level | `set_patcher_log_level()`/`patcher_logger.set_level()` | Determines the lowest level that is emitted |
| Event action | configure_patcher_logging(on_apply=..., ...) | Determines whether each event is logged, muted, raised as an exception, or exits the process |
| Summary configuration | patcher_logger.configure_summary(...) | Controls the summary output level and the displayed sections after `apply()` ends |
| Rank filtering | patcher_logger.set_rank_from_env() | In distributed training, only rank 0 prints logs and the summary by default. `exception` and `exit` still run on every rank |

Example:

```python
from mx_driving.patcher import configure_patcher_logging, set_patcher_log_level, patcher_logger
import logging

# Strict mode: fail by raising an exception
configure_patcher_logging(
    on_apply="info",        # Patch applied successfully
    on_skip="warning",      # Patch skipped
    on_fail="exception",    # Patch application failed -> raise PatchError
    on_error="exception",   # Unexpected error -> raise PatchError
)

# Quiet mode
configure_patcher_logging(
    on_apply="debug",
    on_skip="silent",       # Do not log
    on_fail="warning",
    on_error="error",
)

# Summary configuration is independent
patcher_logger.configure_summary(
    level=logging.INFO,
    show_applied=True,
    show_skipped=False,
    show_failed=True,
)

# The logger level affects both immediate logs and the summary
set_patcher_log_level(logging.INFO)
```

The optional values of `configure_patcher_logging()` are essentially **event actions** rather than log levels:

- `"debug"`, `"info"`, `"warning"`, and `"error"`: Log at the corresponding level.
- `"exception"`: Raise `PatchError`.
- `"exit"`: Log the error and terminate the program.
- `"silent"`: Stay completely silent, and by default also hide the corresponding section in the summary.

In distributed training, logs are automatically limited to rank 0 only:

```python
from mx_driving.patcher import patcher_logger
patcher_logger.set_rank_from_env()  # Detect automatically from environment variables
```

Notes:

- `apply()` does not directly `print()` each item by default. Instead, it buffers the results and then emits a layered summary through the logger.
- Because the summary also goes through the logger, `set_patcher_log_level(logging.WARNING)` affects whether the summary is visible as well.

### Patch Status View

```python
patcher.print_info()            # View the patch application status
patcher.print_info(diff=True)   # Include code diffs. This can produce a large amount of output and is useful for debugging
```

Example output:

```text
======================================================================
  MX-DRIVING PATCHER SUMMARY
======================================================================
  Applied Patches:
    [mmcv] (2.1.0)
      multi_scale_deformable_attention:
        + mmcv.ops.msda.forward
        + mmcv.ops.msda.backward
  Skipped Patches:
    [mmcv] (2.1.0)
      deform_conv:
        ~ mmcv.ops.dc.forward (precheck failed)
======================================================================
```

## Usage Guidance

### Quick Model Integration

Integrate the default patch at the very top of `train.py` and add custom configuration:

```python
# At the very top of train.py
from mx_driving.patcher import default_patcher, Patch, AtomicPatch, replace_with
from mx_driving.patcher.patch import with_imports

# Skip a non-existent module
default_patcher.skip_import("cuda_extension")

# Replace the entire CUDA module entry
default_patcher.replace_import("my_model.ops.cuda_impl", "my_model.ops.npu_impl")

# Or replace only specific exports in the original module
default_patcher.replace_import(
    "my_model.ops.special",
    replace_with.module(SpecialKernel=my_npu_kernel),
)

# Use with_imports to delay dependency imports
class CustomOpPatch(Patch):
    name = "custom_op"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch("my_model.ops.custom_op", cls._npu_op),
        ]

    @staticmethod
    @with_imports(("torch_npu", "npu_add"))  # Delay the import to avoid circular dependencies
    def _npu_op(x, y):
        return npu_add(x, y)  # noqa: F821

default_patcher.add(CustomOpPatch)
default_patcher.apply()

# Normal imports and training afterward
import torch
from my_model import Model

model = Model()
```

### Complete Migration Configuration Example

```python
# migrate_to_ascend/patch.py
"""DiffusionDrive model NPU migration configuration."""
from mx_driving.patcher import Patcher, Patch, AtomicPatch, replace_with
from mx_driving.patcher.patch import with_imports

# CUDA-specific modules to skip
SKIP_MODULES = ["flash_attn", "torch_scatter"]

# Missing imports to inject
INJECT_IMPORTS = [
    ("projects.mmdet3d_plugin.models.sparsedrive_v1", "V1SparseDrive", "projects.mmdet3d_plugin.models"),
]

class FlashAttentionPatch(Patch):
    """Flash Attention NPU implementation."""
    name = "flash_attention_npu"

    @classmethod
    def patches(cls, options=None):
        return [
            AtomicPatch(
                "projects.mmdet3d_plugin.models.attention.FlashAttention.forward",
                cls._forward,
            ),
        ]

    @staticmethod
    @with_imports(("torch_npu", "npu_fusion_attention"))
    def _forward(self, q, k, v, causal=False, key_padding_mask=None):
        scale = self.softmax_scale or (q.shape[-1]) ** (-0.5)
        output = npu_fusion_attention(  # noqa: F821
            q, k, v, q.shape[-2],
            input_layout="BSND",
            scale=scale,
        )[0]
        return output, None


class DeformableAggregationWrapper:
    """Redirect the CUDA implementation to the NPU implementation in mx_driving."""
    @staticmethod
    def apply(*args, **kwargs):
        import mx_driving
        return mx_driving.deformable_aggregation(*args, **kwargs)


def configure_patcher(patcher: Patcher, performance: bool = False) -> Patcher:
    """Configure the Patcher for the DiffusionDrive model."""
    patcher.skip_import(*SKIP_MODULES)

    patcher.replace_import(
        "projects.mmdet3d_plugin.ops.deformable_aggregation",
        replace_with.module(DeformableAggregationFunction=DeformableAggregationWrapper),
    )

    for source, name, target in INJECT_IMPORTS:
        patcher.inject_import(source, name, target)

    patcher.add(FlashAttentionPatch)

    if performance:
        patcher.brake_at(1000)

    return patcher
```

Entry point:

```python
from mx_driving.patcher import default_patcher
from migrate_to_ascend.patch import configure_patcher

configure_patcher(default_patcher)
default_patcher.apply()

from tools.train import main
main()
```

Chained calls:

```python
(default_patcher
    .skip_import("flash_attn", "torch_scatter")
    .add(MyPatch)
    .with_profiling("/prof", level=1)
    .brake_at(500)
    .apply())
```

### Advanced Usage

**Custom Patcher (Without `default_patcher`)**

When you need full control over the patch list, you can create a standalone `Patcher`:

```python
from mx_driving.patcher import Patcher, MultiScaleDeformableAttention

patcher = Patcher()
patcher.add(MultiScaleDeformableAttention)  # Add only the patches you need
patcher.add(MyCustomPatch)
patcher.apply()
```

## Usage Notes

### Call Order

Import control and patch configuration must come before `apply()`, and import control must come before the target import:

```python
# Correct order
patcher.skip_import("flash_attn")      # 1. Configure import control first
patcher.replace_import(...)            # 2. Replace modules
patcher.inject_import(...)              # 3. Inject imports
patcher.add(MyPatch)                    # 4. Add patches
patcher.apply()                         # 5. Apply at the end

# Counterexample: the target module has already been imported before skip_import
import flash_attn                       # Already imported!
patcher.skip_import("flash_attn")       # Ineffective
```

The same applies to `replace_import()` and to `inject_import()` that depends on parent-module exports. If you place them after the target import, they also fail or arrive too late to affect the consumer.

### `apply()` Must Be at the Top

```python
# Correct
from mx_driving.patcher import default_patcher
default_patcher.apply()
import torch   # After apply()

# Counterexample
import torch   # Too early
from mx_driving.patcher import default_patcher
default_patcher.apply()  # torch has already been imported, so the related patches may not take effect
```

### `replacement` and `target_wrapper`

Provide at least one of them. If you provide both, `replacement` takes precedence and `target_wrapper` does not take effect.

### `runtime_check` Parameter Signature

The parameters of `runtime_check` must match those of the target function:

```python
# Target function: torch.matmul(a, b)
# The parameters of runtime_check must also be (a, b)
def check(a, b):
    return a.dim() >= 4

AtomicPatch("torch.matmul", npu_matmul, runtime_check=check)
```
