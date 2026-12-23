# Autonomous Driving Operator Development Guide

This document targets developers who are new to AscendC operator development. Using `bev_pool_v3` (BEV Pooling), a typical autonomous driving operator, as an example, it shows how to port a Python reference implementation step by step into a custom operator that runs on the Ascend NPU.

## Overview

### Why Choose `bev_pool_v3`

In autonomous driving perception models, a frequent operation is projecting the image features of multi-view cameras into Bird's Eye View (BEV) space. This process is called **BEV Pooling**. The `bev_pool_v3` operator belongs to this category and is a typical operator that sets autonomous driving models apart from general-purpose vision models.

Compared with regular matrix and convolution operators, `bev_pool_v3` has three notable characteristics. Understanding them helps you reuse the method in this document for other autonomous driving operators:

| Characteristic | Description | Impact on Development |
|------|------|--------------|
| **Index-driven** | Computation positions are not traversed along a regular shape. Instead, the three index arrays `ranks_depth`, `ranks_feat`, and `ranks_bev` determine the source and destination of each data fetch. This is gather/accumulate-style access. | You cannot partition tasks directly by tensor dimension. You need to partition tasks around the indices. |
| **Irregular accumulation** | Multiple indices may point to the same BEV position. Therefore, accumulation targets overlap. | You must use atomic add (`SetAtomicAdd`) on write-back to ensure correctness. |
| **Alignment constraint** | Index data and the computation size must be aligned to the SIMD instruction width, and the operator assumes that the channel count is divisible by 8. | Handle alignment when you move data and compute offsets. |

> [!NOTE]
>
> Another reason for choosing `bev_pool_v3` is that its implementation chain covers every phase of a custom operator, and its computation logic is simple enough to keep the focus on the development process itself.

### Full-Chain View: From Python to NPU

When an NPU operator runs, the call chain passes through the following layers in order:

```mermaid
flowchart TB
    A[Python calls\nbev_pool_v3] --> B[C++ ABI\nBEVPoolV3.cpp]
    B --> C[NPU operator interface\nop_host OpDef]
    C --> D[CANN runtime\nfinds the operator binary]
    D --> E[Loaded onto the hardware for execution]
```

| Module | Code Location | Responsibility |
|----|----------|------|
| Python API | `mx_driving/ops/bev_pool_v3.py` | User-facing operator entry point. It organizes the input arguments and transforms the output shape. |
| C++ ABI | `mx_driving/csrc/BEVPoolV3.cpp` and the pybind binding | Receives Python calls and bridges to the underlying operator library. |
| Operator interface | `kernels/bev_pool_v3/op_host/bev_pool_v3.cpp` | Declares the input and output specifications, the format, and the supported platforms of the operator to the runtime. |
| Tiling | `kernels/bev_pool_v3/op_host/bev_pool_v3.cpp`<br>`kernels/bev_pool_v3/op_host/bev_pool_v3_Tiling.h` | Partitions the computation tasks and determines the number of cores to start and the temporary memory. |
| Kernel | `kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp` | The actual in-core computation logic. |

### Development Roadmap

The roadmap in this document has four stages and progresses from shallow to deep. It first explains the operator logic with a Torch reference implementation and then describes how to adapt the calling interface. Building on the operator logic and the adapted calling interface, it then introduces how to develop the AscendC kernel step by step and finally connects the calling interface with the kernel to complete the full operator development process.

| Stage | Section | Goal |
|------|------|------|
| Understanding the operator logic | [Understanding the Operator Logic](#understanding-the-operator-logic-with-a-torch-reference-implementation) | Implement a reference operator with Torch and understand the computation logic |
| Adapting the calling interface | [Adapting the Calling Interface](#adapting-the-calling-interface) | Build the Python to C++ call chain and get the all-zero placeholder implementation working first |
| Developing the kernel | [Developing the Kernel](#developing-the-kernel) | Define the operator interface, design the tiling, and implement the kernel |
| Connecting the adapted interface and the kernel | [Connecting the Adapted Interface and the Kernel](#connecting-the-adapted-interface-and-the-kernel) | Write the glue code to connect Python to the kernel |

## Understanding the Operator Logic with a Torch Reference Implementation

Before you write AscendC code, first implement a reference version with PyTorch to understand the computation logic precisely and to provide a baseline for later debugging.

### Operator Input and Output Specifications

The inputs and outputs of `bev_pool_v3` are as follows:

| Name | Type | Shape | Description |
| --- | --- | --- | --- |
| depth | Tensor | [B, N, D, H, W] | Input, depth map. |
| feat | Tensor | [B, N, H, W, C] | Input, feature map. |
| ranks_depth | Tensor | [N_RANKS] | Input, depth map indices. |
| ranks_feat | Tensor | [N_RANKS] | Input, feature map indices. |
| ranks_bev | Tensor | [N_RANKS] | Input, BEV indices. |
| bev_feat_shape | List[int] | 5 | Input, BEV feature map shape (B, D, H, W, C). |
| out | Tensor | [B, C, D, H, W] | Output, BEV feature map. |

Here, `N_RANKS` is the total number of projection points, that is, the number of accumulation operations to perform.

### Reference Implementation and Computation Pattern Analysis

The computation logic of `bev_pool_v3` is as follows: each iteration takes one depth value from the depth map, finds the corresponding feature in the feature map, multiplies the two, and accumulates the result into the corresponding position in the BEV feature map. The process runs `N_RANKS` times in total. The reference implementation is as follows:

```python
import torch

B, N, D, H, W = 2, 3, 4, 5, 6
N_RANKS = 7
C = 8
depth = torch.rand([B, N, D, H, W])
feat = torch.rand([B, N, H, W, C])
ranks_depth = torch.randint(0, B * N * D * H * W, [N_RANKS])
ranks_feat = torch.randint(0, B * N * H * W, [N_RANKS])
ranks_bev = torch.randint(0, B, [N_RANKS])
bev_feat_shape = [B, D, H, W, C]

def bev_pool_v3(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_feat_shape):
    B, D, H, W, C = bev_feat_shape
    depth = depth.view([B * N * D * H * W])
    feat = feat.view([B * N * H * W, C])
    out = torch.zeros([B, D, H, W, C])
    for i in range(N_RANKS):
        d = depth[ranks_depth[i]]
        f = feat[ranks_feat[i]]
        b = ranks_bev[i]
        out[b] += d * f
```

### Special Characteristics: Index-Driven Access and Irregular Accumulation

As the reference implementation shows, the core of the operator is a for loop, and each iteration independently performs a fetch, a multiply, and an accumulate. This differs from regular operators in two fundamental ways:

1. **Data access is index-driven**: `ranks_depth[i]`, `ranks_feat[i]`, and `ranks_bev[i]` determine which `depth` and `feat` elements each iteration accesses and where it accumulates the result. Therefore, the data is not accessed sequentially in memory.
2. **Accumulation targets overlap**: different values of `i` may map to the same `ranks_bev[i]`, which means multiple projection points accumulate into the same BEV position. Therefore, write-back operations must be atomic when multiple cores run in parallel.

These two characteristics directly affect the design of [Partitioning the Computation Task](#partitioning-the-computation-task-tiling-design) and [Implementing the Kernel](#implementing-the-kernel).

## Adapting the Calling Interface

This stage adapts the operator calling interface from Python to C++, including the interface declaration, the Python calling interface implementation, and the C++ calling interface implementation.

### C++ ABI Declaration

Before you design the Python calling interface, complete three declarations so that the Python side can recognize `npu_bev_pool_v3`.

1. Declare the type signature in `mx_driving/_C/__init__.pyi` (optional but recommended). To view the source code, see [bev_pool_v3 type signature declaration](../../../mx_driving/_C/__init__.pyi):

    ```python
    def npu_bev_pool_v3(
        depth: torch.Tensor,
        feat: torch.Tensor,
        ranks_depth: torch.Tensor,
        ranks_feat: torch.Tensor,
        ranks_bev: torch.Tensor,
        B: int,
        D: int,
        H: int,
        W: int,
    ) -> torch.Tensor:...
    ```

    > [!NOTE]
    >
    > This step is optional. Declaring the `.pyi` file provides type hints and code completion for Python development, which improves the development experience.

2. Declare the function prototype in `include/csrc/functions.h`. To view the source code, see [bev_pool_v3 function prototype declaration](../../../include/csrc/functions.h):

    ```cpp
    at::Tensor npu_bev_pool_v3(const at::Tensor& depth, const at::Tensor& feat, const at::Tensor& ranks_depth,
        const at::Tensor& ranks_feat, const at::Tensor& ranks_bev, int64_t b, int64_t d, int64_t h, int64_t w);
    ```

3. Complete the Python binding in `mx_driving/csrc/pybind.cpp`. To view the source code, see [bev_pool_v3 Python calling interface binding](../../../mx_driving/csrc/pybind.cpp):

    ```cpp
    m.def("npu_bev_pool_v3", &npu_bev_pool_v3);
    ```

### Python API

Create `mx_driving/ops/bev_pool_v3.py` and define the user-facing operator entry point. For the code, see [bev_pool_v3 operator entry point](../../../mx_driving/ops/bev_pool_v3.py).

> [!NOTE]
>
> In the Python API of `bev_pool_v3`, the transpose logic (`permute`) is placed in the `bev_pool_v3` function rather than in `forward`. This way, you do not need to transpose the gradient manually when you implement `backward`, which reduces implementation complexity.

`forward` calls `mx_driving._C.npu_bev_pool_v3`, and that symbol is declared in [C++ ABI Declaration](#c-abi-declaration).

### C++ ABI Implementation (Placeholder Version)

Create `mx_driving/csrc/BEVPoolV3.cpp` and first implement a placeholder function that returns all zeros to verify that the Python to C++ call chain works. For the code, see [bev_pool_v3 C++ operator interface](../../../mx_driving/csrc/BEVPool.cpp).

After you run `python setup.py develop`, you can call `bev_pool_v3` in Python, but the operator does not perform any computation yet. The [Developing the Kernel](#developing-the-kernel) stage later adds its functionality step by step.

> [!NOTICE]
>
> "Placeholder first, then refine" is a common iterative approach in operator development: use the smallest possible implementation to get the whole call chain working, and then fill in the real logic layer by layer, which makes problems easier to isolate.

## Developing the Kernel

This stage completes the operator definition, the computation task partitioning, and the kernel implementation on the NPU side.

### Defining the NPU Operator Interface

Inputs such as `depth` and `feat` ultimately need to run on the NPU. Therefore, you must declare the input and output specifications of the operator to the runtime so that the runtime can find the operator binary, configure the task, and dispatch the computation task.

Create `kernels/bev_pool_v3/op_host/bev_pool_v3.cpp` and define the operator interface. For the code, see [bev_pool_v3 operator prototype declaration](../../../kernels/bev_pool_v3/op_host/bev_pool_v3.cpp). The code declares specifications such as the data type, the format, and whether automatic contiguity is enabled for each input and output, as well as the supported hardware platforms.

> [!NOTICE]
>
> In the operator prototype declaration code, `ascendxxxx` in `AddConfig("ascendxxxx")` is a platform placeholder. In actual development, replace it with a real platform name (for example, `ascend910b`). Otherwise, the operator cannot register on the target platform. You can refer to how other operators in the SDK are written to confirm the valid values.

### Partitioning the Computation Task (Tiling Design)

- Two partitioning approaches

    The core of the reference implementation is a for loop. When you move it to a multi-core NPU, you need to partition the loop into multiple computation tasks and distribute them to multiple cores for parallel execution. There are two partitioning approaches:

    | Approach | Partitioning Idea | Task Block Shape | Applicable Scenario |
    |------|----------|------------|----------|
    | **Top-down** | First partition the whole computation into multiple large tasks (one per core), and then partition each task into multiple subtasks that run sequentially inside the core. | Three task sizes may occur: ta (the average task per core), tb (the tail block per core), and tc (the tail block on the tail core). | A very large data volume, where the cache of a single core cannot hold a single task. |
    | **Bottom-up** | First partition the whole computation into multiple small tasks (subtasks), and then assign the subtasks to multiple cores for parallel execution. | Two task sizes may occur: ta (the average task per core) and tb (the tail block on the tail core). | The computation process can be naturally split into independent small tasks. |

    Top-down partitioning illustration:

    ```shell
                            |                |                |
            +------+------+--|------+------+--|------+------+--+---+
            | ta   |      |tb|      |      |  |      |      |  | tc|
            +------+------+--|------+------+--|------+------+--+---+
                core0     |      core1     |      ...       |core39
    ```

    Bottom-up partitioning illustration:

    ```shell
                                |                    |                    |
            +------+------+------|------+------+------|------+------+------|--+
            |  ta  |      |      |      |      |      |      |      |      |tb|
            +------+------+------|------+------+------|------+------+------|--+
                    core0       |         core1      |         ...        |core39
    ```

- How to choose

    `bev_pool_v3` uses the **bottom-up** partitioning approach for three reasons:

    1. The computation process is a for loop, and each iteration is naturally an independent subtask that needs no further splitting.
    2. The subtasks are independent of each other and can be distributed directly to multiple cores for parallel execution.
    3. Only the last subtask (the tail task block) needs special handling, which keeps the partitioning logic simple.

- Tiling data structure definition

    How does the hardware learn about the task partitioning? You must pass the partitioning information to the hardware through an additional data structure, `Tiling`. Create `bev_pool_v3_Tiling.h` in the `kernels/bev_pool_v3/op_host/` directory. For the code, see [bev_pool_v3 tiling data structure definition](../../../kernels/bev_pool_v3/op_host/bev_pool_v3_tiling.h).

    The fields in the code have the following meanings:

    | Field | Type | Meaning |
    |------|------|------|
    | usedCoreNum | int32_t | Number of cores involved in the computation |
    | totalTaskNum | int32_t | Total number of task blocks |
    | avgTaskNum | int32_t | Average number of task blocks per core (the number of ta blocks) |
    | tailTaskNum | int32_t | Number of task blocks on the tail core |
    | avgRankNum | int32_t | Average number of ranks per task block (the size of ta) |
    | tailRankNum | int32_t | Number of ranks in the tail task block (the size of tb) |
    | channel | int32_t | Number of feature channels |

- Tail block handling

    Because the total number of tasks is not always divisible by the number of cores, a tail block (tb) occurs. The rule is to **let the first `tailTaskNum` cores process one extra task block**. This keeps the load balanced (each core processes roughly the same amount of work) and keeps the data handled by each core contiguous in memory. [Implementing the Kernel](#implementing-the-kernel) applies this logic in `InitTask`.

### Implementing the Tiling Function

- Responsibilities of the tiling function

    The tiling function runs on the host side and has three responsibilities:

    1. Pass the input shape information, attribute values, or other information required by the kernel at runtime to the device.
    2. Determine the number of device cores to start.
    3. Allocate the temporary memory required for kernel execution.

    Add a `TilingForBEVPoolV3` function to `kernels/bev_pool_v3/op_host/bev_pool_v3.cpp`, which is the file that contains the operator defined in [Defining the NPU Operator Interface](#defining-the-npu-operator-interface). The function receives the runtime context and, based on the inputs and the platform configuration, performs three tasks: calculating the number of cores, calculating the number of task blocks and the offsets, and allocating temporary memory. For the code, see [bev_pool_v3 tiling function](../../../kernels/bev_pool_v3/op_host/bev_pool_v3.cpp).

### Implementing the Kernel

1. Computation graph and memory lifetime

    Before you write the in-core code, draw the computation graph of a single computation task to clarify the data flow:

    ```mermaid
    flowchart LR
        A[Computation starts] --> B(Load ranksDepth, ranksFeat, and ranksBev, each with size rankNum)
        B --> C[Compute ranksFeat, ranksBev]
        C --> H{i >= rankNum}
        H --> |yes| D[Computation ends]
        H --> |no| E(Load depth, feat)
        E --> F(Compute out = depth * feat)
        F --> G(Enable atomic add, write back out)
        G --> D
    ```

    The computation graph shows the memory involved and its lifetime:

    | Memory | Role | Data Loaded | Lifetime |
    |------|------|----------|----------|
    | `ranksDepth`, `ranksFeat`, `ranksBev` | Input | Each core loads index data of size `rankNum` | The whole computation process |
    | `depth`, `feat` | Input | Each core loads data as needed | Within the for loop: from the start of the data transfer to the end of the computation |
    | `out` | Output | Computed by each core | Within the for loop: from the start of the computation to the end of the data transfer |

    In AscendC, use `TQue` to synchronize the instruction pipeline and allocate memory. **Place memory with the same lifetime into the same `TQue`** to reduce the number of memory allocations and releases and the consumption of event resources. Before you allocate memory, first obtain the tiling information.

2. Getting the tiling information and the kernel class

    Create `kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp` and add the function entry `bev_pool_v3`. For the code, see [bev_pool_v3 kernel entry](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

    > [!NOTE]
    >
    > In the Tiling data structure definition step of [Partitioning the Computation Task](#partitioning-the-computation-task-tiling-design), you have already defined the tiling structure. The compiler automatically generates the `GET_TILING_DATA` macro from the tiling structure to obtain the tiling information in the kernel. `bevPoolTiling` is the `BEVPoolV3TilingData` instance defined in that section.

    To make maintenance easier, encapsulate the computation logic in a kernel class. The class receives the tiling information and is responsible for executing the computation task, reading inputs, computing outputs, and writing them back. For the code, see [bev_pool_v3 computation logic](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

    The members in the code have the following meanings:

    | Member | Description |
    |------|------|
    | `pipe_` | The `TPipe` that manages the resources a single compute stream needs |
    | `blkIdx_` | Index of the current compute core |
    | `depthGm_`, `featGm_`, `outGm_`, and so on | `GlobalTensor` objects that manage the inputs and outputs in global memory |
    | `ranksQue_`, `inQue_`, `outQue_` | `TQue` objects that manage the input and output queues |
    | `taskStartIdx_`, `taskEndIdx_`, and so on | Variables related to computation task partitioning |

3. Initialization: tasks, offsets, and memory

    The initialization process has two steps that calculate the task range and the memory offsets.

    1. **Initialize the task**, which determines the memory allocation size and the start and end positions of the computation. For the code, see the `InitTask` function in [bev_pool_v3 kernel](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

        > [!NOTE]
        >
        > Let the cores whose `blkIdx_` is smaller than `tailTaskNum` process one extra task block. This keeps the amount of work on each core roughly the same and keeps the data handled by each core contiguous in memory.

    2. **Initialize the offsets**, which locate each index array in the `LocalTensor` and avoid a large number of scalar operations in the kernel (the compute device is not good at processing large amounts of scalar data). For the code, see the `InitOffset` function in [bev_pool_v3 kernel](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

4. Offsets and SIMD alignment

    `B32_DATA_NUM_PER_BLOCK` represents the amount of data in each block. NPU computation uses SIMD instructions. Therefore, align the data size to a multiple of this constant to improve computation efficiency. The alignment of `rankSize_` and of the subsequent computation size `rankNum` follows this constraint.

5. Initializing the inputs, outputs, and buffers

    For the code, see the `InitGM` and `InitBuffer` functions in [bev_pool_v3 kernel](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp). Two concepts are involved:

    - **`GlobalTensor`**: manages the inputs and outputs in global memory (GM).
    - **`LocalTensor`**: manages the on-chip temporary memory (UB) used during computation.

    `TQue` allocates `LocalTensor` objects during computation, and `InitBuffer` initializes the memory size of each queue. `ranksQue_` allocates three `int32_t` buffers of size `rankSize_` (to hold the three index arrays), `inQue_` allocates two `int32_t` buffers of size `(B32_DATA_NUM_PER_BLOCK + channel_)`, and `outQue_` allocates two `float` buffers of size `channel_`. All sizes are aligned to a multiple of the SIMD instruction width.

6. Single-task computation logic

    The computation graph shows that the computation of a single task has two parts: before the for loop and inside the for loop.

    **Before the for loop**: first load the three index arrays `ranksDepth`, `ranksFeat`, and `ranksBev`. Only with them can you determine the true input and output offsets inside the loop. If you move this step into the loop and transfer only one index at a time, three problems occur: frequent memory reads and writes, instruction pipeline stalls, and no use of the parallel computation capability of SIMD.

    Use the `ProcessSingle` function to compute a single task. It receives the task ID `taskIdx` and the computation size `actualRankNum`. This code first uses `AllocTensor` to allocate a `LocalTensor`, loads the three index arrays from the `GlobalTensor`, and then calls `EnQue` to enqueue it. After dequeue, it uses `Muls` (the SIMD element-wise multiply instruction) to precompute `rankFeat` and `rankBev` multiplied by `channel_`, which converts one-dimensional indices into byte offsets within the feature map.

    > [!NOTICE]
    >
    > The memory offsets of the three operands of `Muls`, which are `rankDepth`, `rankFeat`, and `rankBev`, and the computation size `rankNum` must all be aligned to a multiple of `B32_DATA_NUM_PER_BLOCK`.
    > `EnQue`/`DeQue` and `AllocTensor`/`FreeTensor` must be used in pairs. Otherwise, precision exceptions or hangs occur.

    **Inside the for loop**: each iteration reads the scalar values of the three indices and performs one fetch, one multiply, and one accumulate. The loop uses the three-stage pattern common in AscendC programming (see step 7 in [Implementing the Kernel](#implementing-the-kernel)). `rd`, `rf`, and `rb` are scalar values that you can read from and write to the `LocalTensor` directly without another data transfer. Release the `LocalTensor` after the loop ends. For the code, see the `ProcessSingle` function in [bev_pool_v3 kernel](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

7. Three-stage pipeline

    The three-stage pattern corresponds to a three-stage pipeline computation model:

    | Stage | Pipeline | Responsibility |
    |------|------|------|
    | CopyIn | PIPE_MTE2 | Transfer data |
    | Compute | PIPE_V | Vector computation |
    | CopyOut | PIPE_MTE3 | Write back data |

    The stages (when they have no data dependencies) are independent of each other and can run in parallel. Encapsulate the three stages in separate functions and use queues for communication and synchronization. For the code, see the `BEVPoolV3Kernel::CopyIn`, `BEVPoolV3Kernel::Compute`, and `BEVPoolV3Kernel::CopyOut` functions in [bev_pool_v3 kernel](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

    > [!NOTE]
    >
    > `CopyOut` uses the `SetAtomicAdd`/`SetAtomicNone` APIs to enable and disable atomic add on write-back. This reflects the implementation of the irregular accumulation characteristic described in [Special Characteristics: Index-Driven Access and Irregular Accumulation](#special-characteristics-index-driven-access-and-irregular-accumulation): multiple cores may accumulate into the same BEV position. Therefore, write-back atomicity must be guaranteed.

8. Overall flow and tail block distribution

    Encapsulate the whole computation process in the `Process` function. With the bottom-up partitioning approach, every task block except the tail block has the same computation size. Therefore, only the tail task block needs special handling. For the code, see the `BEVPoolV3Kernel::Process` function in [bev_pool_v3 kernel](../../../kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp).

    > [!NOTE]
    >
    > The tail block branch is taken only once at runtime. Use `unlikely` to tell the compiler to optimize branch prediction, which improves computation efficiency.

## Connecting the Adapted Interface and the Kernel

The kernel is implemented. Next, write the glue code that connects the kernel to the Python operator, converts the inputs and outputs, and triggers the call. The framework already encapsulates this part. Therefore, you only need to call a macro in `mx_driving/point/ops/csrc/BEVPoolV3.cpp`:

```cpp
EXEC_NPU_CMD(aclnnBEVPoolV3, depth, feat, ranks_depth, ranks_feat, ranks_bev, out);
```

Where:

- `aclnnBEVPoolV3` is generated automatically from `class BEVPoolV3 : public OpDef` defined in `kernels/bev_pool_v3/op_host/bev_pool_v3.cpp` in [Defining the NPU Operator Interface](#defining-the-npu-operator-interface), that is, it is the operator name with the `aclnn` prefix.
- `depth, feat, ranks_depth, ranks_feat, ranks_bev, out` must be passed in strict accordance with the input and output order of the `BEVPoolV3` operator. If attributes exist, pass them in the order of inputs, attributes, and outputs.

At this point, the `bev_pool_v3` operator has a complete implementation chain from Python to the kernel and can be called normally from Python.

## Summary and Key Points for Autonomous Driving Operator Development

Using `bev_pool_v3` as an example, this document demonstrates the complete development process from a Torch reference implementation to an AscendC operator: understand the operator logic → adapt the calling interface → define the operator interface → design the tiling → implement the kernel → connect the adapted interface and the kernel.

When you reuse this method for other autonomous driving operators, consider the following key points:

| Phase | Typical Considerations for Autonomous Driving Operators |
|------|--------------------|
| Computation logic analysis | Determine whether the operator is a regular tensor operation or an index-driven (gather/scatter) operation |
| Task partitioning | Whether the data volume is very large (top-down) or the computation is naturally divisible (bottom-up) |
| Write-back correctness | Whether irregular accumulation exists and requires atomic add |
| Alignment handling | Whether the indices and the computation size are aligned to the SIMD width and whether the channel count meets the constraint |
| Iterative validation | Get the chain working with a placeholder first, and then fill in the real logic step by step to make problems easier to isolate |

## Appendix A: Concept Quick Reference

| Concept | Description | First Appearance |
|------|------|----------|
| Tiling | A data structure that describes the computation task partitioning information. It is computed on the host side and passed to the kernel | [Partitioning the Computation Task](#partitioning-the-computation-task-tiling-design) |
| Tiling function | A host-side function that determines the number of cores, the task partitioning, and the temporary memory | [Implementing the Tiling Function](#implementing-the-tiling-function) |
| GlobalTensor | A tensor handle that manages the inputs and outputs in global memory (GM) | [Implementing the Kernel](#implementing-the-kernel) |
| LocalTensor | A tensor handle that manages the on-chip temporary memory (UB) | [Implementing the Kernel](#implementing-the-kernel) |
| TQue | An AscendC queue that handles instruction pipeline synchronization and on-chip memory allocation | [Implementing the Kernel](#implementing-the-kernel) |
| Three-stage pattern | The pipeline pattern of CopyIn (MTE2) → Compute (V) → CopyOut (MTE3) | [Implementing the Kernel](#implementing-the-kernel) |
| `SetAtomicAdd` | The interface that enables atomic add on write-back, used in irregular accumulation scenarios | [Implementing the Kernel](#implementing-the-kernel) |

## Appendix B: Full-Chain File List

| File | Layer | Purpose |
|------|--------|------|
| mx_driving/ops/bev_pool_v3.py | Python API | Operator user entry point |
| mx_driving/_C/__init__.pyi | C++ ABI | Type signature (optional) |
| include/csrc/functions.h | C++ ABI | Function prototype declaration |
| mx_driving/csrc/pybind.cpp | C++ ABI | Python binding |
| mx_driving/csrc/BEVPoolV3.cpp | C++ ABI | Operator implementation and glue code |
| kernels/bev_pool_v3/op_host/bev_pool_v3.cpp | Operator interface and tiling | OpDef definition and tiling function |
| kernels/bev_pool_v3/op_host/bev_pool_v3_tiling.h | Tiling | Tiling data structure definition |
| kernels/bev_pool_v3/op_kernel/bev_pool_v3.cpp | Kernel | Kernel implementation |
