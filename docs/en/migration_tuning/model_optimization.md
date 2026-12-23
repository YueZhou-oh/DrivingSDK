# Model Optimization

This document guides you through performance optimization of autonomous driving models that have been migrated to the Ascend NPU. It covers guidance on optimization methods and an end-to-end optimization example.

## Three Tiers of Model Optimization

### Why Model Optimization Matters

After an autonomous driving model is migrated to the Ascend NPU, its performance may still be significantly lower than expected even when it works correctly. Performance overhead usually comes from three levels: framework scheduling overhead, suboptimal single-operator implementations, and excessively heavy host-side logic. Model optimization is the process of eliminating these bottlenecks tier by tier to approach the peak hardware performance.

### Optimization Path Overview

Model optimization is divided into three tiers by optimization granularity, from coarse to fine. You are advised to implement them in the following order and to make low-cost, high-benefit changes first:

| Tier | Optimization Method | Target Bottleneck | Implementation Cost |
|------|----------|----------|----------|
| Framework level | Environment variable optimization, compilation optimization, high-performance memory library replacement | High host scheduling overhead, long compilation and link time, poor memory allocation performance | Low (effective once configured) |
| Operator level | Fused optimizer replacement, fused operator replacement | Excessive small operator launches, high time share of a single operator | Medium (code changes, precision verification required) |
| Script level | Computation vectorization, NPU operator composition, synchronization reduction | Host Bound | Medium to high (script logic changes) |

[Framework-level optimization](#framework-level-optimization-based-on-torchnpu), [operator-level optimization](#operator-level-optimization-based-on-high-performance-operators), and [script-level optimization](#script-level-optimization-for-host-bound-issues) describe the specific methods for the three optimization tiers. The [end-to-end model optimization process](#bevdet-model-optimization-example) is demonstrated with the BEVDet model as an example.

## Framework-Level Optimization Based on TorchNPU

The TorchNPU framework supports a variety of performance-enhancing features, including environment variable configuration, framework compilation optimization, and high-performance memory library replacement. Most of these methods are configuration-level changes with the lowest cost, and you are advised to implement them first.

### Environment Variable Optimization

The following environment variables eliminate scheduling and allocation overhead on the host side. The meaning, target bottleneck, and usage advice of each variable are as follows:

| Environment Variable Configuration | Meaning | Target Bottleneck | Value | Usage Advice |
|--------------|-----------|-----------|------|----------|
| export TASK_QUEUE_ENABLE=2 | Combines operator tasks for batch delivery to reduce the number of host scheduling operations | High host scheduling overhead | `0` indicates disabled, `1` indicates level 1 optimization, `2` indicates level 2 optimization | In training scenarios, you are advised to start verification from level 2. |
| export CPU_AFFINITY_CONF=1 | Binds tasks to fixed CPU cores to reduce CPU context switching and scheduling overhead | High host scheduling overhead | `0` indicates disabled, `1` indicates coarse-grained CPU affinity, `2` indicates fine-grained CPU affinity | You are advised to enable it in multi-device training scenarios. |
| export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True" | Enables expandable segments for the memory pool and creates memory blocks on demand | High host scheduling overhead | `True`/`False` | You are advised to enable it in LLM training scenarios. |
| export COMBINED_ENABLE=1 | Combines two non-contiguous operators and delivers them as one | High host scheduling overhead | `0` indicates disabled, `1` indicates enabled | Enable it when adjacent non-contiguous operator combinations exist. |

### Compilation Optimization

The framework supports compilation optimization for Python, PyTorch, and TorchNPU, which shortens compile and link time and reduces memory usage. It suits scenarios where the model is stable and needs frequent iterative runs.

| Compilation Optimization Method | Reference Link |
|--------------|---------|
| Python | [Python Compilation Optimization](https://gitcode.com/Ascend/pytorch/blob/master/docs/en/developer_notes/operator_dispatch/compilation_optimization/python_compilation_optimization.md) |
| PyTorch | [PyTorch Compilation Optimization](https://gitcode.com/Ascend/pytorch/blob/master/docs/en/developer_notes/operator_dispatch/compilation_optimization/pytorch_compilation_optimization.md) |
| TorchNPU | [TorchNPU Compilation Optimization](https://gitcode.com/Ascend/pytorch/blob/master/docs/en/developer_notes/operator_dispatch/compilation_optimization/torch_npu_compilation_optimization.md) |

### Replacing the High-Performance Memory Library

The default Python memory allocator performs poorly in scenarios with high concurrency and frequent small-object allocation. By introducing a multilevel caching structure, reducing mutex contention, and optimizing large-object handling, `tcmalloc` (Thread-Caching Malloc) improves overall memory performance while maintaining low latency. It suits training scenarios that require frequent memory operations. For details, see [Replacing the High-Performance Memory Library](https://gitcode.com/Ascend/ModelZoo-PyTorch/blob/master/PyTorch/docs/zh/performance_tuning/performance_tuning_methods/scheduling_opt.md#高性能内存库替换).

## Operator-Level Optimization Based on High-Performance Operators

Replacing operators with fused operators reduces the number of small operator launches and improves the execution efficiency of a single operator. This chapter introduces the methods in the order of "optimizer first, then operators, and finally profiling-based localization".

### Replacing the Fused Optimizer

Model training updates parameters multiple times in each step. A regular optimizer launches one operator for each parameter update, whereas a fused optimizer combines multiple updates into a single launch, which significantly reduces the number of small operators and thereby improves training performance. For details about the fused optimizer, see [Fused Optimizer](https://gitcode.com/Ascend/ModelZoo-PyTorch/blob/master/PyTorch/docs/zh/performance_tuning/performance_tuning_methods/npu_affinity_opt/fusion_optimizer.md).

Autonomous driving models usually use the AdamW optimizer. Replace it as follows:

| Optimizer | Sample Source Code | Updated Code |
|--------------|-------|----------|
| AdamW | optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr) | optimizer = torch_npu.optim.NpuFusedAdamW(model.parameters(), lr=args.lr) |

### Replacing Fused Operators

The Driving SDK repository provides a variety of high-performance fused operators. For the complete operator list, see [Operator List](../api/README.md). The fused operators commonly used by autonomous driving models and their typical replacement scenarios are as follows:

| Operator | Usage | Typical Replacement Scenario |
| ------| ---------| ------------|
| deform_conv2d | from mx_driving import deform_conv2d, DeformConv2dFunction | Deformable convolution computation |
| npu_add_relu | from mx_driving import npu_add_relu | Fusion of `out += identity` and `out = self.relu(out)` in backbones such as ResNet |
| npu_max_pool2d | from mx_driving import npu_max_pool2d | Replaces the `nn.MaxPool2d` operation |
| multi_scale_deformable_attn | from mx_driving import multi_scale_deformable_attn | Multi-scale deformable attention |
| bev_pool_v3 | from mx_driving import bev_pool_v3 | BEV pooling |
| SparseConv3d | from mx_driving import SparseConv3d | 3D sparse convolution |
| SubMConv3d | from mx_driving import SubMConv3d | Submanifold 3D convolution |

### Hands-On: Profiling-Based Operator Replacement

Operator replacement requires first locating the operators that actually consume time. The correct process is: **collect profiling data first, then analyze the time share, and finally perform targeted replacement**. This section uses the BEVFormer model as an example.

1. **Collect and analyze operator time**

    After running profiling, check the operator time statistics and identify the operators with a high time share in the forward and backward passes. In this example, the `multi_scale_deformable_attn` operator accounts for a large share of the model in both the forward and backward passes. Therefore, you need to replace it with the NPU-friendly operator from `mx_driving` to improve performance.

    ![Operator time share](./figures/op_statistic.png)

    > [!NOTE]
    >
    > - The operator is used in `projects/mmdet3d_plugin/bevformer/modules/decoder.py`.
    > - For detailed operator parameters, see [Operator List](../api/README.md).

2. **Import `mx_driving`**

    ```python
    import mx_driving
    ```

3. **Replace the original operator with the NPU-friendly operator from `mx_driving`**

    Find the location where the `multi_scale_deformable_attn` operator is used (line 325). The original code is:

    ```python
    if torch.cuda.is_available() and value.is_cuda:

        # Using fp16 deformable attention is unstable because it performs many sum operations
        if value.dtype == torch.float16:
            MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
        else:
            MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
        output = MultiScaleDeformableAttnFunction.apply(
            value, spatial_shapes, level_start_index, sampling_locations,
            attention_weights, self.im2col_step)
    else:
        output = multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, sampling_locations, attention_weights)
    ```

    Replace it with the operator from the `mx_driving` repository:

    ```python
        output = mx_driving.multi_scale_deformable_attn(value, spatial_shapes, level_start_index, sampling_locations, attention_weights)
    ```

    > [!NOTE]
    >
    > After replacing fused operators, verify precision and performance again. If the precision does not meet requirements, use `/ascendc-precision-debug` to locate the issue.

## Script-Level Optimization for Host Bound Issues

### Introduction to Host Bound

**Host Bound** means that operator execution time is far shorter than the delivery and scheduling time on the CPU side. Therefore, the model performance bottleneck is on the host side. In this case, the NPU is idle most of the time, and performance does not improve when you increase the efficiency of a single operator.

Autonomous driving models are especially prone to Host Bound for the following reasons:

- **Many small operator launches**: Autonomous driving algorithms contain a large number of small operators such as slice, gather, and sort.
- **Heavy CPU computation logic**: Target assignment in detection algorithms, lovasz loss in planning and control algorithms, and ground truth processing involve a large amount of logical processing.
- **No high-performance NPU replacement for operators**: Some computations can only run on the CPU.

The following sections provide optimization methods for these three causes.

### Reducing the Number of Operator Launches

Small operator launches consume a large amount of host time. The main way to reduce the number of launches is to replace loop logic with equivalent coarse-grained APIs. Open-source model code is usually not optimized, and decision modules in planning and control models and data processing modules in perception models often contain many loop and slice operations, which you can replace with mask-related APIs.

**Typical Scenario: Loop-Based Point-by-Point Interpolation**

In tasks such as lane detection and polygon instance segmentation, targets consist of continuous point sequences, and interpolation supervision helps the model learn this continuous geometric structure. For example, the `interpolate` function in PivotNet uses a loop to calculate interpolation point by point. It is called 90 times in a single step, which introduces many small operators and free time.

Original code (loop-based point-by-point calculation):

```python
@staticmethod
def interpolate(start_pt, end_pt, inter_num):
    res = torch.zeros((inter_num, 2), dtype=start_pt.dtype, device=start_pt.device)
    num_len = inter_num + 1 # Segment num
    for i in range(1, num_len):
        ratio = i / num_len
        res[i-1] = (1 - ratio) * start_pt + ratio * end_pt
    return res
```

After vectorization (increasing the data processing granularity and completing all interpolation point calculations in a single launch):

```python
@staticmethod
def interpolate(start_pt, end_pt, inter_num):
    ratios = torch.arange(1, inter_num + 1, dtype=start_pt.dtype, device=start_pt.device) / (inter_num + 1)
    ratios = ratios.view(-1, 1)
    return (1 - ratios) * start_pt + ratios * end_pt
```

### Converting CPU Computation into NPU Operators

Planning and control models are small and have short end-to-end latency. Therefore, if CPU computation still exists in the model, it becomes a serious performance bottleneck. When an interface has no corresponding NPU operator on Ascend, it falls back to the native PyTorch CPU implementation, which introduces a long CPU computation time. In this case, you can replace it with equivalent small-operator composition.

**Typical Scenario: Logdet Replacement**

The MultiPath++ model calls `torch.linalg.slogdet` to evaluate the difference between predicted trajectories and ground truth trajectories, but the `torch.nn.linalg` linear algebra library has no corresponding NPU operator on Ascend. Therefore, it falls back to CPU computation. You can replace it with small-operator composition based on `torch.svd`:

Original code:

```python
def nll_with_covariances(gt, predictions, confidences, avails, covariance_matrices):
    precision_matrices = torch.inverse(covariance_matrices)
    gt = torch.unsqueeze(gt, 1)
    avails = avails[:, None, :, None]
    coordinates_delta = (gt - predictions).unsqueeze(-1)
    errors = coordinates_delta.permute(0, 1, 2, 4, 3) @ precision_matrices @ coordinates_delta
    errors = avails * (-0.5 * errors.squeeze(-1) - 0.5 * torch.logdet(covariance_matrices).unsqueeze(-1))
```

Replace it with:

```python
def custom_logdet(covariance_matrices):
    U, S, V = torch.svd(covariance_matrices)
    abs_det = torch.prod(S)
    return torch.log(abs_det)

def nll_with_covariances(gt, predictions, confidences, avails, covariance_matrices):
    precision_matrices = torch.inverse(covariance_matrices)
    gt = torch.unsqueeze(gt, 1)
    avails = avails[:, None, :, None]
    coordinates_delta = (gt - predictions).unsqueeze(-1)
    errors = coordinates_delta.permute(0, 1, 2, 4, 3) @ precision_matrices @ coordinates_delta
    errors = avails * (-0.5 * errors.squeeze(-1) - 0.5 * custom_logdet(covariance_matrices).unsqueeze(-1))
```

> [!NOTE]
>
> When you use SVD decomposition to calculate the determinant, `U` and `V` in `U, S, V = torch.svd(...)` are not actually used in Python. Therefore, you can simplify the variables as needed. If the covariance matrices may not be positive definite, choose an equivalent mathematical transformation according to the scenario and verify numerical stability.

### Reducing Pipeline Stalls Caused by Synchronization

The Hungarian matching algorithm is widely used in object detection and instance segmentation models to match predicted objects with ground truth objects. In PivotNet, the `forward` method of the Hungarian algorithm introduces many `aclrtSynchronizeStream` calls that break the model pipeline. A common cause is code that calls synchronization-triggering operations such as `aten::item`, `.npu()`, and `.cpu()`.

**Typical Scenario: Fetching a Scalar Triggers Implicit Synchronization**

The following code generates the mask `gt_pts_mask` from `valid_lens` (the valid length of each sample), where positions within the valid length are 1 and the remaining positions are 0. Fetching `ll` implicitly calls `.item()`, which breaks the pipeline:

```python
for i, ll in enumerate(targets[0]["valid_len"][cid]):
    gt_pts_mask[i][:ll] = 1
```

You can avoid synchronization by vectorizing the script:

```python
valid_lens = torch.tensor(targets[0]["valid_len"][cid], device=gt_pts.device, dtype=torch.long)
row_indices = torch.arange(n_pt, device=gt_pts.device).expand(len(valid_lens), -1)
gt_pts_mask = (row_indices < valid_lens.unsqueeze(1)).to(dtype=torch.float32)
```

## BEVDet Model Optimization Example

This chapter uses the BEVDet model as an example to demonstrate the implementation process of model optimization after migration is complete. BEVDet is a 3D object detection model based on a bird's-eye view and is widely used in autonomous driving, intelligent transportation, and related fields. For model migration and dependency installation, see [Model Migration](./model_migration.md).

### Model and Optimization Goals

BEVDet uses convolutional neural networks and residual networks and uses a large amount of 3D bounding box data during training. By combining [framework-level optimization](#framework-level-optimization-based-on-torchnpu), [operator-level optimization](#operator-level-optimization-based-on-high-performance-operators), and [script-level optimization](#script-level-optimization-for-host-bound-issues), this example applies the following optimization methods to address the corresponding bottlenecks:

| Optimization Method | Corresponding Method | Target Bottleneck | File to Modify |
| -------  | -------- | --------| --------|
| `export TASK_QUEUE_ENABLE=2` to enable L2 pipeline optimization | [Environment variable optimization](#environment-variable-optimization) | High host scheduling overhead | Environment variable configuration |
| `export CPU_AFFINITY_CONF=1` to enable coarse-grained CPU affinity | [Environment variable optimization](#environment-variable-optimization) | High host scheduling overhead | Environment variable configuration |
| `export COMBINED_ENABLE=1` to optimize non-contiguous operator combinations | [Environment variable optimization](#environment-variable-optimization) | High host scheduling overhead | Environment variable configuration |
| Replacing the `NpuFusedAdamW` fused optimizer | [Replacing the fused optimizer](#replacing-the-fused-optimizer) | Excessive small operator launches | `configs/bevdet/bevdet-r50.py` |
| Replacing the `npu_gaussian` fused operator | [Replacing fused operators](#replacing-fused-operators) | Excessive small operator launches | `mmdet3d/models/dense_heads/centerpoint_head.py` |
| Replacing the `bev_pool_v3` fused operator | [Replacing fused operators](#replacing-fused-operators) | High time share of a single operator | `mmdet3d/models/necks/view_transformer.py` |

### Migration and Dependency Preparation (Prerequisite)

This example assumes that the BEVDet model has been migrated and adapted and runs properly on the Ascend NPU through the traditional manual method, and that the required dependencies have been installed. For the complete steps of migration and dependency installation, see [Traditional Migration: Manual Code Replacement](./model_migration.md#traditional-migration-manual-code-replacement) in [Model Migration](./model_migration.md).

> [!NOTE]
>
> The optimization methods in this chapter are all applied on top of the code after migration is complete. If the model has not been migrated yet, complete [Model Migration](./model_migration.md) first.

### Performance Optimization

After migration and adaptation are complete, perform performance optimization by following the [operator-level optimization](#operator-level-optimization-based-on-high-performance-operators) methods. This section has three steps, which correspond to fused optimizer replacement and fused operator replacement.

1. **Replace the fused optimizer**

    In `configs/bevdet/bevdet-r50.py`, the original code is:

    ```python
    optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-07)
    ```

    Change it to:

    ```python
    optimizer = dict(type='NpuFusedAdamW', lr=2e-4, weight_decay=1e-07)
    ```

2. **Replace the `bev_pool_v3` fused operator**

    `bev_pool_v3` has already been replaced in [Migration Adaptation](./model_migration.md#migration-adaptation) of [Model Migration](./model_migration.md). This replacement also brings performance benefits: compared with the CUDA version of `bev_pool_v2`, the NPU-friendly `bev_pool_v3` does not need a sorting algorithm and requires the number of channels to be divisible by 8, which reduces small operator launches.

3. **Replace the `npu_gaussian` fused operator**

    Add the following import to `mmdet3d/models/dense_heads/centerpoint_head.py`:

    ```python
    from mx_driving import npu_gaussian
    ```

    Replace the `get_targets_single` function to reduce the number of small operator launches substantially and improve computation efficiency:

    ```python
    def get_targets_single(self, gt_bboxes_3d, gt_labels_3d):
        """Generate training targets for a single sample.

        Args:
            gt_bboxes_3d (:obj:`LiDARInstance3DBoxes`): Ground truth gt boxes.
            gt_labels_3d (torch.Tensor): Labels of boxes.

        Returns:
            tuple[list[torch.Tensor]]: Tuple of target including
                the following results in order.

                - list[torch.Tensor]: Heatmap scores.
                - list[torch.Tensor]: Ground truth boxes.
                - list[torch.Tensor]: Indexes indicating the position
                    of the valid boxes.
                - list[torch.Tensor]: Masks indicating which boxes
                    are valid.
        """
        device = gt_labels_3d.device
        gt_bboxes_3d = torch.cat(
            (gt_bboxes_3d.gravity_center, gt_bboxes_3d.tensor[:, 3:]),
            dim=1).to(device)
        max_objs = self.train_cfg['max_objs'] * self.train_cfg['dense_reg']
        grid_size = torch.tensor(self.train_cfg['grid_size'])
        pc_range = torch.tensor(self.train_cfg['point_cloud_range'])
        voxel_size = torch.tensor(self.train_cfg['voxel_size'])

        feature_map_size = grid_size[:2] // self.train_cfg['out_size_factor']

        # Reorganize the gt_dict by tasks
        task_masks = []
        flag = 0
        for class_name in self.class_names:
            task_masks.append([
                torch.where(gt_labels_3d == class_name.index(i) + flag)
                for i in class_name
            ])
            flag += len(class_name)

        task_boxes = []
        task_classes = []
        flag2 = 0
        for idx, mask in enumerate(task_masks):
            task_box = []
            task_class = []
            for m in mask:
                task_box.append(gt_bboxes_3d[m])
                # 0 is background for each task, so we need to add 1 here
                task_class.append(gt_labels_3d[m] + 1 - flag2)
            task_boxes.append(torch.cat(task_box, axis=0).to(device))
            task_classes.append(torch.cat(task_class).long().to(device))
            flag2 += len(mask)
        draw_gaussian = draw_heatmap_gaussian
        heatmaps, anno_boxes, inds, masks = [], [], [], []

        for idx, task_head in enumerate(self.task_heads):
            heatmap = gt_bboxes_3d.new_zeros(
                (len(self.class_names[idx]), feature_map_size[1],
                feature_map_size[0]))

            if self.with_velocity:
                anno_box = gt_bboxes_3d.new_zeros((max_objs, 10),
                                                dtype=torch.float32)
            else:
                anno_box = gt_bboxes_3d.new_zeros((max_objs, 8),
                                                dtype=torch.float32)

            ind = gt_labels_3d.new_zeros((max_objs), dtype=torch.int64)
            mask = gt_bboxes_3d.new_zeros((max_objs), dtype=torch.uint8)

            num_objs = min(task_boxes[idx].shape[0], max_objs)

            temp_classes = task_classes[idx]
            temp_boxes = task_boxes[idx]
            center_int, radius, mask, ind, anno_box = npu_gaussian(temp_boxes,
                                                                self.train_cfg['out_size_factor'],
                                                                self.train_cfg['gaussian_overlap'],
                                                                self.train_cfg['min_radius'],
                                                                voxel_size[0],
                                                                voxel_size[1],
                                                                pc_range[0],
                                                                pc_range[1],
                                                                feature_map_size[0],
                                                                feature_map_size[1],
                                                                self.norm_bbox,
                                                                self.with_velocity)
            for k in range(num_objs):
                cls_id = temp_classes[k] - 1

                width = temp_boxes[k][3]
                length = temp_boxes[k][4]
                width = width / voxel_size[0] / self.train_cfg[
                    'out_size_factor']
                length = length / voxel_size[1] / self.train_cfg[
                    'out_size_factor']

                if width > 0 and length > 0:
                    draw_gaussian(heatmap[cls_id], center_int[k], radius[k].item())
            heatmaps.append(heatmap)
            anno_boxes.append(anno_box)
            masks.append(mask)
            inds.append(ind)

        return heatmaps, anno_boxes, inds, masks
    ```

## Optimization Results and Next Steps

After the three operator-level optimizations in [Performance Optimization](#performance-optimization) are complete, the number of operator launches of the BEVDet model decreases significantly and training performance improves.

> [!NOTE]
>
> The actual optimization results depend on the model and the data scale. After the optimization is complete, you are advised to:
>
> 1. Collect profiling data again to confirm whether the time of the original bottleneck operators decreases and to check for new hotspots.
> 2. Verify precision to ensure that fused operator replacement does not introduce precision loss.
> 3. If performance bottlenecks remain, refer to the [script-level optimization](#script-level-optimization-for-host-bound-issues) methods and focus on Host Bound issues.
