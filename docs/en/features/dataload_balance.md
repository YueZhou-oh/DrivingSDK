# Load Balancing

## Overview

### Background and Challenges

Autonomous driving scenarios involve multiple types of sensor data, such as point clouds, radar, and camera images, along with diverse road traffic environments. The data volume varies greatly across road scenes. Therefore, load imbalance in compute workloads easily occurs in autonomous driving models during distributed training, creating a performance bottleneck.

Take the trajectory prediction model `QCNet` as an example. `QCNet` uses the `Argoverse2` dataset to learn trajectory features. The dataset uses `Agents` to represent traffic participants in road scenes, and the number of `Agents` can differ significantly from one road to another. Models with similar issues include the object detection model `Deformable DETR` and the point cloud model `CenterPoint3D`.

These models share a common characteristic: the compute cost of a single sample varies sharply with the scene content, while distributed sampling distributes samples evenly by default, which causes load imbalance across training nodes. Because distributed training requires synchronization, other nodes frequently enter a communication wait phase to wait for the most heavily loaded node, which adds extra training overhead.

### Solution

The Driving SDK load balancing feature alleviates these problems in three steps:

1. **Sorting** (`sorting`): Sort the dataset samples by the main element that causes load imbalance.
2. **Bucketing** (`bucketing`): Distribute the sorted samples into multiple buckets so that adjacent samples have a similar compute cost.
3. **Randomization and Distributed Distribution** (`bucket_arange`): Randomize the bucketed result and distribute it to each node, which preserves training randomness and gives each node a similar load.

Through dynamic load balancing, each node in distributed training has a similar load, which avoids excessive communication wait overhead and therefore improves model performance.

## Load Balancing Mechanism

The Driving SDK load balancing feature consists of three types of components: `DynamicDataset`, `DynamicSampler`, and `DynamicTransforms`. For how they collaborate, see [Component Collaboration Process](#component-collaboration-process).

### Component 1: `DynamicDataset` (Sorting and Bucketing)

`DynamicDataset` is the data-side entry point of the load balancing feature and provides two abstract methods:

| Abstract Method | Purpose |
|----------|------|
| sorting() | Sort the dataset samples by the main element that causes the load imbalance bottleneck in the model |
| bucketing() | Bucket the dataset samples according to the result of `sorting()` |

You can inherit from this abstract class to implement specific logic. Driving SDK provides two subclasses that already implement `bucketing()`:

| Subclass | Key Parameter | Bucketing Method | Matching Sampler |
|------|----------|----------|--------------|
| UniformBucketingDynamicDataset | `num_bucket` (total number of buckets) | Samples are evenly distributed across all buckets according to the result of `sorting()` | DynamicDistributedSampler |
| CapacityBucketingDynamicDataset | `bucket_capacity` (bucket capacity) | Each bucket is assigned `bucket_capacity` samples | ReplicasDistributedSampler |

### Component 2: `DynamicSampler` (Bucket Randomization)

`DynamicSampler` randomizes the bucketed result and provides the abstract method `bucket_arange()`. You can inherit from it to implement your own logic. Driving SDK provides two subclasses that already implement this method:

| Subclass | Randomization Process | Applicable Scenario |
|------|-----------|----------|
| DynamicDistributedSampler | 1. Randomize the sample buckets.<br>2. Randomize the data in each bucket separately | The bucketed result from `UniformBucketingDynamicDataset` |
| ReplicasDistributedSampler | 1. Randomize the sample buckets.<br>2. Randomize the data in each bucket separately.<br>3. Evenly distribute the data in each bucket across all nodes based on the number of nodes, then randomize it again | The bucketed result from `CapacityBucketingDynamicDataset` |

> [!NOTE]
>
> The two samplers differ in whether they handle the inter-node distribution. Compared with `DynamicDistributedSampler`, `ReplicasDistributedSampler` also splits the data by the number of nodes and randomizes it again. Therefore, it suits scenarios that bucket by capacity and keep bucket sizes controllable.

### Component 3: `DynamicTransforms` (Preprocessing)

`DynamicTransforms` provides sample preprocessing functions related to load balancing and performs dynamic transforms on samples in the training loop, such as computation based on the bottleneck element. Its implementation is located in `mx_driving/dataset/utils/dynamic_transform.py`. For usage, see [Usage Example](#usage-example).

### Component Collaboration Process

The complete collaboration process of the load balancing feature in the training data flow is as follows:

```mermaid
flowchart TB
    A[Raw dataset] --> B[sorting\nsort by bottleneck element]
    B --> C[bucketing\nbucket by sort result]
    C --> D[bucket_arange\nrandomize buckets]
    D --> E[Distributed sampling\ndistribute samples by node]
    E --> F[DynamicTransforms\nsample preprocessing]
    F --> G[Training]
```

| Stage | Component | Output |
|------|------|------|
| Sorting | `DynamicDataset.sorting()` | Ordered samples |
| Bucketing | `DynamicDataset.bucketing()` | Set of sample buckets |
| Randomization | `DynamicSampler.bucket_arange()` | Randomized buckets |
| Distribution | `DynamicSampler` (implemented by subclasses) | Sample set for each node |
| Preprocessing | `DynamicTransforms` | Trainable samples |

## Usage Example

This chapter uses the CenterPoint3D model as an example to demonstrate how to use the load balancing feature.

### Why CenterPoint3D

The cause of load imbalance in CenterPoint3D is representative. The model trains on point cloud data. During training, the point cloud is converted into a `voxel` tensor, and the model is sensitive to the size of the `voxel` tensor. That is, a larger `voxel` results in longer computation, and different point cloud samples produce significantly different `voxel` counts. Implementing load balancing for the `voxel` count and size is an important means of improving model performance. Therefore, this chapter uses this model as the example.

The overall process has three steps: identify the bottleneck element, implement sorting and bucketing, and implement bucket randomization.

### Identifying the Load Imbalance Bottleneck

Before you use the load balancing feature, you must first identify the main element that causes load imbalance. As shown in [the preceding section](#why-centerpoint3d), for CenterPoint3D this element is the `voxel` tensor size produced by point cloud conversion.

### Implementing Sorting and Bucketing

After you identify the main element that causes load imbalance, you can sort and bucket by the count or size of that element.

1. **Generate serialization files with bottleneck element information**

    Generate the serialization files required for the dataset by following the "Prepare the Dataset" section in `model_examples/CenterPoint/README.md`. In the generation code, the following code retrieves the `voxel` tensor size of dataset samples:

    ```python
    from mx_driving.dataset.utils import get_voxel_number_from_mean_vfe
    voxel_num = get_voxel_number_from_mean_vfe(data_path, ref_sd_rec['filename'], sweeps, max_sweeps)
    info["voxel_num"] = voxel_num
    ```

    The `get_voxel_number_from_mean_vfe` function is located in `dataset/utils/dynamic_transform.py`. Therefore, you can obtain the `voxel` tensor size without making too many intrusive changes to the model.

2. **Make the dataset inherit from `PointCloudDynamicDataset`**

    Modify `pcdet/datasets/nuscenes/nuscenes_dataset.py` so that `NuScenesDataset` inherits `PointCloudDynamicDataset` in addition to the original parent class, which gives it the `sorting()` and `bucketing()` capabilities.

    The original code is:

    ```python
    class NuScenesDataset(DatasetTemplate):
        def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
            root_path = (root_path if root_path is not None else Path(dataset_cfg.DATA_PATH)) / dataset_cfg.VERSION
            super().__init__(
                dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger)
            ...
            if self.training and self.dataset_cfg.get('BALANCED_RESAMPLING', False):
                self.infos = self.balanced_infos_resampling(self.infos)
    ```

    After modification, the code is:

    ```python
    from mx_driving.dataset import PointCloudDynamicDataset
    class NuScenesDataset(PointCloudDynamicDataset, DatasetTemplate):
        def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
            root_path = (root_path if root_path is not None else Path(dataset_cfg.DATA_PATH)) / dataset_cfg.VERSION
            DatasetTemplate.__init__(
                self, dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
            )
            ...
            if self.training and self.dataset_cfg.get('BALANCED_RESAMPLING', False):
                self.infos = self.balanced_infos_resampling(self.infos)
            if training:
                self.sorting()
                self.buckets = self.bucketing(bucket_capacity=8)
            else:
                self.buckets = None
    ```

    Key points:

    - In the training phase, call `self.sorting()` to sort samples by the `voxel` count, then call `self.bucketing(bucket_capacity=8)` with a bucket capacity of 8 to create buckets.
    - In the inference (non-training) phase, no bucketing is required. Therefore, set `self.buckets = None`.

### Implementing Bucket Randomization

After bucketing, each bucket contains data with a similar compute cost, but you still need to randomize the bucketed result to ensure training accuracy. Because the model uses capacity-based `bucketing(bucket_capacity=8)` in [Implementing Sorting and Bucketing](#implementing-sorting-and-bucketing), you must use `ReplicasDistributedSampler` for randomization (see [Component 2: DynamicSampler](#component-2-dynamicsampler-bucket-randomization)) to complete the inter-node distribution and within-bucket randomization.

- **Modify `pcdet/datasets/__init__.py`**

    The original code is:

    ```python
    sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    ```

    After modification, the code is:

    ```python
    from mx_driving.dataset import ReplicasDistributedSampler
    sampler = ReplicasDistributedSampler(dataset)
    ```

After you complete the preceding modifications, the model trains normally. For detailed training steps, see the [CenterPoint3D model](../../../model_examples/CenterPoint/README.md).

## Effect Verification and Precautions

- **Expected effect**: Training performance with the load balancing feature improves by about 18 percent over training with the same configuration but without the load balancing feature. This value is based on the CenterPoint3D training scenario. The actual benefit depends on the specific data distribution and the model. Therefore, you are advised to measure it in your own scenario.
- **Matching relationship**: Select the bucketing method and sampler according to the matching relationship described in [Component 1: DynamicDataset](#component-1-dynamicdataset-sorting-and-bucketing) and [Component 2: DynamicSampler](#component-2-dynamicsampler-bucket-randomization). Mixing them may invalidate load balancing or cause abnormal data distribution.
- **Impact on accuracy**: Load balancing changes only the sampling order and distribution method. It does not change the data content or the model structure. If training convergence is abnormal, you are advised to first check the matching relationship between the sampler and the bucketing parameters.

## Appendix: Related Source Code Paths

| Component | Source Code Path |
|------|----------|
| `DynamicDataset` and its subclasses | mx_driving/dataset/ |
| `DynamicSampler` and its subclasses | mx_driving/dataset/ |
| `DynamicTransforms` | mx_driving/dataset/utils/dynamic_transform.py |
| CenterPoint3D example | model_examples/CenterPoint/ |
