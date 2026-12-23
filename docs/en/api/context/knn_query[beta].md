# knn_query[beta]

## Prototype

```python
mx_driving.knn_query(int nsample, Tensor xyz, Tensor offset, Tensor new_xyz=None, Tensor new_offset=None) -> tuple(Tensor, Tensor)
```

## Description

For each query point in `new_xyz`, searches for the `nsample` nearest points within the corresponding batch segment of the `xyz` point cloud, and returns the indices sorted in ascending order of distance together with the Euclidean distances.

## Parameters

- `nsample(int)`: Number of nearest neighbors to sample.
- `xyz(Tensor)`: Source point cloud data in (x, y, z) 3D coordinates, with data type `float32`. Shape is `[N, 3]`, where `N` is the total number of source points of all concatenated batches.
- `offset(Tensor)`: Cumulative end indices of the source points per batch, with data type `int32`. Shape is `[B]`, where `B` is the number of batches, and `offset[-1] == N`.
- `new_xyz(Tensor)`: Query point data in (x, y, z) 3D coordinates, with data type `float32`. Shape is `[M, 3]`, where `M` is the total number of query points. Only when both `new_xyz` and `new_offset` are `None`, they fall back to `xyz`/`offset` together; providing only one of them raises an error.
- `new_offset(Tensor)`: Cumulative end indices of the query points per batch, with data type `int32`. Shape is `[B]`, and `new_offset[-1] == M`.

## Returns

- `idx(Tensor)`: Sampled indices sorted in ascending order of distance, with data type `int32`. Shape is `[M, nsample]`. If a batch contains fewer than `nsample` points, the unfilled slots are padded with `-1`.
- `dist(Tensor)`: Euclidean distances from each query point to its sampled points, with data type `float32`. Shape is `[M, nsample]`, with unfilled slots padded with `1e5` (i.e. `sqrt(1e10)`). The kernel internally computes and orders by squared distance; the API layer applies the square root, so callers always receive Euclidean distances.

## Constraints

1. `nsample` must be greater than 0 and no greater than 128.
2. `xyz` and `new_xyz` must be contiguous 2D float32 Tensors, and `offset` and `new_offset` must be 1D int32 Tensors; `new_xyz` and `new_offset` must be provided together or omitted together.
3. The number of batches must not exceed 512, and the number of source points per batch must be less than 2^31.
4. If a batch contains fewer than `nsample` points or is empty, the unfilled slots of that query point use `idx=-1` and `dist=1e5` as sentinels.
5. When distances are equal, points are selected in traversal order (first come, first served), and tie permutations are determined by the heap mechanism.
6. Performance is better when the number of points per batch is large.
7. The API layer uses row-major `[N, 3]`/`[M, 3]` layouts and converts them internally to transposed-contiguous `(3, N)`/`(3, M)` layouts (consistent with `furthest_point_sampling`); callers do not need to handle this.

## Supported Models

- <term>Atlas A2 Training Series Products</term>
- <term>Atlas A3 Training Series Products</term>
- <term>Ascend 950PR&950DT Series Products</term>

## Example

```python
import torch, torch_npu
from mx_driving import knn_query
xyz = torch.tensor([[1, 1, 1], [1, 2, 3], [2, 2, 2], [5, 5, 5]], dtype=torch.float32).npu()
offset = torch.tensor([4], dtype=torch.int32).npu()
idx, dist = knn_query(2, xyz, offset)
```
