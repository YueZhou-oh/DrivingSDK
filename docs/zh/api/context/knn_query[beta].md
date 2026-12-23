# knn_query[beta]

## 接口原型

```python
mx_driving.knn_query(int nsample, Tensor xyz, Tensor offset, Tensor new_xyz=None, Tensor new_offset=None) -> tuple(Tensor, Tensor)
```

## 功能描述

对`new_xyz`中的每个查询点，在其所属batch对应的`xyz`点云分段中查找距离最近的`nsample`个点，返回按距离升序排列的索引值及对应的欧氏距离。

## 参数说明

- `nsample(int)`：采样的近邻点数量。
- `xyz(Tensor)`：源点云数据，表示(x, y, z)三维坐标，数据类型为`float32`。shape为`[N, 3]`，其中`N`为所有batch拼接后源点云的总点数。
- `offset(Tensor)`：各batch源点云的累计结束索引，数据类型为`int32`。shape为`[B]`，其中`B`为batch数量，满足`offset[-1] == N`。
- `new_xyz(Tensor)`：查询点数据，表示(x, y, z)三维坐标，数据类型为`float32`。shape为`[M, 3]`，其中`M`为查询点的总点数。仅当`new_xyz`与`new_offset`同时为`None`时，两者一起缺省回退为`xyz`/`offset`；只传其一将报错。
- `new_offset(Tensor)`：各batch查询点的累计结束索引，数据类型为`int32`。shape为`[B]`，满足`new_offset[-1] == M`。

## 返回值

- `idx(Tensor)`：采样后的索引数据，按距离升序排列，数据类型为`int32`。shape为`[M, nsample]`。batch内点数不足`nsample`时，未满位填充`-1`。
- `dist(Tensor)`：查询点到对应采样点的欧氏距离，数据类型为`float32`。shape为`[M, nsample]`，未满位填充`1e5`（即`sqrt(1e10)`）。内核内部按平方距离计算并以此为排序依据，由接口层开方后返回，调用方拿到的始终是欧氏距离。

## 约束说明

1. `nsample`必须>0且<=128。
2. `xyz`和`new_xyz`必须是float32类型的2维连续Tensor，`offset`和`new_offset`必须是int32类型的1维Tensor；`new_xyz`与`new_offset`必须同时提供或同时缺省。
3. batch数量不能超过512，单batch源点数需小于2^31。
4. batch内点数不足`nsample`或batch为空时，该查询点未满位以`idx=-1`、`dist=1e5`作为哨兵值。
5. 距离相同时按点遍历顺序先到先得，tie排列由堆机制决定。
6. 性能在单batch点数较大的场景下较优。
7. 接口层使用`[N, 3]`/`[M, 3]`行主布局，内部自动转换为`(3, N)`/`(3, M)`转置连续布局（与`furthest_point_sampling`一致），调用方无需感知。

## 支持的型号

- <term>Atlas A2训练系列产品</term>
- <term>Atlas A3训练系列产品</term>
- <term>Ascend 950PR&950DT系列产品</term>

## 调用示例

```python
import torch, torch_npu
from mx_driving import knn_query
xyz = torch.tensor([[1, 1, 1], [1, 2, 3], [2, 2, 2], [5, 5, 5]], dtype=torch.float32).npu()
offset = torch.tensor([4], dtype=torch.int32).npu()
idx, dist = knn_query(2, xyz, offset)
```
