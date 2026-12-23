# bev_pool_v3

## 接口原型

```python
mx_driving.bev_pool_v3(Tensor depth, Tensor feat, Tensor ranks_depth, Tensor ranks_feat, Tensor ranks_bev,
                       List[int] bev_feat_shape) -> Tensor
```

## 功能描述

BEV池化优化。`bev_pool_v1`和`bev_pool_v2`的NPU亲和版本，优先推荐使用。

## 参数说明

- `depth(Tensor或None)`：深度张量，数据类型为`float32`，shape为`[B, N, D_in, H_in, W_in]`。其中`B`为batch size，`N`为输入特征的数量，`D_in, H_in, W_in`分别代表输入深度、高度、宽度。WithoutDepth分支传入`None`。
- `feat(Tensor)`：特征张量，数据类型为`float32`。WithDepth分支的shape为`[B, N, H_in, W_in, C]`，WithoutDepth分支的shape为`[N_RANKS, C]`。其中`C`为通道数，`N_RANKS`为参与池化的索引条目数量。
- `ranks_depth(Tensor或None)`：深度索引张量，数据类型为`int32`，shape为`[N_RANKS]`。WithoutDepth分支传入`None`。
- `ranks_feat(Tensor或None)`：特征索引张量，数据类型为`int32`，shape为`[N_RANKS]`。WithoutDepth分支传入`None`。
- `ranks_bev(Tensor)`：BEV索引张量，数据类型为`int32`。WithDepth分支的shape为`[N_RANKS]`，表示一维BEV索引；WithoutDepth分支的shape为`[N_RANKS, 4]`，各列依次表示`h, w, d, b`坐标。
- `bev_feat_shape(List[int])`：输出BEV特征的形状配置，为长度为`5`的整数列表，各元素依次代表输出维度`B, D_out, H_out, W_out, C`。

## 返回值

- `bev_pooled_feat(Tensor)`：BEV池化后的特征张量，数据类型为`float32`。shape为`[B, C, D_out, H_out, W_out]`。

## 约束说明

以下`B, D_out, H_out, W_out, C`均指`bev_feat_shape`中的输出维度，索引区间均为左闭右开区间。

### 通用约束

- `C`必须为正整数且为8的倍数，`C <= 512`。
- 非`None`的ranks张量数据类型必须为`int32`。
- `N_RANKS`必须为正整数。
- $B \times D_{out} \times H_{out} \times W_{out} \le 2^{31}$。
- $B \times D_{out} \times H_{out} \times W_{out} \times C$可以超过$2^{31}$。

### 输入与索引约束

| 项目 | WithDepth（`depth`不为`None`） | WithoutDepth（`depth`为`None`） |
| --- | --- | --- |
| `N_RANKS` | 要求`N_RANKS <= 2^31` | 建议`N_RANKS <= 2^36` |
| `feat`的shape | `[B, N, H_in, W_in, C]` | `[N_RANKS, C]` |
| `ranks_depth` | shape为`[N_RANKS]`，取值范围为`[0, depth.numel())` | 必须为`None` |
| `ranks_feat` | shape为`[N_RANKS]`，取值范围为`[0, feat.numel() / C)` | 必须为`None` |
| `ranks_bev` | shape为`[N_RANKS]`，取值范围为`[0, B*D_out*H_out*W_out)` | shape为`[N_RANKS, 4]`，各列依次表示`h, w, d, b` |

上述约束同时适用于正向和反向。实际可用规模仍受通道数、设备UB大小、核数、任务切分的整数范围、框架及设备内存限制。

## 支持的型号

- <term>Atlas A2训练系列产品</term>
- <term>Atlas A3训练系列产品</term>
- <term>Ascend 950PR&950DT系列产品</term>

## 调用示例

bev_pool_v1 调用方式

```python
import torch, torch_npu
from mx_driving import bev_pool_v3
feat = torch.rand(4, 64).npu()
feat.requires_grad_()
geom_feat = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 3]], dtype=torch.int32).npu()
bev_feat_shape = [4, 1, 128, 128, 64]
bev_pooled_feat = bev_pool_v3(None, feat, None, None, geom_feat, bev_feat_shape)
bev_pooled_feat.backward(torch.ones_like(bev_pooled_feat))
```

bev_pool_v2 调用方式

```python
import torch, torch_npu
from mx_driving import bev_pool_v3
depth = torch.rand(2, 1, 8, 256, 256).npu()
feat = torch.rand(2, 1, 256, 256, 64).npu()
feat.requires_grad_()
depth.requires_grad_()
ranks_depth = torch.tensor([0, 1], dtype=torch.int32).npu()
ranks_feat = torch.tensor([0, 1], dtype=torch.int32).npu()
ranks_bev = torch.tensor([0, 1], dtype=torch.int32).npu()
bev_feat_shape = [2, 8, 256, 256, 64]
bev_pooled_feat = bev_pool_v3(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_feat_shape)
bev_pooled_feat.backward(torch.ones_like(bev_pooled_feat))
```

## 使用说明

`bev_pool_v3` 较[`bev_pool`](./bev_pool_v1.md)和[`bev_pool_v2`](./bev_pool_v2.md)做出了以下优化：

1. 避免使用`sort`来进行bev格子的排序，从而避免了相机特征和深度（v2）的重排序（在Ascend平台上不亲和，且收益不大）。
2. 避免计算`interval_starts`和`interval_lengths`，使用了原子加的方式并行处理一个bev格子的数据，当输出空间固定时，性能提升会随特征数（n_ranks）的增加而增加；另一方面，当输出空间过大（B\*D\*H\*W\*C数量级在1e8）时，性能的提升并不明显。

## 替换建议

可参考模型[BEVFusion](../../../../model_examples/BEVFusion)替换bev_pool，参考模型[BEVDet](../../../../model_examples/BEVDet)替换bev_pool_v2，更具体地，对于bev_pool，可以参考调用示例简单替换；对于bev_pool_v2，应该关注bev_pool_v2调用前的计算部分，一般叫`voxel_pooling_prepare_v2`函数，保留`ranks_feat`，`ranks_depth`，`ranks_bev`计算部分，去除之后的排序，`interval_lengths`和`interval_starts`的相关计算。
