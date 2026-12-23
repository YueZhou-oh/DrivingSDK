# hungarian_match[beta]

## Interface Prototype

```python
mx_driving.hungarian_match(Tensor cost_matrix) -> Tuple[Tensor, Tensor]
```

## Description

Solves the Linear Assignment Problem (LAP), that is, given a cost matrix, it finds a set of row-column matches that minimizes the total cost. This operator is implemented based on the Hungarian algorithm (also known as the Kuhn-Munkres algorithm) and is functionally equivalent to `scipy.optimize.linear_sum_assignment`.

## Parameters

- `cost_matrix` (Tensor): Cost matrix. The data type is `float32`. The shape is `[N, M]`, where `N` is the number of rows and `M` is the number of columns.

## Returns

- `row_ind` (Tensor): Row indices of the optimal assignment. The data type is `int32`. The shape is `[min(N, M)]`.
- `col_ind` (Tensor): Column indices of the optimal assignment. The data type is `int32`. The shape is `[min(N, M)]`.

The value of $\sum_{i} \text{cost\_matrix}[\text{row\_ind}[i], \text{col\_ind}[i]]$ is the minimum among all feasible assignments.

## Constraints

1. The data type of the input cost matrix `cost_matrix` supports only `float32`.
2. The current version supports `N` and `M` only when they are less than or equal to 1024.

## Supported Products

- <term>Atlas A2 training products</term>
- <term>Atlas A3 training products</term>
- <term>Ascend 950PR&950DT products</term>

## Example

```python
import torch
import torch_npu
from mx_driving import hungarian_match

cost_matrix = torch.tensor([
    [10, 5, 13],
    [3, 6, 1],
    [7, 8, 4]
], dtype=torch.float32).npu()

row_ind, col_ind = hungarian_match(cost_matrix)
```
