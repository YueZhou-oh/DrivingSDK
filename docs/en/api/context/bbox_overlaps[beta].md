# bbox_overlaps[beta]

## Interface Prototype

```python
mx_driving.npu_bbox_overlaps(Tensor boxes_a, Tensor boxes_b, str mode='iou', bool is_aligned=False, float eps=1e-6) -> Tensor
```

## Description

Computes the IoU, IoF, or GIoU of two bounding boxes.

## Parameters

- `boxes_a` (Tensor): First set of bounding boxes. The data type is `float32`. The shape is `[M, 4]`. The 4 represents `x1`, `y1`, `x2`, and `y2`, which indicate the coordinates of the top-left and bottom-right corners of the box.
- `boxes_b` (Tensor): Second set of bounding boxes. The data type is `float32`. The shape is `[N, 4]`. The 4 represents `x1`, `y1`, `x2`, and `y2`, which indicate the coordinates of the top-left and bottom-right corners of the box.
- `mode` (str): When set to `"iou"`, the operator computes the intersection over union (IoU). When set to `"iof"`, the operator computes the intersection over foreground (IoF). When set to `"giou"`, the operator computes the generalized intersection over union (GIoU). The default value is `"iou"`.
- `is_aligned` (bool): When set to `True`, the operator computes the results only between paired boxes. When set to `False`, the operator computes the results between every pair of boxes. The default value is `False`.
- `eps` (float): Small value added to the denominator to ensure numerical stability. The default value is 1e-6.

## Returns

- `ious` (Tensor): Tensor that contains the IoU, IoF, or GIoU of the two sets of bounding boxes. The data type is `float32`. The shape is `[M]` when `is_aligned=True` or `[M, N]` when `is_aligned=False`.

## Constraints

- The value range of `mode` is `{'iou', 'iof', 'giou'}`.
- The dimensions of `boxes_a` and `boxes_b` must be at least 2-D.
- The last dimension of `boxes_a` and `boxes_b` must be 4.
- The batch dimensions of `boxes_a` and `boxes_b` must be the same.
- When `is_aligned=True`, `M` must be equal to `N`.
- When `is_aligned=False`, the product of the number of boxes `M` in `boxes_a` and the number of boxes `N` in `boxes_b` does not exceed 900 million.

## Supported Products

- <term>Atlas A2 training products</term>
- <term>Atlas A3 training products</term>
- <term>Ascend 950PR&950DT products</term>

## Example

```python
import torch, torch_npu
from mx_driving import npu_bbox_overlaps
boxes_a = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=torch.float32).npu()
boxes_b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=torch.float32).npu()
# Non-aligned mode, the shape is [2, 2]
ious = npu_bbox_overlaps(boxes_a, boxes_b, mode="iou", is_aligned=False)
# Aligned mode, the shape is [2]
ious = npu_bbox_overlaps(boxes_a, boxes_b, mode="giou", is_aligned=True)
```
