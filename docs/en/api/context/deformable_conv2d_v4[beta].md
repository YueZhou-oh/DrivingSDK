# deformable_conv2d_v4(DCNv4Function.apply)

## Interface Prototype

```python
mx_driving.deformable_conv2d_v4(Tensor value, Tensor offset_mask, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int group, int group_channels, float offset_scale, int im2col_step, int remove_center) -> Tensor
```

## Description

DCNv4 deformable convolution. The operator reads the offsets and attention mask for each output position and group, performs bilinear sampling on the input feature map, and aggregates the weighted sampling results of the channels in the same group. The interface supports automatic differentiation, and the backward computation returns the gradients of `value` and `offset_mask`.

## Parameters

- `value` (Tensor): Input features. The data type is `float32`. The shape is `(n, h_in, w_in, c)`, where `n` is the batch size, `h_in` is the height of the input feature map, `w_in` is the width of the input feature map, and `c` is the number of input channels. The value must satisfy `c = group * group_channels`.
- `offset_mask` (Tensor): Offsets and attention mask. The data type is `float32`. The shape is `(n, h_out, w_out, p)`, where `h_out` is the height of the output feature map, `w_out` is the width of the output feature map, and `p` corresponds to the number of valid sampling points rounded up to a multiple of 8. Within each group, the values are arranged in the order `dx0, dy0, ..., mask0, ...`, and the mask values are used directly as attention weights.
- `kernel_h` (int): Height of the convolution kernel. The value must be greater than 0.
- `kernel_w` (int): Width of the convolution kernel. The value must be greater than 0.
- `stride_h` (int): Stride in the height direction. The value must be greater than 0.
- `stride_w` (int): Stride in the width direction. The value must be greater than 0.
- `pad_h` (int): Padding size in the height direction. The value must be greater than or equal to 0.
- `pad_w` (int): Padding size in the width direction. The value must be greater than or equal to 0.
- `dilation_h` (int): Dilation size in the height direction. The value must be greater than 0.
- `dilation_w` (int): Dilation size in the width direction. The value must be greater than 0.
- `group` (int): Number of channel groups. The value must be greater than 0.
- `group_channels` (int): Number of channels in each group. The value must be greater than 0 and must not exceed 512.
- `offset_scale` (float): Scaling factor of the offsets. The value must be a finite floating-point number.
- `im2col_step` (int): Parameter retained for compatibility with the CUDA interface. It does not participate in the computation in the current NPU implementation.
- `remove_center` (int): Whether to remove the center sampling point. The value is 0 or 1.

## Returns

- `output` (Tensor): Output features. The data type is `float32`. The shape is `(n, h_out, w_out, c)`, where `n` is the batch size, `h_out` is the height of the output feature map, `w_out` is the width of the output feature map, and `c` is the same as the number of input channels.

## Supported Products

- <term>Atlas A2 training products</term>
- <term>Atlas A3 training products</term>
- <term>Ascend 950PR&950DT products</term>

## Constraints

1. Let `k = kernel_h * kernel_w - remove_center`. `k` must be greater than 0, and `kernel_h * kernel_w` must not exceed 225.
2. `h_out` and `w_out` must satisfy the following conditions:
    $$
    h_{out}=(h_{in}+2*pad_h-(dilation_h*(kernel_h-1)+1))/stride_h+1 \\
    w_{out}=(w_{in}+2*pad_w-(dilation_w*(kernel_w-1)+1))/stride_w+1
    $$
3. The last dimension of `offset_mask` must satisfy `p = AlignUp(group * k * 3, 8)`.
4. The input tensors must contain finite `float32` values, and the related multiplication and addition results must not exceed the range representable by `float32`.
5. `n * h_out * w_out` must be greater than 0 and must not exceed 2^24.
6. `h_in * w_in * c` and `n * h_in * w_in * c` must not exceed `INT32_MAX`.
7. When you use automatic differentiation, the shape of the upstream gradient must be `(n, h_out, w_out, c)`, and the data type must be finite `float32` values.

## Example

```python
import torch
import torch_npu
from mx_driving import DCNv4Function, deformable_conv2d_v4

n, h_in, w_in, group, group_channels = 1, 8, 8, 2, 16
c = group * group_channels
kernel_h, kernel_w = 3, 3
stride_h, stride_w = 1, 1
pad_h, pad_w = 1, 1
dilation_h, dilation_w = 1, 1
offset_scale = 1.0
im2col_step = 1
remove_center = 0

h_out = (h_in + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) // stride_h + 1
w_out = (w_in + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) // stride_w + 1
k = kernel_h * kernel_w - remove_center
p = (group * k * 3 + 7) // 8 * 8

value = torch.randn((n, h_in, w_in, c)).npu().requires_grad_()
offset_mask = torch.randn((n, h_out, w_out, p)).npu().requires_grad_()
output = deformable_conv2d_v4(value, offset_mask, kernel_h, kernel_w,
    stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, group,
    group_channels, offset_scale, im2col_step, remove_center)
output = DCNv4Function.apply(value, offset_mask, kernel_h, kernel_w,
    stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, group,
    group_channels, offset_scale, im2col_step, remove_center)
output.backward(torch.ones_like(output))
```
