# deformable_conv2d_v4(DCNv4Function.apply)

## 接口原型

```python
mx_driving.deformable_conv2d_v4(Tensor value, Tensor offset_mask, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int group, int group_channels, float offset_scale, int im2col_step, int remove_center) -> Tensor
```

## 功能描述

DCNv4 可变形卷积。算子按输出位置和分组读取偏移量与注意力掩码，在输入特征图上做双线性采样，并将同组通道的采样结果加权聚合。该接口支持自动求导，反向计算会返回 `value` 和 `offset_mask` 的梯度。

## 参数说明

- `value(Tensor)`：输入特征，数据类型为`float32`，shape为`(n, h_in, w_in, c)`，其中`n`为batch size，`h_in`为输入特征图的高，`w_in`为输入特征图的宽，`c`为输入通道数，且需满足`c = group * group_channels`。
- `offset_mask(Tensor)`：偏移量和注意力掩码，数据类型为`float32`，shape为`(n, h_out, w_out, p)`，其中`h_out`为输出特征图的高，`w_out`为输出特征图的宽，`p`按有效采样点数向上对齐到8。每个group内部按`dx0, dy0, ..., mask0, ...`排列，掩码值直接作为注意力权重使用。
- `kernel_h(int)`：卷积核高，需要大于0。
- `kernel_w(int)`：卷积核宽，需要大于0。
- `stride_h(int)`：高度方向步长，需要大于0。
- `stride_w(int)`：宽度方向步长，需要大于0。
- `pad_h(int)`：高度方向填充大小，需要大于等于0。
- `pad_w(int)`：宽度方向填充大小，需要大于等于0。
- `dilation_h(int)`：高度方向空洞大小，需要大于0。
- `dilation_w(int)`：宽度方向空洞大小，需要大于0。
- `group(int)`：通道分组数，需要大于0。
- `group_channels(int)`：每组通道数，需要大于0且不超过512。
- `offset_scale(float)`：偏移量缩放系数，需为有限浮点数。
- `im2col_step(int)`：为兼容CUDA接口保留的参数，当前NPU实现不参与计算。
- `remove_center(int)`：是否移除中心采样点，取值为0或1。

## 返回值

- `output(Tensor)`：输出特征，数据类型为`float32`，shape为`(n, h_out, w_out, c)`，其中`n`为batch size，`h_out`为输出特征图的高，`w_out`为输出特征图的宽，`c`与输入通道数相同。

## 支持的型号

- <term>Atlas A2 训练系列产品</term>
- <term>Atlas A3 训练系列产品</term>
- <term>Ascend 950PR&950DT系列产品</term>

## 约束说明

1. 记`k = kernel_h * kernel_w - remove_center`，则`k`需大于0，`kernel_h * kernel_w`需不超过225。
2. `h_out`和`w_out`需满足以下条件：
    $$
    h_{out}=(h_{in}+2*pad_h-(dilation_h*(kernel_h-1)+1))/stride_h+1 \\
    w_{out}=(w_{in}+2*pad_w-(dilation_w*(kernel_w-1)+1))/stride_w+1
    $$
3. `offset_mask`最后一维需满足`p = AlignUp(group * k * 3, 8)`。
4. 输入张量需为有限`float32`数值，且相关乘加结果不应超出`float32`表示范围。
5. `n * h_out * w_out`需大于0且不超过`2^24`。
6. `h_in * w_in * c`与`n * h_in * w_in * c`需不超过`INT32_MAX`。
7. 使用自动求导时，上游梯度shape需为`(n, h_out, w_out, c)`，且数据类型为有限`float32`数值。

## 调用示例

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
