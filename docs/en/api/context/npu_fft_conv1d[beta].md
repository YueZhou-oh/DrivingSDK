# npu_fft_conv1d[beta]

## Interface Prototype

```python
mx_driving.npu_fft_conv1d(Tensor x, Tensor weight, bool allow_hf32=False) -> Tensor
```

## Description

Causal depthwise one-dimensional convolution (causal depthwise Conv1D). Each channel is computed independently, with no summation across channels:

$$
y[b,h,t] = \sum_{j=0}^{K-1} x[b,h,\,t-j] \cdot k[h,j], \qquad t = 0,1,\dots,L-1
$$

where $x[b,h,\tau] = 0$ when $\tau < 0$ (causal zero padding).

This operator supports backpropagation.

## Parameters

- `x` (Tensor): Input sequence. The data type is `float32`. The shape is `(B, H, L)`, where `B` is the batch size, `H` is the number of channels, and `L` is the sequence length.
- `weight` (Tensor): Convolution kernel. The data type is `float32`. The shape is `(H, K)`, where `H` is the number of channels (which must be the same as that of `x`) and `K` is the kernel length.
- `allow_hf32` (bool): Optional parameter. Default: `False`. Controls whether the matrix multiplication inside the operator uses `hf32` as the intermediate computation format. This parameter takes effect only on <term>Ascend 950PR&950DT products</term>. On other models, it is ignored.

## Returns

- `output` (Tensor): Output tensor. The data type is `float32`. The shape is `(B, H, L)`, which is the same as that of the input `x`.

## Supported Products

- <term>Atlas A2 training products</term>
- <term>Atlas A3 training products</term>
- <term>Ascend 950PR&950DT products</term>

## Constraints

1. The data types of both `x` and `weight` support only `float32`.
2. The number of channels of `x` must be the same as that of `weight`, that is, `x.size(1) == weight.size(0)`.
3. The kernel length must not exceed the sequence length, that is, $K \le L$.
4. When `allow_hf32=True`, the matrix multiplication uses the `hf32` intermediate computation format, which provides higher throughput but **lower mantissa precision than strict float32**. By default, this parameter is disabled, that is, the strict float32 path is used. This parameter takes effect only on <term>Ascend 950PR&950DT products</term>.

## Example

```python
import torch
import torch_npu
from mx_driving import npu_fft_conv1d, FftConv1dFunction

B, H, L, K = 4, 32, 4096, 512

x = torch.randn(B, H, L).npu()
weight = torch.randn(H, K).npu()
x.requires_grad_()
weight.requires_grad_()

# Positional arguments
output = npu_fft_conv1d(x, weight)

# Keyword arguments
output = npu_fft_conv1d(x=x, weight=weight, allow_hf32=False)

output.backward(torch.ones_like(output))
```
