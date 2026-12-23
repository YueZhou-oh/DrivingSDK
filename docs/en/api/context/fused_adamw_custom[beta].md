# fused_adamw_custom[beta]

## Interface Prototype

```python
mx_driving.fused_adamw_custom(Tensor combined_param, Tensor combined_grad, Tensor exp_avg, Tensor exp_avg_sq, Tensor max_exp_avg_sq, float lr, float beta1, float beta2, float weight_decay, float eps, int step, bool amsgrad) -> None
```

## Description

Updates AdamW parameters in place. This operator implements the parameter update logic of the AdamW optimizer and is used for parameter optimization during model training.

The calculation formulas are as follows:

$$
g_t = \nabla f(\theta_{t-1})
$$

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{v}_t = \begin{cases} \max(\hat{v}_{t-1}, v_t) & \text{if amsgrad=True} \\ v_t & \text{if amsgrad=False} \end{cases}
$$

$$
denom = \sqrt{\hat{v}_t / (1 - \beta_2^t)} + \epsilon
$$

$$
\hat{m}_t = m_t / (1 - \beta_1^t)
$$

$$
\theta_t = \theta_{t-1}(1 - \eta\lambda) - \eta \frac{\hat{m}_t}{denom}
$$

The correspondence between the parameters and the symbols in the formulas is as follows:

- `combined_param`: $\theta$, the parameter to be updated
- `combined_grad`: $\nabla f(\theta_{t-1})$, the original gradient
- `exp_avg`: $m_t$, the first-order moment estimate
- `exp_avg_sq`: $v_t$, the second-order moment estimate
- `max_exp_avg_sq`: $\hat{v}_t$, the maximum second-order moment estimate (AMSGrad variant)
- `lr`: $\eta$, the learning rate
- `beta1`: $\beta_1$, the exponential decay rate of the first-order moment
- `beta2`: $\beta_2$, the exponential decay rate of the second-order moment
- `weight_decay`: $\lambda$, the weight decay coefficient
- `eps`: $\epsilon$, the numerical stability constant
- `step`: $t$, the current optimization step

## Parameters

- `combined_param` (Tensor): Parameter tensor to be updated. The operator updates it in place. The data type is `float32`, `float16`, or `bfloat16`.
- `combined_grad` (Tensor): Gradient tensor. The data type is `float32`, `float16`, or `bfloat16`.
- `exp_avg` (Tensor): First-order moment estimate. The operator updates it in place. The data type is `float32`, `float16`, or `bfloat16`.
- `exp_avg_sq` (Tensor): Second-order moment estimate. The operator updates it in place. The data type is `float32`, `float16`, or `bfloat16`.
- `max_exp_avg_sq` (Tensor): Maximum second-order moment estimate, used for the AMSGrad variant. The operator updates it in place. The data type is `float32`, `float16`, or `bfloat16`.
- `lr` (float): Learning rate.
- `beta1` (float): Exponential decay rate of the first-order moment.
- `beta2` (float): Exponential decay rate of the second-order moment.
- `weight_decay` (float): Weight decay coefficient.
- `eps` (float): Small constant for numerical stability.
- `step` (int): Current optimization step.
- `amsgrad` (bool): Whether to use the AMSGrad variant.

## Returns

No return value. The operator works in place.

## Constraints

1. The shape and data type of the input tensors `combined_param`, `combined_grad`, `exp_avg`, `exp_avg_sq`, and `max_exp_avg_sq` must be the same.
2. This operator works in place and directly modifies the input tensors `combined_param`, `exp_avg`, `exp_avg_sq`, and `max_exp_avg_sq`.
3. When `amsgrad` is `False`, the operator does not use the `max_exp_avg_sq` parameter.

## Supported Products

- Atlas A2 training products
- Atlas A3 training products
- Ascend 950PR&950DT products

## Example

```python
import torch
import torch_npu
from mx_driving import fused_adamw_custom

# Initialize the parameters and gradients
param = torch.randn(1024, 1024, dtype=torch.float32).npu()
grad = torch.randn(1024, 1024, dtype=torch.float32).npu()
exp_avg = torch.zeros_like(param)
exp_avg_sq = torch.zeros_like(param)
max_exp_avg_sq = torch.zeros_like(param)

# Set the optimizer parameters
lr = 0.001
beta1 = 0.9
beta2 = 0.999
weight_decay = 0.01
eps = 1e-8
step = 1
amsgrad = True

# Perform the parameter update
fused_adamw_custom(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, lr, beta1, beta2, weight_decay, eps, step, amsgrad)
```
