# pylint: disable=too-many-locals
from collections import namedtuple

import numpy as np
import torch
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests
import math
import mx_driving

# 与 CUDA 接口保持兼容的固定参数；NPU kernel 不使用 im2col 分块。
IM2COL_STEP = 256


def _output_size(h_in, w_in, kh, kw, sh, sw, ph, pw, dh, dw):
    h_out = (h_in + 2 * ph - (dh * (kh - 1) + 1)) // sh + 1
    w_out = (w_in + 2 * pw - (dw * (kw - 1) + 1)) // sw + 1
    return h_out, w_out


def _f32(x):
    return np.asarray(x, dtype=np.float32)


def _scalar_f32(x):
    return np.float32(x)


def _stable_softmax_f32(x):
    x = _f32(x)
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _check_inputs(
    value,
    offset_mask,
    group,
    group_channels,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    remove_center,
):
    B, H, W, C = value.shape
    if C != group * group_channels:
        raise ValueError(f"value channels {C} != group * group_channels ({group} * {group_channels})")

    B2, H_out, W_out, P = offset_mask.shape
    if B2 != B:
        raise ValueError("value and offset_mask batch mismatch")

    K = kernel_h * kernel_w - (1 if remove_center else 0)
    padded = (group * K * 3 + 7) // 8 * 8
    if P != padded:
        raise ValueError(f"offset last dim {P} != align8(G*K*3) = {padded}")

    expect_h = (H + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) // stride_h + 1
    expect_w = (W + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) // stride_w + 1
    if (H_out, W_out) != (expect_h, expect_w):
        raise ValueError(f"offset spatial shape {(H_out, W_out)} != expected {(expect_h, expect_w)}")


def dcnv4_forward(  # pylint: disable=too-many-nested-blocks
    value,
    offset_mask,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    group,
    group_channels,
    offset_scale=1.0,
    remove_center=False,
    softmax=False,
):
    """DCNv4 forward in float32. Output shape is [B, H_out, W_out, C]."""
    value = _f32(value)
    offset_mask = _f32(offset_mask)
    offset_scale = _scalar_f32(offset_scale)

    _check_inputs(
        value,
        offset_mask,
        group,
        group_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        remove_center,
    )

    B, H, W, C = value.shape
    _, H_out, W_out, _ = offset_mask.shape
    G = group
    D = group_channels
    K = kernel_h * kernel_w - (1 if remove_center else 0)
    output = np.zeros((B, H_out, W_out, C), dtype=np.float32)

    half_w = (dilation_w * (kernel_w - 1)) >> 1
    half_h = (dilation_h * (kernel_h - 1)) >> 1
    center_w = kernel_w // 2
    center_h = kernel_h // 2

    for b in range(B):
        for h in range(H_out):
            for w in range(W_out):
                p0_w = _scalar_f32(half_w - pad_w + w * stride_w)
                p0_h = _scalar_f32(half_h - pad_h + h * stride_h)
                p0_w_ = p0_w - _scalar_f32(half_w) * offset_scale
                p0_h_ = p0_h - _scalar_f32(half_h) * offset_scale

                block = offset_mask[b, h, w]
                for g in range(G):
                    base = g * K * 3
                    masks = _f32(block[base + 2 * K : base + 3 * K])
                    if softmax:
                        masks = _stable_softmax_f32(masks)

                    m = 0
                    for i in range(kernel_w):
                        for j in range(kernel_h):
                            if remove_center and i == center_w and j == center_h:
                                continue

                            ox = block[base + 2 * m]
                            oy = block[base + 2 * m + 1]
                            mask_k = masks[m]
                            w_im = p0_w_ + (_scalar_f32(i * dilation_w) + ox) * offset_scale
                            h_im = p0_h_ + (_scalar_f32(j * dilation_h) + oy) * offset_scale

                            if _scalar_f32(-1.0) < h_im < _scalar_f32(H) and _scalar_f32(-1.0) < w_im < _scalar_f32(W):
                                h_low = math.floor(h_im)
                                w_low = math.floor(w_im)
                                h_high = h_low + 1
                                w_high = w_low + 1
                                lh = _scalar_f32(h_im - h_low)
                                lw = _scalar_f32(w_im - w_low)
                                hh = _scalar_f32(1.0) - lh
                                hw = _scalar_f32(1.0) - lw
                                w1 = hh * hw
                                w2 = hh * lw
                                w3 = lh * hw
                                w4 = lh * lw

                                v1 = (
                                    value[b, h_low, w_low, g * D : (g + 1) * D]
                                    if h_low >= 0 and w_low >= 0
                                    else np.zeros(D, dtype=np.float32)
                                )
                                v2 = (
                                    value[b, h_low, w_high, g * D : (g + 1) * D]
                                    if h_low >= 0 and w_high < W
                                    else np.zeros(D, dtype=np.float32)
                                )
                                v3 = (
                                    value[b, h_high, w_low, g * D : (g + 1) * D]
                                    if h_high < H and w_low >= 0
                                    else np.zeros(D, dtype=np.float32)
                                )
                                v4 = (
                                    value[b, h_high, w_high, g * D : (g + 1) * D]
                                    if h_high < H and w_high < W
                                    else np.zeros(D, dtype=np.float32)
                                )

                                output[b, h, w, g * D : (g + 1) * D] += mask_k * (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4)
                            m += 1
    return output


def dcnv4_backward(  # pylint: disable=too-many-nested-blocks
    value,
    offset_mask,
    grad_output,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    group,
    group_channels,
    offset_scale=1.0,
    remove_center=False,
    softmax=False,
):
    """DCNv4 backward in float32. Results match the NPU calculation dtype."""
    value = _f32(value)
    offset_mask = _f32(offset_mask)
    grad_output = _f32(grad_output)
    offset_scale = _scalar_f32(offset_scale)

    _check_inputs(
        value,
        offset_mask,
        group,
        group_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        remove_center,
    )

    B, H, W, C = value.shape
    _, H_out, W_out, _ = offset_mask.shape
    G = group
    D = group_channels
    K = kernel_h * kernel_w - (1 if remove_center else 0)

    grad_input = np.zeros_like(value, dtype=np.float32)
    grad_offset = np.zeros_like(offset_mask, dtype=np.float32)

    half_w = (dilation_w * (kernel_w - 1)) >> 1
    half_h = (dilation_h * (kernel_h - 1)) >> 1
    center_w = kernel_w // 2
    center_h = kernel_h // 2

    for b in range(B):
        for h in range(H_out):
            for w in range(W_out):
                p0_w = _scalar_f32(half_w - pad_w + w * stride_w)
                p0_h = _scalar_f32(half_h - pad_h + h * stride_h)
                p0_w_ = p0_w - _scalar_f32(half_w) * offset_scale
                p0_h_ = p0_h - _scalar_f32(half_h) * offset_scale

                block = offset_mask[b, h, w]
                for g in range(G):
                    base = g * K * 3
                    masks = _f32(block[base + 2 * K : base + 3 * K])
                    if softmax:
                        masks = _stable_softmax_f32(masks)

                    r = np.zeros(K, dtype=np.float32)
                    m = 0
                    for i in range(kernel_w):
                        for j in range(kernel_h):
                            if remove_center and i == center_w and j == center_h:
                                continue

                            ox = block[base + 2 * m]
                            oy = block[base + 2 * m + 1]
                            mask_k = masks[m]
                            w_im = p0_w_ + (_scalar_f32(i * dilation_w) + ox) * offset_scale
                            h_im = p0_h_ + (_scalar_f32(j * dilation_h) + oy) * offset_scale

                            if not (
                                _scalar_f32(-1.0) < h_im < _scalar_f32(H) and _scalar_f32(-1.0) < w_im < _scalar_f32(W)
                            ):
                                m += 1
                                continue

                            h_low = math.floor(h_im)
                            w_low = math.floor(w_im)
                            h_high = h_low + 1
                            w_high = w_low + 1
                            lh = _scalar_f32(h_im - h_low)
                            lw = _scalar_f32(w_im - w_low)
                            hh = _scalar_f32(1.0) - lh
                            hw = _scalar_f32(1.0) - lw
                            w1 = hh * hw
                            w2 = hh * lw
                            w3 = lh * hw
                            w4 = lh * lw

                            valid1 = h_low >= 0 and w_low >= 0
                            valid2 = h_low >= 0 and w_high < W
                            valid3 = h_high < H and w_low >= 0
                            valid4 = h_high < H and w_high < W

                            grad_w = np.float32(0.0)
                            grad_h = np.float32(0.0)
                            grad_a = np.float32(0.0)

                            for d in range(D):
                                gd = grad_output[b, h, w, g * D + d]
                                v1 = value[b, h_low, w_low, g * D + d] if valid1 else np.float32(0.0)
                                v2 = value[b, h_low, w_high, g * D + d] if valid2 else np.float32(0.0)
                                v3 = value[b, h_high, w_low, g * D + d] if valid3 else np.float32(0.0)
                                v4 = value[b, h_high, w_high, g * D + d] if valid4 else np.float32(0.0)

                                grad_w += gd * (-hh * v1 + hh * v2 - lh * v3 + lh * v4)
                                grad_h += gd * (-hw * v1 - lw * v2 + hw * v3 + lw * v4)
                                grad_a += gd * (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4)

                                if valid1:
                                    grad_input[b, h_low, w_low, g * D + d] += gd * mask_k * w1
                                if valid2:
                                    grad_input[b, h_low, w_high, g * D + d] += gd * mask_k * w2
                                if valid3:
                                    grad_input[b, h_high, w_low, g * D + d] += gd * mask_k * w3
                                if valid4:
                                    grad_input[b, h_high, w_high, g * D + d] += gd * mask_k * w4

                            grad_offset[b, h, w, base + 2 * m] = offset_scale * mask_k * grad_w
                            grad_offset[b, h, w, base + 2 * m + 1] = offset_scale * mask_k * grad_h
                            r[m] = grad_a
                            m += 1

                    if softmax:
                        s = np.sum(masks * r)
                        for i in range(K):
                            grad_offset[b, h, w, base + 2 * K + i] = masks[i] * r[i] - masks[i] * s
                    else:
                        for i in range(K):
                            grad_offset[b, h, w, base + 2 * K + i] = r[i]

    return grad_input, grad_offset


@golden_data_cache(__file__)
def cpu_gen_inputs(shape):
    b, h_in, w_in, group, group_channels, kh, kw, sh, sw, ph, pw, dh, dw, remove_center, _ = shape
    channels = group * group_channels
    h_out, w_out = _output_size(h_in, w_in, kh, kw, sh, sw, ph, pw, dh, dw)
    k = kh * kw - (1 if remove_center else 0)
    padded = (group * k * 3 + 7) // 8 * 8

    value = torch.rand(b, h_in, w_in, channels) * 2 - 1
    offset_mask = torch.rand(b, h_out, w_out, padded) * 2 - 1
    grad_output = torch.rand(b, h_out, w_out, channels) * 2 - 1

    value = value.to(torch.float32)
    offset_mask = offset_mask.to(torch.float32)
    grad_output = grad_output.to(torch.float32)
    return value, offset_mask, grad_output


@golden_data_cache(__file__)
def deformable_conv2d_v4_cpu(value, offset_mask, grad_output, shape):
    _, _, _, group, group_channels, kh, kw, sh, sw, ph, pw, dh, dw, remove_center, offset_scale = shape
    output = dcnv4_forward(
        value.numpy(),
        offset_mask.numpy(),
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        group,
        group_channels,
        offset_scale=offset_scale,
        remove_center=remove_center,
        softmax=False,
    )
    grad_value, grad_offset_mask = dcnv4_backward(
        value.numpy(),
        offset_mask.numpy(),
        grad_output.numpy(),
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        group,
        group_channels,
        offset_scale=offset_scale,
        remove_center=remove_center,
        softmax=False,
    )
    return output.astype(np.float32), grad_value.astype(np.float32), grad_offset_mask.astype(np.float32)


ExecResults = namedtuple("ExecResults", ["output", "grad_value", "grad_offset_mask"])
Inputs = namedtuple("Inputs", ["value", "offset_mask", "grad_output"])


class TestDeformableConv2dV4(TestCase):
    def gen_inputs(self, shape):
        value, offset_mask, grad_output = cpu_gen_inputs(shape)

        npu_value = value.npu()
        npu_offset_mask = offset_mask.npu()
        npu_grad_output = grad_output.npu()
        npu_value.requires_grad_()
        npu_offset_mask.requires_grad_()

        return Inputs(value, offset_mask, grad_output), Inputs(npu_value, npu_offset_mask, npu_grad_output)

    def cpu_to_exec(self, cpu_inputs, shape):
        output, grad_value, grad_offset_mask = deformable_conv2d_v4_cpu(
            cpu_inputs.value, cpu_inputs.offset_mask, cpu_inputs.grad_output, shape
        )
        return ExecResults(output=output, grad_value=grad_value, grad_offset_mask=grad_offset_mask)

    def npu_to_exec(self, npu_inputs, shape):
        _, _, _, group, group_channels, kh, kw, sh, sw, ph, pw, dh, dw, remove_center, offset_scale = shape
        npu_output = mx_driving.deformable_conv2d_v4(
            npu_inputs.value,
            npu_inputs.offset_mask,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
            group,
            group_channels,
            offset_scale,
            IM2COL_STEP,
            int(remove_center),
        )
        npu_output.backward(npu_inputs.grad_output)
        return ExecResults(
            output=npu_output.detach().cpu().numpy(),
            grad_value=npu_inputs.value.grad.cpu().numpy(),
            grad_offset_mask=npu_inputs.offset_mask.grad.cpu().numpy(),
        )

    def run_case(self, shape):
        cpu_inputs, npu_inputs = self.gen_inputs(shape)
        cpu_results = self.cpu_to_exec(cpu_inputs, shape)
        npu_results = self.npu_to_exec(npu_inputs, shape)
        self.assertRtolEqual(cpu_results.output, npu_results.output)
        self.assertRtolEqual(cpu_results.grad_value, npu_results.grad_value)
        self.assertRtolEqual(cpu_results.grad_offset_mask, npu_results.grad_offset_mask)

    def test_small(self):
        shape = [1, 4, 4, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_remove_center(self):
        shape = [1, 4, 4, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, True, 1.0]
        self.run_case(shape)

    def test_batch_two_remove_center(self):
        shape = [2, 4, 4, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, True, 1.0]
        self.run_case(shape)

    def test_multi_batch_and_group(self):
        shape = [2, 5, 5, 4, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_batch_four(self):
        shape = [4, 6, 6, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_batch_eight(self):
        shape = [8, 5, 5, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_batch_sixteen(self):
        shape = [16, 4, 4, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_batch_thirty_two(self):
        shape = [32, 4, 4, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_group_one(self):
        shape = [1, 6, 6, 1, 16, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_group_three_offset_tail_padding(self):
        shape = [1, 5, 5, 3, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_group_eight_offset_aligned(self):
        shape = [1, 8, 8, 8, 16, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_group_channels_unaligned(self):
        shape = [1, 4, 4, 2, 9, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_group_channels_65_unaligned(self):
        shape = [1, 12, 12, 4, 65, 3, 3, 2, 2, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_stride_two(self):
        shape = [1, 7, 9, 2, 4, 3, 3, 2, 2, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_batch_eight_stride_two(self):
        shape = [8, 9, 9, 2, 8, 3, 3, 2, 2, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_stride_three(self):
        shape = [1, 11, 13, 2, 8, 3, 3, 3, 3, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_stride_asymmetric(self):
        shape = [1, 9, 11, 2, 8, 3, 3, 1, 2, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_padding_zero(self):
        shape = [1, 6, 7, 2, 8, 3, 3, 1, 1, 0, 0, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_padding_two(self):
        shape = [1, 5, 5, 2, 8, 3, 3, 1, 1, 2, 2, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_dilation_two(self):
        shape = [1, 9, 9, 2, 8, 3, 3, 1, 1, 2, 2, 2, 2, False, 1.0]
        self.run_case(shape)

    def test_dilation_two_remove_center(self):
        shape = [1, 9, 9, 2, 8, 3, 3, 1, 1, 2, 2, 2, 2, True, 1.0]
        self.run_case(shape)

    def test_single_output_position(self):
        shape = [1, 3, 3, 2, 8, 3, 3, 1, 1, 0, 0, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_kernel_1x1(self):
        shape = [1, 5, 6, 2, 8, 1, 1, 1, 1, 0, 0, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_kernel_3x1(self):
        shape = [1, 6, 5, 2, 8, 3, 1, 1, 1, 1, 0, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_kernel_1x3(self):
        shape = [1, 5, 6, 2, 8, 1, 3, 1, 1, 0, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_kernel_5x5(self):
        shape = [1, 8, 8, 2, 8, 5, 5, 1, 1, 2, 2, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_kernel_5x5_remove_center(self):
        shape = [1, 9, 9, 2, 8, 5, 5, 1, 1, 2, 2, 1, 1, True, 1.0]
        self.run_case(shape)

    def test_offset_scale_two(self):
        shape = [1, 4, 4, 2, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 2.0]
        self.run_case(shape)

    def test_offset_scale_half(self):
        shape = [1, 5, 5, 3, 8, 3, 3, 1, 1, 1, 1, 1, 1, False, 0.5]
        self.run_case(shape)

    def test_channels_64(self):
        shape = [1, 32, 32, 2, 64, 3, 3, 2, 2, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_batch_eight_channels_32(self):
        shape = [8, 16, 16, 2, 32, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_channels_128(self):
        shape = [1, 16, 16, 4, 128, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_channels_256(self):
        shape = [1, 8, 8, 2, 256, 3, 3, 1, 1, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)

    def test_large_spatial(self):
        shape = [1, 56, 56, 4, 32, 3, 3, 2, 2, 1, 1, 1, 1, False, 1.0]
        self.run_case(shape)


if __name__ == "__main__":
    run_tests()
