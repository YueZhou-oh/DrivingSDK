"""
Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""

import torch
import torch.nn.functional as F
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests

from mx_driving import grid_sampler2d_v2


@golden_data_cache(__file__)
def gen_inputs(input_shape, grid_shape, dtype):
    input_tensor = torch.rand(input_shape, dtype=dtype)
    rand_tensor = torch.rand(grid_shape, dtype=dtype)
    # grid_tensor range: [-1, 1]
    grid_tensor = 2 * rand_tensor - 1
    return input_tensor, grid_tensor


def gen_outputs(input_tensor, grid_tensor, mode, padding_mode, align_corners):
    cpu_result = F.grid_sample(input_tensor, grid_tensor, mode, padding_mode, align_corners)
    npu_result = grid_sampler2d_v2(input_tensor.npu(), grid_tensor.npu(), mode, padding_mode, align_corners)
    return cpu_result, npu_result


class TestGridSampler2dV2(TestCase):
    seed = 1024
    torch.manual_seed(seed)

    def test_empty_inputs_raise(self):
        device_name = torch_npu.npu.get_device_name(torch_npu.npu.current_device())
        if "Ascend910" not in device_name:
            self.skipTest("empty-input guard only exists on the Ascend910 kernel path")
        for input_shape, grid_shape in (((1, 1, 0, 3), (1, 1, 1, 2)), ((1, 1, 2, 3), (1, 0, 1, 2))):
            with self.subTest(input_shape=input_shape, grid_shape=grid_shape):
                inputs = torch.empty(input_shape, device='npu')
                grid = torch.empty(grid_shape, device='npu')
                with self.assertRaisesRegex(ValueError, 'can not be empty tensor'):
                    grid_sampler2d_v2(inputs, grid)

    def test_unsupported_padding_raises(self):
        device_name = torch_npu.npu.get_device_name(torch_npu.npu.current_device())
        if "Ascend910" not in device_name:
            self.skipTest("padding_mode guard only exists on the Ascend910 kernel path")
        inputs = torch.ones((1, 1, 2, 3), device='npu')
        grid = torch.zeros((1, 1, 1, 2), device='npu')
        with self.assertRaisesRegex(ValueError, 'expected padding_mode'):
            grid_sampler2d_v2(inputs, grid, 'bilinear', 'reflection')

    def test_bilinear_zeros_false(self, device="npu"):
        input_tensor, grid_tensor = gen_inputs([24, 4, 64, 176], [24, 24, 176, 2], torch.float32)
        cpu_result, npu_result = gen_outputs(input_tensor, grid_tensor, "bilinear", "zeros", False)
        self.assertRtolEqual(cpu_result.cpu().detach().numpy(), npu_result.cpu().detach().numpy())

    def test_bilinear_zeros_true(self, device="npu"):
        input_tensor, grid_tensor = gen_inputs([24, 4, 64, 176], [24, 24, 176, 2], torch.float32)
        cpu_result, npu_result = gen_outputs(input_tensor, grid_tensor, "bilinear", "zeros", True)
        self.assertRtolEqual(cpu_result.cpu().detach().numpy(), npu_result.cpu().detach().numpy())

    def test_bilinear_border_false(self, device="npu"):
        input_tensor, grid_tensor = gen_inputs([24, 4, 64, 176], [24, 24, 176, 2], torch.float32)
        cpu_result, npu_result = gen_outputs(input_tensor, grid_tensor, "bilinear", "border", False)
        self.assertRtolEqual(cpu_result.cpu().detach().numpy(), npu_result.cpu().detach().numpy())

    def test_small_case(self, device="npu"):
        input_tensor, grid_tensor = gen_inputs([2, 4, 3, 4], [2, 2, 3, 2], torch.float32)
        cpu_result, npu_result = gen_outputs(input_tensor, grid_tensor, "bilinear", "zeros", False)
        self.assertRtolEqual(cpu_result.cpu().detach().numpy(), npu_result.cpu().detach().numpy())

    def test_channel_64(self, device="npu"):
        input_tensor, grid_tensor = gen_inputs([24, 64, 64, 176], [24, 24, 176, 2], torch.float32)
        cpu_result, npu_result = gen_outputs(input_tensor, grid_tensor, "bilinear", "zeros", False)
        self.assertRtolEqual(cpu_result.cpu().detach().numpy(), npu_result.cpu().detach().numpy())

    def test_channel_128(self, device="npu"):
        input_tensor, grid_tensor = gen_inputs([24, 128, 64, 176], [24, 24, 176, 2], torch.float32)
        cpu_result, npu_result = gen_outputs(input_tensor, grid_tensor, "bilinear", "zeros", False)
        self.assertRtolEqual(cpu_result.cpu().detach().numpy(), npu_result.cpu().detach().numpy())


if __name__ == "__main__":
    run_tests()
