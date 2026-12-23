import unittest
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests
from mx_driving import npu_fake_tensor_quant
from mx_driving import npu_fake_tensor_quant_inplace
from mx_driving import npu_fake_tensor_quant_with_axis


def bits_to_bound(num_bits, is_unsigned):
    bound = (1 << (num_bits - 1 + int(is_unsigned))) - 1
    return bound


@golden_data_cache(__file__)
def cpu_gen_inputs(inputs_shape):
    cpu_inputs = torch.randn(inputs_shape, dtype=torch.float)
    cpu_amax = cpu_inputs.max()
    return cpu_inputs, cpu_amax


@golden_data_cache(__file__)
def cpu_gen_inputs_with_axis(inputs_shape, axis):
    cpu_inputs = torch.randn(inputs_shape, dtype=torch.float)
    dims_to_reduce = [i for i in range(len(inputs_shape)) if i != axis]
    cpu_amax = cpu_inputs.abs().amax(dim=dims_to_reduce)
    return cpu_inputs, cpu_amax


class TestFakeTensorQuant(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        device_id = torch_npu.npu.current_device()
        device_name = torch_npu.npu.get_device_name(device_id)
        if device_name.startswith("Ascend950"):
            raise unittest.SkipTest(f"OP `fake_tensor_quant` is not supported on {device_name}")

    def test_npu_fake_tensor_quant_unsigned_and_full_range(self):
        amax = torch.tensor([2.0])
        for is_unsigned, narrow_range in ((True, True), (False, False)):
            values = [0, 1, 2, 3, 4] if is_unsigned else [-4, -2, -1, 0, 1, 2, 4]
            inputs = torch.tensor(values, dtype=torch.float32)
            expected = self.fake_tensor_quant(inputs, amax, 4, is_unsigned, narrow_range)
            for quantize in (npu_fake_tensor_quant, npu_fake_tensor_quant_inplace):
                with self.subTest(operator=quantize.__name__, is_unsigned=is_unsigned, narrow_range=narrow_range):
                    actual = quantize(inputs.npu(), amax.npu(), 4, is_unsigned, narrow_range)
                    self.assertRtolEqual(expected, actual.cpu())
            with self.subTest(operator="with_axis", is_unsigned=is_unsigned, narrow_range=narrow_range):
                actual = npu_fake_tensor_quant_with_axis(
                    inputs.reshape(-1, 1).npu(), amax.npu(), 1, 4, is_unsigned, narrow_range
                )
                self.assertRtolEqual(expected.reshape(-1, 1), actual.cpu())

    def test_npu_fake_tensor_quant_empty_inputs(self):
        empty = torch.empty(0, dtype=torch.float32, device="npu")
        amax = torch.ones((), dtype=torch.float32, device="npu")
        cases = (
            (npu_fake_tensor_quant, (empty, amax)),
            (npu_fake_tensor_quant_inplace, (empty.clone(), amax)),
            (npu_fake_tensor_quant_with_axis, (empty.reshape(0, 3), amax.expand(3).contiguous(), 1)),
        )
        for quantize, args in cases:
            with self.subTest(operator=quantize.__name__):
                actual = quantize(*args)
                self.assertEqual(actual.shape, args[0].shape)
                self.assertEqual(actual.dtype, args[0].dtype)
                self.assertEqual(actual.cpu().numel(), 0)

    def fake_tensor_quant(self, inputs, amax, num_bits=8, is_unsigned=False, narrow_range=True):
        if not inputs.is_contiguous():
            inputs = inputs.contiguous()
        if not amax.is_contiguous():
            amax = amax.contiguous()

        bound = bits_to_bound(num_bits, is_unsigned)
        max_bound = bound
        min_bound = -(bound + int(not narrow_range))

        scale = max_bound / amax
        outputs = torch.round(inputs * scale)
        outputs = torch.clamp(outputs, min_bound, max_bound)
        outputs = outputs / scale

        return outputs

    def fake_tensor_quant_with_axis(self, inputs, amax, axis, num_bits=8, is_unsigned=False, narrow_range=True):
        if not inputs.is_contiguous():
            inputs = inputs.contiguous()
        if not amax.is_contiguous():
            amax = amax.contiguous()

        bound = bits_to_bound(num_bits, is_unsigned)
        max_bound = bound
        min_bound = -(bound + int(not narrow_range))
        expanded_max_bound = torch.full_like(amax, max_bound)
        scale = expanded_max_bound / amax
        scale = scale.view([-1 if i == axis else 1 for i in range(inputs.dim())])

        outputs = torch.round(inputs * scale)
        outputs = torch.clamp(outputs, min_bound, max_bound)
        outputs = outputs / scale
        return outputs

    def test_npu_fake_tensor_quant_case(self):
        input_list = [[[10000], 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            bits_num = input_info[1]
            is_unsigned = input_info[2]
            narrow_range = input_info[3]

            cpu_inputs, cpu_amax = cpu_gen_inputs(inputs_shape)
            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant(cpu_inputs, cpu_amax, bits_num, is_unsigned, narrow_range)
            npu_output = npu_fake_tensor_quant(npu_inputs, npu_amax, bits_num, is_unsigned, narrow_range)

            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_npu_fake_tensor_quant_inplace_case(self):
        input_list = [[[10000], 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            bits_num = input_info[1]
            is_unsigned = input_info[2]
            narrow_range = input_info[3]

            cpu_inputs, cpu_amax = cpu_gen_inputs(inputs_shape)
            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant(cpu_inputs, cpu_amax, bits_num, is_unsigned, narrow_range)
            npu_output = npu_fake_tensor_quant_inplace(npu_inputs, npu_amax, bits_num, is_unsigned, narrow_range)

            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_npu_fake_tensor_quant_with_axis_case(self):
        input_list = [[[40, 3, 10, 500], 1, 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            axis = input_info[1]
            bits_num = input_info[2]
            is_unsigned = input_info[3]
            narrow_range = input_info[4]

            cpu_inputs, cpu_amax = cpu_gen_inputs_with_axis(inputs_shape, axis)
            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant_with_axis(
                cpu_inputs, cpu_amax, axis, bits_num, is_unsigned, narrow_range
            )
            npu_output = npu_fake_tensor_quant_with_axis(
                npu_inputs, npu_amax, axis, bits_num, is_unsigned, narrow_range
            )
            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_npu_fake_tensor_quant_float16_case(self):
        input_list = [[[10000], 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            bits_num = input_info[1]
            is_unsigned = input_info[2]
            narrow_range = input_info[3]

            cpu_inputs, cpu_amax = cpu_gen_inputs(inputs_shape)
            cpu_inputs = cpu_inputs.to(torch.float16)
            cpu_amax = cpu_amax.to(torch.float16)

            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant(cpu_inputs, cpu_amax, bits_num, is_unsigned, narrow_range)
            npu_output = npu_fake_tensor_quant(npu_inputs, npu_amax, bits_num, is_unsigned, narrow_range)

            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_npu_fake_tensor_quant_with_axis_float16_case(self):
        inputs = torch.tensor([[0, 1, -0.5], [2, -1, 0.5]], dtype=torch.float16)
        amax = torch.tensor([2, 1, 0.5], dtype=torch.float16)
        expected = self.fake_tensor_quant_with_axis(inputs, amax, axis=1)

        actual = npu_fake_tensor_quant_with_axis(inputs.npu(), amax.npu(), axis=1)

        self.assertEqual(actual.dtype, torch.float16)
        self.assertRtolEqual(expected, actual.cpu())

    def test_npu_fake_tensor_quant_inplace_float16_case(self):
        inputs = torch.tensor([0, 1, -1, 2, -2, 0.5, -0.5], dtype=torch.float16)
        amax = torch.tensor(2, dtype=torch.float16)
        expected = self.fake_tensor_quant(inputs, amax)
        npu_inputs = inputs.npu()

        actual = npu_fake_tensor_quant_inplace(npu_inputs, amax.npu())

        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(actual.data_ptr(), npu_inputs.data_ptr())
        self.assertRtolEqual(expected, npu_inputs.cpu())

    def test_npu_fake_tensor_quant_with_axis_last_dim_case(self):
        input_list = [[[40, 3, 10, 500], 3, 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            axis = input_info[1]
            bits_num = input_info[2]
            is_unsigned = input_info[3]
            narrow_range = input_info[4]

            cpu_inputs, cpu_amax = cpu_gen_inputs_with_axis(inputs_shape, axis)
            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant_with_axis(
                cpu_inputs, cpu_amax, axis, bits_num, is_unsigned, narrow_range
            )
            npu_output = npu_fake_tensor_quant_with_axis(
                npu_inputs, npu_amax, axis, bits_num, is_unsigned, narrow_range
            )
            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_npu_fake_tensor_quant_case_2(self):
        input_list = [[[100663296], 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            bits_num = input_info[1]
            is_unsigned = input_info[2]
            narrow_range = input_info[3]

            cpu_inputs, cpu_amax = cpu_gen_inputs(inputs_shape)
            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant(cpu_inputs, cpu_amax, bits_num, is_unsigned, narrow_range)
            npu_output = npu_fake_tensor_quant(npu_inputs, npu_amax, bits_num, is_unsigned, narrow_range)

            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_npu_fake_tensor_quant_with_axis_case_2(self):
        input_list = [[[32, 8, 512, 768], 1, 8, False, True]]

        for input_info in input_list:
            inputs_shape = input_info[0]
            axis = input_info[1]
            bits_num = input_info[2]
            is_unsigned = input_info[3]
            narrow_range = input_info[4]

            cpu_inputs, cpu_amax = cpu_gen_inputs_with_axis(inputs_shape, axis)
            npu_inputs = cpu_inputs.clone().to("npu")
            npu_amax = cpu_amax.clone().to("npu")

            cpu_output = self.fake_tensor_quant_with_axis(
                cpu_inputs, cpu_amax, axis, bits_num, is_unsigned, narrow_range
            )
            npu_output = npu_fake_tensor_quant_with_axis(
                npu_inputs, npu_amax, axis, bits_num, is_unsigned, narrow_range
            )
            self.assertRtolEqual(cpu_output, npu_output.cpu())


if __name__ == "__main__":
    run_tests()
