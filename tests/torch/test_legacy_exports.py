# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise historical compatibility exports without loading Torch or an NPU."""

import importlib.util
import sys
import types
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


_SOURCE_DIRECTORY = Path(__file__).resolve().parents[2] / "mx_driving"
_DEPRECATION_MESSAGE = "This package is deprecated and will be removed in future. Please use `mx_driving.api` instead."

# Historical public bindings from the six compatibility modules before the cleanup.
# Keep this contract independent of the implementation being tested.
_HISTORICAL_EXPORTS = {
    "common": {
        "ops.three_interpolate": ("three_interpolate",),
        "ops.scatter_max": ("scatter_max",),
        "ops.knn": ("knn",),
        "ops.three_nn": ("three_nn",),
        "ops.scatter_mean": ("scatter_mean",),
        "ops.hypot": ("hypot",),
        "ops.assign_score_withk": ("assign_score_withk",),
    },
    "detection": {
        "ops.boxes_overlap_bev": ("boxes_overlap_bev", "npu_boxes_overlap_bev"),
        "ops.nms3d_normal": ("nms3d_normal", "npu_nms3d_normal"),
        "ops.nms3d": ("nms3d", "npu_nms3d"),
        "ops.rotated_iou": ("npu_rotated_iou",),
        "ops.rotated_overlaps": ("npu_rotated_overlaps",),
        "ops.roi_align_rotated": ("roi_align_rotated",),
        "ops.box_iou": ("box_iou_quadri",),
        "ops.border_align": ("border_align",),
        "ops.roiaware_pool3d": ("roiaware_pool3d",),
        "ops.pixel_group": ("pixel_group",),
    },
    "fused": {
        "ops.deform_conv2d": ("DeformConv2dFunction", "deform_conv2d"),
        "ops.fused_bias_leaky_relu": ("npu_fused_bias_leaky_relu",),
        "ops.modulated_deform_conv2d": ("ModulatedDeformConv2dFunction", "modulated_deform_conv2d"),
        "ops.multi_scale_deformable_attn": (
            "MultiScaleDeformableAttnFunction",
            "multi_scale_deformable_attn",
            "npu_multi_scale_deformable_attn_function",
        ),
        "ops.npu_add_relu": ("npu_add_relu",),
        "ops.npu_deformable_aggregation": ("npu_deformable_aggregation",),
        "ops.npu_max_pool2d": ("npu_max_pool2d",),
    },
    "point": {
        "modules.voxelization": ("Voxelization",),
        "ops.bev_pool": ("bev_pool",),
        "ops.bev_pool_v2": ("bev_pool_v2",),
        "ops.bev_pool_v3": ("bev_pool_v3",),
        "ops.furthest_point_sampling": ("npu_furthest_point_sampling", "furthest_point_sampling"),
        "ops.furthest_point_sampling_with_dist": ("furthest_point_sample_with_dist",),
        "ops.group_points": ("group_points", "npu_group_points"),
        "ops.npu_dynamic_scatter": ("npu_dynamic_scatter",),
        "ops.voxel_pooling_train": ("npu_voxel_pooling_train",),
        "ops.voxelization": ("voxelization",),
    },
    "preprocess": {
        "ops.npu_points_in_box": ("npu_points_in_box",),
        "ops.npu_points_in_box_all": ("npu_points_in_box_all", "points_in_boxes_all"),
        "ops.roipoint_pool3d": ("roipoint_pool3d",),
        "modules.roi_point_pool_3d": ("RoIPointPool3d",),
    },
    "spconv": {
        "modules.sparse_conv": ("SparseConv3d", "SubMConv3d", "SparseInverseConv3d", "SparseConvolution"),
        "modules.sparse_modules": ("SparseConvTensor", "SparseModule", "SparseSequential"),
    },
}


def _stub_dependencies(exports):
    modules = {"torch": None, "torch_npu": None}
    expected = {}
    for dependency, names in exports.items():
        full_name = "mx_driving." + dependency
        parts = full_name.split(".")
        for index in range(1, len(parts)):
            package_name = ".".join(parts[:index])
            if package_name not in modules:
                package = types.ModuleType(package_name)
                package.__path__ = []
                modules[package_name] = package
                if index > 1:
                    setattr(modules[".".join(parts[: index - 1])], parts[index - 1], package)
        module = types.ModuleType(full_name)
        modules[full_name] = module
        setattr(modules[".".join(parts[:-1])], parts[-1], module)
        for name in names:
            sentinel = object()
            setattr(module, name, sentinel)
            expected[name] = sentinel
    return modules, expected


@contextmanager
def _load_legacy_module(name):
    modules, expected = _stub_dependencies(_HISTORICAL_EXPORTS[name])
    full_name = "mx_driving." + name
    spec = importlib.util.spec_from_file_location(full_name, str(_SOURCE_DIRECTORY / (name + ".py")))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load compatibility module " + full_name)
    module = importlib.util.module_from_spec(spec)
    modules[full_name] = module
    setattr(modules["mx_driving"], name, module)
    with patch.dict(sys.modules, modules), patch.object(sys, "dont_write_bytecode", True):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", DeprecationWarning)
            spec.loader.exec_module(module)
        yield module, expected, recorded


class TestLegacyExports(unittest.TestCase):
    def test_original_bindings_are_reexported(self):
        for name in _HISTORICAL_EXPORTS:
            with self.subTest(module=name), _load_legacy_module(name) as (module, expected, _):
                for symbol, sentinel in expected.items():
                    self.assertIs(getattr(module, symbol, None), sentinel, "mx_driving." + name + "." + symbol)
                self.assertIs(module.warnings, warnings)

    def test_star_import_preserves_names_and_identities(self):
        for name in _HISTORICAL_EXPORTS:
            with self.subTest(module=name), _load_legacy_module(name) as (_, expected, _):
                namespace = {}
                # Execute only this fixed import to exercise real star-import behavior.
                statement = "from mx_driving." + name + " import *"
                exec(statement, namespace)  # pylint: disable=exec-used
                public_names = {symbol for symbol in namespace if not symbol.startswith("_")}
                self.assertEqual(public_names, set(expected) | {"warnings"})
                for symbol, sentinel in expected.items():
                    self.assertIs(namespace[symbol], sentinel)
                self.assertIs(namespace["warnings"], warnings)

    def test_deprecation_warning_is_preserved(self):
        for name in _HISTORICAL_EXPORTS:
            with self.subTest(module=name), _load_legacy_module(name) as (_, _, recorded):
                deprecations = [warning for warning in recorded if issubclass(warning.category, DeprecationWarning)]
                self.assertEqual(len(deprecations), 1)
                self.assertEqual(str(deprecations[0].message), _DEPRECATION_MESSAGE)


if __name__ == "__main__":
    unittest.main()
