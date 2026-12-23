# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""
MMDet3D（OpenMMLab 3D Detection）补丁模块测试文件

本文件测试MMDet3D三维目标检测库的补丁类。MMDet3D是OpenMMLab生态系统中的
三维目标检测框架，支持点云、多视角图像等多种3D感知任务。

测试的补丁类：
- NuScenesDataset: nuScenes数据集补丁，用于替换datasets模块的output_to_nusc_box函数
- NuScenesMetric: nuScenes评估指标补丁，用于替换evaluation模块的output_to_nusc_box函数
- NuScenes: 向后兼容别名，等同于NuScenesDataset
- DataLoaderPinMemory: mmdet/mmdet3d 的标准 dataloader 入口使能 pin_memory的补丁

测试目的：
1. 验证NuScenesDataset和NuScenesMetric补丁类的属性配置正确
2. 验证补丁目标路径指向正确的mmdet3d模块
3. 验证补丁替换方法存在且可调用
4. 验证依赖检查方法正常工作
5. 验证补丁类与Patcher的集成使用
6. 验证 DataLoaderPinMemory 的 kwargs 注入语义与回退行为
"""

# pylint: disable=duplicate-code
import importlib.util
import os
import sys
import unittest

# Get project root
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_patcher_dir = os.path.join(_project_root, "mx_driving", "patcher")


def _load_module_from_file(module_name: str, file_path: str):
    """Load a module directly from file without triggering parent package __init__.py."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Load patcher modules directly to avoid torch dependency
_patcher_logger = _load_module_from_file(
    "mx_driving.patcher.patcher_logger", os.path.join(_patcher_dir, "patcher_logger.py")
)
_reporting = _load_module_from_file("mx_driving.patcher.reporting", os.path.join(_patcher_dir, "reporting.py"))
_version_module = _load_module_from_file("mx_driving.patcher.version", os.path.join(_patcher_dir, "version.py"))
_patch_module = _load_module_from_file("mx_driving.patcher.patch", os.path.join(_patcher_dir, "patch.py"))
_patcher_module = _load_module_from_file("mx_driving.patcher.patcher", os.path.join(_patcher_dir, "patcher.py"))
_mmdet3d_patch_module = _load_module_from_file(
    "mx_driving.patcher.mmdet3d_patch", os.path.join(_patcher_dir, "mmdet3d_patch.py")
)

# Import classes from loaded modules
AtomicPatch = _patch_module.AtomicPatch
BasePatch = _patch_module.BasePatch
Patch = _patch_module.Patch
Patcher = _patcher_module.Patcher
PatchResult = _reporting.PatchResult
PatchStatus = _reporting.PatchStatus

# Import mmdet3d patch classes
NuScenesDataset = _mmdet3d_patch_module.NuScenesDataset
NuScenesMetric = _mmdet3d_patch_module.NuScenesMetric
NuScenes = _mmdet3d_patch_module.NuScenes
_nuscenes_deps_available = _mmdet3d_patch_module._nuscenes_deps_available
DataLoaderPinMemory = _mmdet3d_patch_module.DataLoaderPinMemory


class TestNuScenesDatasetPatch(unittest.TestCase):
    """
    NuScenesDataset补丁类测试

    NuScenesDataset补丁替换mmdet3d.datasets.nuscenes_dataset.output_to_nusc_box函数，
    优化NPU上的数据转换操作。

    测试内容：
    - 补丁类的基本属性（名称、patches方法）
    - patches()返回1个AtomicPatch
    - 补丁目标路径是否正确
    - 替换方法是否存在
    - 补丁是否配置了预检查函数
    """

    def test_patch_class_attributes(self):
        """
        测试目的：验证NuScenesDataset补丁类具有必需的属性
        测试步骤：
            1. 检查name属性是否为"nuscenes_dataset"
            2. 检查是否有patches方法
        验证点：确保补丁类符合框架要求的接口规范
        """
        self.assertEqual(NuScenesDataset.name, "nuscenes_dataset")
        self.assertTrue(hasattr(NuScenesDataset, 'patches'))

    def test_patches_returns_list(self):
        """
        测试目的：验证patches()方法返回AtomicPatch列表
        测试步骤：
            1. 调用NuScenesDataset.patches()获取补丁列表
            2. 验证返回值是列表类型
            3. 验证列表长度为1
            4. 验证列表中元素是AtomicPatch实例
        验证点：确保补丁定义符合框架规范
        """
        patches = NuScenesDataset.patches()
        self.assertIsInstance(patches, list)
        self.assertEqual(len(patches), 1)
        self.assertIsInstance(patches[0], AtomicPatch)

    def test_patches_target_path(self):
        """
        测试目的：验证补丁目标路径正确
        测试步骤：
            1. 获取补丁的target属性
            2. 验证目标路径为mmdet3d.datasets.nuscenes_dataset.output_to_nusc_box
        验证点：确保补丁指向正确的mmdet3d模块路径
        """
        patches = NuScenesDataset.patches()
        self.assertEqual(patches[0].target, "mmdet3d.datasets.nuscenes_dataset.output_to_nusc_box")

    def test_replacement_exists(self):
        """
        测试目的：验证替换方法存在
        测试步骤：
            1. 检查NuScenesDataset类是否有_replacement属性
            2. 检查该属性是否可调用
        验证点：确保补丁类实现了替换方法
        """
        self.assertTrue(hasattr(NuScenesDataset, '_replacement'))
        self.assertTrue(callable(NuScenesDataset._replacement))

    def test_patches_have_precheck(self):
        """
        测试目的：验证补丁配置了预检查函数
        测试步骤：
            1. 获取补丁
            2. 检查precheck属性不为None
        验证点：确保补丁有预检查函数
        """
        patches = NuScenesDataset.patches()
        self.assertIsNotNone(patches[0].precheck)


class TestNuScenesMetricPatch(unittest.TestCase):
    """
    NuScenesMetric补丁类测试

    NuScenesMetric补丁替换mmdet3d.evaluation.metrics.output_to_nusc_box函数，
    优化NPU上的评估指标计算。

    测试内容：
    - 补丁类的基本属性（名称、patches方法）
    - patches()返回1个AtomicPatch
    - 补丁目标路径是否正确
    - 替换方法是否存在
    - 补丁是否配置了预检查函数
    """

    def test_patch_class_attributes(self):
        """
        测试目的：验证NuScenesMetric补丁类具有必需的属性
        测试步骤：
            1. 检查name属性是否为"nuscenes_metric"
            2. 检查是否有patches方法
        验证点：确保补丁类符合框架要求的接口规范
        """
        self.assertEqual(NuScenesMetric.name, "nuscenes_metric")
        self.assertTrue(hasattr(NuScenesMetric, 'patches'))

    def test_patches_returns_list(self):
        """
        测试目的：验证patches()方法返回AtomicPatch列表
        测试步骤：
            1. 调用NuScenesMetric.patches()获取补丁列表
            2. 验证返回值是列表类型
            3. 验证列表长度为1
            4. 验证列表中元素是AtomicPatch实例
        验证点：确保补丁定义符合框架规范
        """
        patches = NuScenesMetric.patches()
        self.assertIsInstance(patches, list)
        self.assertEqual(len(patches), 1)
        self.assertIsInstance(patches[0], AtomicPatch)

    def test_patches_target_path(self):
        """
        测试目的：验证补丁目标路径正确
        测试步骤：
            1. 获取补丁的target属性
            2. 验证目标路径为mmdet3d.evaluation.metrics.output_to_nusc_box
        验证点：确保补丁指向正确的mmdet3d模块路径
        """
        patches = NuScenesMetric.patches()
        self.assertEqual(patches[0].target, "mmdet3d.evaluation.metrics.output_to_nusc_box")

    def test_replacement_exists(self):
        """
        测试目的：验证替换方法存在
        测试步骤：
            1. 检查NuScenesMetric类是否有_replacement属性
            2. 检查该属性是否可调用
        验证点：确保补丁类实现了替换方法
        """
        self.assertTrue(hasattr(NuScenesMetric, '_replacement'))
        self.assertTrue(callable(NuScenesMetric._replacement))

    def test_patches_have_precheck(self):
        """
        测试目的：验证补丁配置了预检查函数
        测试步骤：
            1. 获取补丁
            2. 检查precheck属性不为None
        验证点：确保补丁有预检查函数
        """
        patches = NuScenesMetric.patches()
        self.assertIsNotNone(patches[0].precheck)


class TestNuScenesAlias(unittest.TestCase):
    """
    NuScenes别名测试

    验证NuScenes是NuScenesDataset的别名，保持向后兼容性。
    """

    def test_nuscenes_is_alias(self):
        """
        测试目的：验证NuScenes是NuScenesDataset的别名
        测试步骤：
            1. 检查NuScenes是否与NuScenesDataset相同
        验证点：确保向后兼容性
        """
        self.assertIs(NuScenes, NuScenesDataset)


class TestDepsAvailable(unittest.TestCase):
    """
    依赖检查函数测试

    验证_nuscenes_deps_available函数正常工作。
    """

    def test_deps_available_returns_bool(self):
        """
        测试目的：验证依赖检查函数返回布尔值
        测试步骤：
            1. 调用_nuscenes_deps_available()
            2. 验证返回值是布尔类型
        验证点：确保依赖检查函数返回正确的类型
        """
        result = _nuscenes_deps_available()
        self.assertIsInstance(result, bool)


class TestDataLoaderPinMemoryPatch(unittest.TestCase):
    """
    DataLoaderPinMemory补丁类测试

    该补丁只处理标准入口 mmdet.datasets.builder.build_dataloader
    （mmdet3d.datasets.build_dataloader 只是它的 re-export），
    用 target_wrapper 注入 pin_memory=True（torch>=2.0 时加 pin_memory_device）。
    模型 project 内重载的 builder（如 UniAD 的 plugins）属于模型特有代码，
    由模型侧自行替换，本补丁不覆盖。
    """

    def test_patch_class_attributes(self):
        """
        测试目的：验证补丁类具有必需的属性
        验证点：name 稳定、非引导期补丁、继承 Patch
        """
        self.assertEqual(DataLoaderPinMemory.name, "dataloader_pin_memory")
        self.assertFalse(DataLoaderPinMemory.apply_before_collect)
        self.assertTrue(issubclass(DataLoaderPinMemory, Patch))

    def test_patches_default_targets(self):
        """
        测试目的：验证默认只返回标准入口一个补丁
        验证点：目标路径与别名列表正确，走 target_wrapper
        """
        patches = DataLoaderPinMemory.patches()
        self.assertEqual(len(patches), 1)
        self.assertIsInstance(patches[0], AtomicPatch)

        self.assertEqual(patches[0].target, "mmdet.datasets.builder.build_dataloader")
        self.assertEqual(
            patches[0].aliases,
            ["mmdet.datasets.build_dataloader", "mmdet3d.datasets.build_dataloader"],
        )
        self.assertIsNotNone(patches[0]._target_wrapper)

    def test_patches_target_override_drops_aliases(self):
        """
        测试目的：options['target'] 覆盖标准入口时不再附加 mmdet/mmdet3d 的别名
        验证点：目标被替换、aliases 为空
        """
        patches = DataLoaderPinMemory.patches({"target": "my.model.builder.build_dataloader"})
        self.assertEqual(patches[0].target, "my.model.builder.build_dataloader")
        self.assertEqual(patches[0].aliases, [])

    def test_patches_target_can_be_disabled(self):
        """
        测试目的：标准入口可通过 options 关闭（例如在具体模型里自行处理）
        验证点：target 置 None 后不产生补丁
        """
        self.assertEqual(DataLoaderPinMemory.patches({"target": None}), [])

    def test_inject_pin_memory_sets_kwargs(self):
        """
        测试目的：标准入口包装器注入 pin_memory=True（torch>=2.0 时再加设备）
        验证点：注入的 kwargs 透传给原始 build_dataloader
        """
        recorded = {}

        def original(*args, **kwargs):
            recorded.update(kwargs)
            return "loader"

        wrapped = DataLoaderPinMemory._inject_pin_memory(original, "npu")
        self.assertEqual(wrapped(1, samples_per_gpu=2, dist=True), "loader")
        self.assertIs(recorded["pin_memory"], True)
        self.assertTrue(recorded["dist"])
        if DataLoaderPinMemory._supports_pin_memory_device():
            self.assertEqual(recorded["pin_memory_device"], "npu")
        else:
            self.assertNotIn("pin_memory_device", recorded)

    def test_inject_pin_memory_respects_caller_value(self):
        """
        测试目的：调用方显式指定的 pin_memory 优先（setdefault 语义）
        验证点：pin_memory=False 不会被覆盖为 True
        """
        recorded = {}

        def original(*args, **kwargs):
            recorded.update(kwargs)
            return "loader"

        DataLoaderPinMemory._inject_pin_memory(original, "npu")(pin_memory=False)
        self.assertIs(recorded["pin_memory"], False)

    def test_inject_pin_memory_falls_back_on_hardcoded_pin_memory(self):
        """
        测试目的：目标实现硬编码 pin_memory（非标准 mmdet3d builder）时不报重复关键字
        验证点：先注入失败，再退回不注入的原始调用，其余 kwargs 保留
        """
        calls = []

        def original(*args, **kwargs):
            calls.append(dict(kwargs))
            if "pin_memory" in kwargs:
                raise TypeError("build_dataloader() got multiple values for keyword argument 'pin_memory'")
            return "loader"

        wrapped = DataLoaderPinMemory._inject_pin_memory(original, "npu")
        self.assertEqual(wrapped(1, dist=True), "loader")
        self.assertIs(calls[0]["pin_memory"], True)
        self.assertNotIn("pin_memory", calls[1])
        self.assertTrue(calls[1]["dist"])


class TestPatcherIntegration(unittest.TestCase):
    """
    Patcher集成测试

    测试mmdet3d补丁类与Patcher管理器的集成使用场景，
    验证补丁的添加、禁用、收集等操作是否正常工作。

    测试内容：
    - 向Patcher添加NuScenesDataset和NuScenesMetric补丁类
    - 通过名称禁用补丁
    - 验证补丁正确收集
    """

    def test_add_nuscenes_dataset_patch(self):
        """
        测试目的：验证可以向Patcher添加NuScenesDataset补丁类
        测试步骤：
            1. 创建Patcher实例
            2. 调用add方法添加NuScenesDataset补丁类
            3. 验证add方法返回patcher实例（支持链式调用）
        验证点：确保补丁类可以正确添加到Patcher
        """
        patcher = Patcher()
        result = patcher.add(NuScenesDataset)
        self.assertIs(result, patcher)

    def test_add_nuscenes_metric_patch(self):
        """
        测试目的：验证可以向Patcher添加NuScenesMetric补丁类
        测试步骤：
            1. 创建Patcher实例
            2. 调用add方法添加NuScenesMetric补丁类
            3. 验证add方法返回patcher实例（支持链式调用）
        验证点：确保补丁类可以正确添加到Patcher
        """
        patcher = Patcher()
        result = patcher.add(NuScenesMetric)
        self.assertIs(result, patcher)

    def test_add_both_patches(self):
        """
        测试目的：验证可以同时添加两个补丁类
        测试步骤：
            1. 创建Patcher实例
            2. 添加NuScenesDataset和NuScenesMetric
            3. 收集所有补丁
            4. 验证收集到2个补丁
        验证点：确保两个补丁都被正确收集
        """
        patcher = Patcher()
        patcher.add(NuScenesDataset, NuScenesMetric)
        patches = patcher._collect_all_patches()
        self.assertEqual(len(patches), 2)

    def test_disable_nuscenes_dataset_by_name(self):
        """
        测试目的：验证可以通过名称禁用NuScenesDataset补丁
        测试步骤：
            1. 创建Patcher实例
            2. 添加NuScenesDataset补丁类
            3. 调用disable方法禁用该补丁
            4. 验证补丁名称被添加到黑名单
        验证点：确保禁用机制正常工作
        """
        patcher = Patcher()
        patcher.add(NuScenesDataset)
        patcher.disable(NuScenesDataset.name)
        self.assertIn(NuScenesDataset.name, patcher._blacklist)

    def test_disable_nuscenes_metric_by_name(self):
        """
        测试目的：验证可以通过名称禁用NuScenesMetric补丁
        测试步骤：
            1. 创建Patcher实例
            2. 添加NuScenesMetric补丁类
            3. 调用disable方法禁用该补丁
            4. 验证补丁名称被添加到黑名单
        验证点：确保禁用机制正常工作
        """
        patcher = Patcher()
        patcher.add(NuScenesMetric)
        patcher.disable(NuScenesMetric.name)
        self.assertIn(NuScenesMetric.name, patcher._blacklist)

    def test_disable_one_keep_other(self):
        """
        测试目的：验证可以单独禁用一个补丁而保留另一个
        测试步骤：
            1. 创建Patcher实例
            2. 添加两个补丁类
            3. 只禁用NuScenesDataset
            4. 验证只有NuScenesDataset在黑名单中
        验证点：确保可以独立控制每个补丁
        """
        patcher = Patcher()
        patcher.add(NuScenesDataset, NuScenesMetric)
        patcher.disable(NuScenesDataset.name)
        self.assertIn(NuScenesDataset.name, patcher._blacklist)
        self.assertNotIn(NuScenesMetric.name, patcher._blacklist)

    def test_nuscenes_dataset_patches_collected(self):
        """
        测试目的：验证NuScenesDataset补丁正确收集
        测试步骤：
            1. 创建Patcher实例
            2. 添加NuScenesDataset补丁类
            3. 调用_collect_all_patches收集所有补丁
            4. 验证收集到1个补丁
        验证点：确保NuScenesDataset的补丁点被正确收集
        """
        patcher = Patcher()
        patcher.add(NuScenesDataset)
        patches = patcher._collect_all_patches()
        self.assertEqual(len(patches), 1)

    def test_nuscenes_metric_patches_collected(self):
        """
        测试目的：验证NuScenesMetric补丁正确收集
        测试步骤：
            1. 创建Patcher实例
            2. 添加NuScenesMetric补丁类
            3. 调用_collect_all_patches收集所有补丁
            4. 验证收集到1个补丁
        验证点：确保NuScenesMetric的补丁点被正确收集
        """
        patcher = Patcher()
        patcher.add(NuScenesMetric)
        patches = patcher._collect_all_patches()
        self.assertEqual(len(patches), 1)

    def test_dataloader_pin_memory_patches_collected(self):
        """
        测试目的：验证DataLoaderPinMemory的标准入口被收集
        验证点：标准入口(mmdet.datasets.builder.build_dataloader)在收集结果中
        """
        patcher = Patcher()
        patcher.add(DataLoaderPinMemory)
        collected = patcher._collect_all_patches(force_refresh=True)
        targets = [patch.name for patch, _ in collected]
        self.assertIn("mmdet.datasets.builder.build_dataloader", targets)
        self.assertNotIn("projects.mmdet3d_plugin.datasets.builder.DataLoader", targets)

    def test_dataloader_pin_memory_disabled_by_name(self):
        """
        测试目的：验证可通过 name 禁用DataLoaderPinMemory
        验证点：禁用后不产生任何原子补丁
        """
        patcher = Patcher()
        patcher.add(DataLoaderPinMemory)
        patcher.disable(DataLoaderPinMemory.name)
        self.assertEqual(patcher._collect_all_patches(force_refresh=True), [])


if __name__ == "__main__":
    unittest.main()
