# 边界 UT 用例编写指南

阶段 5 使用。目标是**agent 自己找出哪个输入会让算子报错或结果不对，并为此新建用例跑通**，而不是增加覆盖率数字。

## 0. "跑通"的定义

一次合格的验证必须同时满足：

1. 既有 UT 全部通过（无回归）；
2. agent 通过全链路推导，**自行指出**在哪种 shape/dtype/属性/尾块输入下该算子会出问题；
3. 针对该输入**新建 UT case**，并在这个 case 上跑通精度与功能（与 CPU golden 一致，或非法输入被正确拒绝）。

只满足第 1 条不算完成。找不出问题输入时，说明该维度已检查且未确认缺陷，需如实说明，不要编造用例。

## 0. 运行位置：必须在 `tests/torch/` 下

`pip install` 的包名是 `mx_driving`，仓库根目录**也有同名目录** `mx_driving/`。当前工作目录优先于 site-packages，所以在仓库根目录运行 UT 会导入源树，而源树的 `mx_driving/_C/` 只有 `__init__.pyi`、没有 `_C*.so`，于是报：

```text
ImportError: cannot import name 'npu_sparse_conv3d' from 'mx_driving._C' (unknown location)
```

看到 `(unknown location)` 就是这个原因，**不是算子缺陷，也不是安装失败**，不要重新编译或重装。

```bash
cd tests/torch
python test_<op>.py
```

自检：

```bash
python -c "import mx_driving; print(mx_driving.__file__)"
# 应指向 site-packages/mx_driving/__init__.py；若指向仓库源树即为踩坑
```

## 1. 编写原则

| 原则 | 说明 |
| --- | --- |
| 可区分 | 用例应在修复前失败、修复后通过；无法区分时不构成该问题的证据 |
| 最小 | 只构造触发该缺陷所需的最小 shape/dtype/属性组合 |
| 可读 | 用例名体现边界条件，例如 `test_<op>_tail_block_unaligned` |
| 可独立运行 | 能被 `python test_<op>.py -k <case>` 单独执行 |
| 不改语义 | 只新增用例；不得改既有断言来"适配"修复 |

## 2. 如何自行找出问题输入

从阶段 1 的全链路推导出发，问三个问题：

1. 该缺陷在什么条件下被触发？（哪条分支、哪个循环、哪个尾块）
2. 什么输入能让该条件成立？（哪个维度取什么值）
3. 这个输入在算子支持范围内吗？（必须可达，否则是伪用例）

常见"能逼出问题"的输入构造：

| 缺陷类型 | 构造思路 |
| --- | --- |
| 尾块 / 对齐 | 让实际长度**刚好不是** 32B（或元素宽度）对齐，例如通道数 = 对齐宽 - 1 |
| 整数溢出 | 把空间维度/batch 取到使中间乘积越过 int32 上限 |
| 除零 / 下溢 | 空输入、单元素、指针长度刚好为 1（`size(0)-1 == 0`） |
| 未初始化字段 | 命中只在某个分支赋值的 tiling 字段所对应的分支 |
| 布局 / 步长 | `groups > 1`、非方形空间尺寸、前反向配对 |
| 类型宽度 | fp16/bf16 与 fp32 混用，且通道数为对齐量倍数 ± 1 |

## 3. 沿用仓库既有 UT 结构

DrivingSDK 的算子 UT 位于 `tests/torch/test_<op>.py`，惯用结构：

```python
import torch
import torch_npu
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests
import mx_driving


@golden_data_cache(__file__)
def gen_inputs(...):
    ...


def cpu_to_exec(...):
    """CPU golden 参考实现。"""


def npu_to_exec(...):
    """调用 mx_driving 算子。"""


class TestXxx(TestCase):
    def test_xxx_normal(self):
        ...
        self.assertRtolEqual(golden, npu_out)

    def test_xxx_<boundary>(self):   # 新增边界用例
        ...


if __name__ == "__main__":
    run_tests()
```

新增用例时复用同文件的 `gen_inputs` / `cpu_to_exec` / `npu_to_exec`，避免重复实现 golden。

运行方式（与仓库 README 一致）：

```bash
cd tests/torch
python test_<op>.py -k <case>       # 单跑新用例
python test_<op>.py                 # 全量回归
```

## 4. 边界维度清单

按问题类型选择维度，覆盖"恰好通过"和"恰好越界"两侧：

| 维度 | 取值建议 | 对应风险 |
| --- | --- | --- |
| 空/单元素 | 0（若算子支持）、1 | 除零、下溢、空指针 |
| 对齐边界 | 恰好 32B 对齐、对齐 ± 1 元素 | 过拷贝、尾块越界 |
| 尾块 | 最后一个 task 的部分数据、ping-pong 第二槽位 | 尾块使用了对齐数量 |
| 奇偶与质数 | 奇数维度、质数维度 | 分块假设、整除假设 |
| 多核 | 数据量跨核边界 ± 1、`blockDim` 变化 | 任务划分、跨核初始化 |
| 分组 | `groups > 1`、非方形空间尺寸 | 布局与步长混用 |
| dtype | fp16 / bf16 / fp32 混用，通道数为对齐宽度倍数 ± 1 | 类型宽度与对齐量混用 |
| 数值极值 | 大空间维度、大 batch、负坐标、极值 | int32 溢出、有符号/无符号混算 |
| 前反向 | 前向输出接反向、非连续 grad | 布局契约不一致 |
| 属性边界 | 默认值、最小/最大支持值、非法值 | 校验缺失、未初始化字段 |

## 5. 数值与容差

- 使用 `self.assertRtolEqual(actual, expected)` 与仓库一致；放宽容差时须在注释写明理由。
- golden 用 CPU 参考实现，不要用 NPU 结果自比，否则无法发现精度错误。
- 涉及 NaN/Inf/负零的语义时显式断言，例如 `torch.isnan(out).any()`。
- 大点数场景参考历史案例 22：CPU golden 自身可能因超大中间张量而静默产生零梯度，golden 出错时要先确认参考实现的正确性。

## 6. 越界类与同步类：UT 测不出来，不要假装测过

**这是本 skill 的硬性约束。**

- 越界读到的脏数据可能恰好不影响结果；sentinel 未变化也不能证明没有过读。**新增 UT 基本测不出越界，mssanitizer 也不一定测得出来。**
- 同步/竞态问题同样无法由单次用例可靠判定。
- 因此对这两类问题：
  1. 走阶段 2 的报告流程（代码段 + 成因 + `git diff` 方案），等开发者确认；
  2. **不要**为它们新建"看起来能验证"的用例并声称通过；
  3. 报告中如实写"该越界问题无法由新增 UT 判定"。
- 如果开发者确认后要求补一个"至少不回归"的用例，可以加，但要说明它只验证功能未回归，不验证越界是否消除。
- 不要为了让测试通过而给张量加冗余 padding，那会掩盖缺陷。

## 7. 用例记录模板

每个新增用例在报告"边界用例"表中登记：

| 用例名 | 对应问题 | 输入构造要点 | 期望行为 | 修复前结果 | 修复后结果 | 命令 |
| --- | --- | --- | --- | --- | --- | --- |
| `test_xx_tail_unaligned` | P1-2 | C=15（对齐宽 16） | 输出与 golden 一致 | FAIL: 数值偏差 0.31 | PASS | `python test_xx.py -k tail_unaligned` |

"修复前结果"必须来自实际执行（可 `git stash` 回到修复前运行），不能凭推断填写。无法执行时写"未执行"及原因。
