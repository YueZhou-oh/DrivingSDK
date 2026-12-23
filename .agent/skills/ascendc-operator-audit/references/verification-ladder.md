# 编译与测试验证阶梯

本文件说明阶段 3、4 的执行方式。**编译一律使用 DrivingSDK 仓库自带的构建方式**，不自行搭建编译工程、不手工拼 `cmake`/`ccec`/`opc` 命令。

先激活 CANN 环境（`source <CANN>/set_env.sh`，确认 `ASCEND_OPP_PATH` 已设置），并在仓库根目录执行。

## 目录

- [1. 官方编译方式](#official)
- [2. 编译范围](#compile-scope)
- [3. 安装与 UT](#install-ut)
- [4. 验证顺序](#order)
- [5. 结果记录格式](#record)

<a id="official"></a>

## 1. 官方编译方式

来自仓库文档（`docs/zh/installation/installation.md`）与 `ci/build.sh`。二选一：

**方式一：ci/build.sh（推荐，参数更全）**

```bash
# Atlas A2 训练系列产品（A3 同）
bash ci/build.sh --python=3.8

# Ascend 950 系列产品
bash ci/build.sh --a5 --python=3.8
```

`ci/build.sh` 支持的参数：

| 参数 | 说明 |
| --- | --- |
| `--python=3.x` | 指定编译使用的 Python 版本，支持 3.7~3.12；**必须与本机实际 python 版本一致** |
| `--debug` | Debug 构建（`-O0 -g`） |
| `--a5` | 使用 arch35（Ascend 950）分支，等价于 `USE_ARCH35=true` |

**方式二：setup.py bdist_wheel**

```bash
python3.8 setup.py bdist_wheel          # Atlas A2 训练系列产品（A3 同）
python3.8 setup.py bdist_wheel --a5     # Ascend 950 系列产品
```

产物：`dist/mx_driving-1.0.0+git{commit_id}-cp{Python版本}-linux_{arch}.whl`。

注意：

- `ci/build.sh` 会先 `rm -rf mx_driving/packages`，属正常清理，不是报错。
- `--python` 与当前解释器版本不一致时会直接 `exit 1`（提示 unsupported python version）。先确认 `python --version`，再传对应值。
- 编译失败先查 [FAQ](https://gitcode.com/Ascend/DrivingSDK/blob/master/docs/zh/faq/faq.md)，常见问题包括 `ENABLE_ONNX` 需要关闭、缺少 `acl_base.h`、`setup.py develop` 报 `No module named 'torch'`（本仓库应使用 `bdist_wheel`，不是 `develop`）。

<a id="compile-scope"></a>

## 2. 编译范围

**编译始终是全量的**：仓库自带构建会编译全部算子（本机约 10–20 分钟），无法只编译单个算子。

```bash
bash ci/build.sh --python=3.11        # 退出码 0
find build/temp.linux-x86_64-cpython-311/kernels -name "*.o" | wc -l
# 267                                 # 全量（仓库共 66 个算子）
```

实践建议：

- 时间预算按**全量**估计，不要按"只编译一个算子"来承诺；
- 同一轮里集中修改后再编译一次，避免"改一行编译一次"；
- 只想验证某个算子的行为时，直接跑该算子的 UT，而不是指望减少编译量；
- `build/` 目录可增量复用，但 `ci/build.sh` 会先 `rm -rf mx_driving/packages`，属正常清理。

编译覆盖范围：

| 能发现 | 说明 |
| --- | --- |
| host / tiling / infer-shape 编译错误 | `kernels/<op>/op_host/**` 的 C++ 错误 |
| kernel 入口与注册不匹配 | op_host 注册与 kernel 函数签名不一致 |
| device 侧 kernel 编译错误 | CCE 编译错误、API 误用、类型错误 |
| csrc 适配层错误 | `mx_driving/csrc` 的 C++ 错误 |

判据：**退出码为 0**，且日志中没有 `error:`。警告（如 `-Wnarrowing`）记录但不判失败。

> 不要用其他"更省事"的替代命令。手工 `cmake --build --target ascendc_bin_<soc>` 会"假通过"（该聚合目标不依赖逐算子编译目标），单独调用 `opc`、`ccec` 的退出码也不可靠。统一走仓库自带构建。

<a id="install-ut"></a>

## 3. 安装与 UT

编译产出 whl 后必须安装，否则 UT 会 import 到旧版本或 site-packages 中的包：

```bash
cd dist
pip3 install mx_driving-1.0.0+git{commit_id}-cp{Python版本}-linux_{arch}.whl
# 重新编译后覆盖安装：
pip3 install --force-reinstall --no-deps mx_driving-*.whl
```

运行 UT：

```bash
cd tests/torch
python test_<op>.py                    # 单算子
python test_<op>.py -k <case>          # 单个用例
python run_test.py                     # 全量（耗时长，仅在需要回归时使用）
```

也可用本 skill 的封装脚本，它会运行并结构化提取失败用例：

```bash
python .agent/skills/ascendc-operator-audit/scripts/run_ut.py --operator <op> --out-dir .agent_ops_audit/latest
```

前置条件：

1. whl 已安装且为最新编译产物（改完代码必须重新编译 + 重装）。
2. 有可用 NPU：`npu-smi info` 正常。
3. 在 `tests/torch/` 下运行，或在仓库根目录运行（两种方式都能 import 到 `mx_driving`，区别在于命中源码树还是已安装包）。

注意：

- UT 在 `tests/torch/data_cache/` 生成 golden 缓存。结果可疑时删除对应算子的缓存子目录后重跑。
- 部分 UT 依赖 `mmcv` 等额外依赖，缺失时报 `ImportError`，属环境缺口而非算子缺陷，报告中注明。
- 已知环境性失败（例如 `aclnn<Op> failed ... executor or workspaceSize is nullptr`）可能来自残留构建产物或算子未编入包。确认方法：重装 whl 后重跑；必要时 `git stash` 回到修改前对比。

<a id="order"></a>

## 4. 验证顺序

```text
1. 编译：bash ci/build.sh --python=<ver>                     # 退出码 0（全量，约 10-20 分钟）
2. 安装：pip3 install --force-reinstall --no-deps dist/*.whl
3. 回归：python test_<op>.py                                  # 既有用例
4. 新增：在 test_<op>.py 中加边界用例，-k 单独跑              # 见 ut-boundary-cases.md
```

改了 `arch35` 下的 Ascend 950 代码时加 `--a5`；结论中必须写明所验证的架构。

每步失败都不要跳过继续：编译失败先修代码；UT 出现新失败先判断是修复引入还是环境问题，再决定下一步。

<a id="record"></a>

## 5. 结果记录格式

| 项 | 记录内容 |
| --- | --- |
| 编译命令 | 完整的 `bash ci/build.sh ...`（含 `--python`、`--a5`） |
| 编译结果 | 退出码、whl 路径、首条 `error:`（若有） |
| 安装 | 完整 `pip3 install` 命令与结果 |
| UT 命令 | `python test_<op>.py [-k <case>]` |
| UT 结果 | `Ran N tests`、`OK` / `FAILED`、失败用例名与原始报错 |
| 环境 | 产品系列（Atlas A2 训练系列产品（A3 同）/ Ascend 950 系列产品）、SoC、CANN 版本、torch/torch_npu 版本 |

未执行的步骤显式写"未执行"及原因（无 NPU、缺依赖、编译失败等），不得以编译通过代替测试通过。
