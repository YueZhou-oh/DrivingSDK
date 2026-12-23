# AscendC 算子审计与修复

对 DrivingSDK 的 AscendC 算子执行端到端 workflow：**审查 → 方案评审 → 修复 → 编译 → 边界 UT 验证 → 结构化报告**。覆盖 Python/C++ 接口、host/tiling、kernel 的逻辑一致性，以及溢出、越界、数据搬运和 Ascend 950 Scalar 同步问题。

注：若更看重审查约束的一致性，建议优先选择 dsh+ds 执行，关键结论仍需人工复核。

## 怎么使用

### 只做审查

```text
请使用 ascendc-operator-audit 审查 kernels/<算子目录>。
```

助手会先**确认环境与文件清单**（见下节），等你确认后开始审查。审查完成后输出问题报告并停下，等待你对修复方案的确认。此模式不修改源码、不运行代码。

### 审查 + 修复 + 验证（推荐）

```text
请使用 ascendc-operator-audit 审查并修复 kernels/<算子目录>，
编译验证并补充边界 UT 用例，最后输出问题文档。
```

流程依次经过：环境确认 → 审查 → 方案评审 → 修复 → 编译 → 测试 → 报告。其中**环境确认**与**方案评审**两处会停下来等你确认。

## 第一步：确认环境与文件清单

**流程从环境确认开始。** agent 会先探测环境并以表格列出，等你确认后才开始审查：

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh" 2>/dev/null
echo "conda : ${CONDA_DEFAULT_ENV:-未激活}"; python -V; echo "CANN: ${ASCEND_HOME_PATH:-未设置}"
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))"
ls -d kernels/<op>/op_kernel/arch35 2>/dev/null || echo "arch35: 不存在"
```

确认表格只列必要项：

| 项目 | 值 |
| --- | --- |
| conda 环境 | 环境名（路径） |
| Python | 版本 |
| CANN | `ASCEND_HOME_PATH` |
| NPU 芯片 | 型号及产品系列，如 `Ascend910_9382（Atlas A2 训练系列产品，A3 同）` |
| torch / torch_npu | 版本 |
| 算子 | 算子名 |
| 代码归属 | 本次审查哪一套实现 |

另外会按层列出**待检测文件清单**（含用途）。

发现异常（未激活 conda、CANN 未设置、无可用 NPU、torch 导入失败等）会单独标出，先与你确认处理方式。

对外资料与审查报告中的 NPU 产品名称统一写作 **Atlas A2 训练系列产品（A3 同）** / **Ascend 950 系列产品**。`Atlas A2`、`Ascend 950` 作为代码架构简称使用；SoC 型号、`--a5`、`arch35` 等技术标识保留原写法。

判定规则：

| 环境 | 算子是否存在 `arch35/` | 代码归属 |
| --- | --- | --- |
| **Ascend 950** | 存在 | `arch35/` 内为 Ascend 950 专用实现，`arch35/` 外为 Atlas A2 |
| **Ascend 950** | 不存在 | Atlas A2 与 Ascend 950 **共用同一套代码**，Scalar 同步**照常检查**（共用实现同样在 Ascend 950 上运行） |
| **Atlas A2** | 存在 | 设备跑 `arch35/` 外的 Atlas A2 实现；Ascend 950 代码可审查但无法在本机验证 |
| **Atlas A2** | 不存在 | Atlas A2 / Ascend 950 共用实现，按 Atlas A2 路径审查 |

该规则与 `kernels/CMakeLists.txt` 的 `USE_ARCH35` 分支一致：开启时优先取 `arch35/` 子目录，不存在则回落到同层文件。因此 **Ascend 950 编译必须加 `--a5`**。

芯片型号从 `torch_npu.get_device_name()` 读取，结论写入报告 §1 的「代码归属」一行。

## 工作流

| 阶段 | 内容 | 是否需要授权 |
| --- | --- | --- |
| **0 环境确认** | **探测 conda/CANN/NPU/文件清单，表格列出** | **必须确认** |
| 1 审查 | 全链路对照、六维检查、形成问题清单 | 随阶段 0 |
| 2 方案评审 | 输出问题报告（越界/同步类附代码段与 `git diff` 方案） | 见下方两类关卡 |
| 3 修复 | 静态检查类小改动直接改；其余按已确认方案改 | 见下方 |
| **3.5 本地提交** | **只提交本算子文件，留下可回退的还原点（不 push）** | 自动执行 |
| 4 编译 | `bash ci/build.sh` 编译并安装 whl | 随阶段 3 |
| 5 测试 | 既有 UT 回归 + 自建边界用例跑通 | 随阶段 3 |
| 6 报告 | 输出最终文档（含 commit hash）并向用户汇报 | 随阶段 1 |

阶段 3.5 是自动做的：改完算子代码先本地 commit，编译或 UT 失败时能把本算子干净退回改动前，不必手工反改。提交只包含本次审查的算子源码与新增 UT；工作区里其他无关改动保持未提交，也不会被自动 push。

**回退按路径做，不要 `git reset --hard`**：工作区里通常有其他算子的未提交改动，`git reset --hard` 会把它们一起永久删除，且无法用 git 恢复。用 `git checkout <改前 commit> -- "kernels/<op>/"` 只回退本算子。

### 三类情况需要先确认才能继续

| 情况 | 处理方式 | 原因 |
| --- | --- | --- |
| 静态检查类：空指针、除零校验、dtype 溢出、未初始化 | **可直接修改**，随后编译并跑 UT | 改动局部、语义明确，编译与 UT 可判定对错 |
| **越界 / 过拷贝类** | **先出报告，等确认后再改** | 加 UT 基本测不出来，mssanitizer 也不一定测得出来 |
| **Scalar 同步类（Ascend 950 Vector-to-Scalar（V_S）等）** | **先出报告，等确认后再改** | agent 对同步语义理解有限，误改会引入更隐蔽的竞态 |
| **单文件改动超过 20 行**（仅算子实现代码） | **先确认改动是否合理，再继续** | 改动变大后正确性不再显然 |
| **新增 UT 代码** | **不受行数限制**，可自由增加 case | UT 的价值在于覆盖面，一个完整边界用例本就要几十行 |

越界与同步类的报告必须给出：**精确到行号的代码段、成因推导、触发条件、`git diff` 形式的修改方案、需要开发者判断的待确认点**。

改动规模用脚本判定（退出码 3 = 有文件超阈值，需确认）：

```bash
OP=<算子名>
git diff --numstat HEAD -- "kernels/$OP/" "mx_driving/ops/*$OP*" "mx_driving/csrc/*$OP*" \
  | awk -v t=20 '$1+$2>t {print $3" ("$1+$2" 行)"; n++} END {exit (n?3:0)}'
```

命令限定到本次审查算子的路径：工作区里常有其他算子的未提交改动，全量统计会把它们算进来，导致**没改代码也报超阈值**。

## 中间产物目录

**所有**中间产物输出到 `{project}/.agent_ops_audit/`：

```text
{project}/.agent_ops_audit/
├── README.md
├── latest -> runs/<ts>-<op>
└── runs/<YYYYmmdd-HHMMSS>-<op>/
    ├── procedure.log           # 流程记录（人读）
    ├── OPERATORS.txt           # 算子清单（文件名不承载算子全名）
    ├── audit_<标签>.md         # 主报告（阶段 2 初稿，阶段 6 原地回填）
    ├── reports/<算子>.md       # 每算子分报告（仅多算子时）
    └── logs/                   # build.log、ut_<case>.log（未改码时不产生）
```

一次运行对应一个运行目录。**多算子时共用同一目录与同一份报告**，用 `+` 连接算子名：

| 情形 | 命令 | 目录 / 主报告 |
| --- | --- | --- |
| 单算子 | `--operator bev_pool_v3` | `…-bev_pool_v3/`、`audit_bev_pool_v3.md` |
| 多算子 | `--operator bev_pool_v3,bev_pool_v2` | `…-ops2-9abbc1/`、`audit_ops2-9abbc1.md` |

多算子的标签是 `ops<数量>-<6 位摘要>`，**名字长度有界**（10 个算子仍约 28 字符，不拼接全名以免撞 255 字节上限）。
算子全名见 `OPERATORS.txt`。

多算子运行会额外在 `reports/<算子>.md` 生成分报告，主报告只保留汇总与「按算子汇总」表；
单算子的输出保持不变。

创建运行目录：

```bash
RUN=".agent_ops_audit/runs/$(date +%Y%m%d-%H%M%S)-<标签>"
mkdir -p "$RUN/logs" && ln -sfn "runs/$(basename "$RUN")" .agent_ops_audit/latest
```

该目录已加入 `.gitignore`，属过程产物。

## "跑通"的标准

一次合格的验证必须同时满足：

1. 既有 UT 全部通过（无回归）；
2. agent 自己分析出**在哪种 shape/输入下该算子会报错或结果不对**；
3. 针对该输入**新建 UT case**，并在该 case 上跑通精度与功能。

只让既有 UT 通过不算完成。对越界与同步类问题，报告中会如实写明"无法由 UT 判定"，不会声称已验证。

## 编译方式

使用 DrivingSDK 仓库自带方式，不自行搭建编译工程：

```bash
# 编译（Atlas A2 / A3）
bash ci/build.sh --python=3.11

# 编译（Ascend 950）
bash ci/build.sh --a5 --python=3.11

# 等价方式
python3.11 setup.py bdist_wheel       # Ascend 950 加 --a5
```

编译始终是全量的（全部算子，约 10–20 分钟），无法只编译单个算子。

编译产物在 `dist/`，必须安装后才能跑 UT：

```bash
pip3 install --force-reinstall --no-deps dist/mx_driving-*.whl
```

参数：`--python` 指定 Python 版本（3.7~3.12，需与本机一致）、`--debug` Debug 构建、`--a5` 使用 arch35（Ascend 950）分支。

## 会得到什么

一份结构化文档，包含：

- **问题总览表**：编号、P0~P3 分级、类别、主位置、影响范围、处理状态、验证证据；
- **六维覆盖表**：每项检查的状态与证据缺口；
- **问题明细**：代码段、成因、触发条件、`git diff` 修改方案、验证结果；越界类与同步类另有附加必填项；
- **边界用例表**：用例名、对应问题、输入构造、修复前后结果、执行命令；
- **改动规模表**：逐文件增删行数、是否超 20 行阈值、确认状态；
- **验证记录表**：编译/安装/UT 命令、退出码、关键输出、日志路径；
- **产物清单**：本次运行的全部中间文件。

审查状态为 `已检查`、`发现问题`、`无法核实`、`不适用`；处理状态为 `待处理`、`已修复待验证`、`已验证`、`修复失败`、`不修复`。两套状态分列，`已检查` 不代表已证明没有 bug。

报告默认写入 `{project}/.agent_ops_audit/latest/audit_<op>.md`，同时在对话中给出结论汇报。

## 配套脚本

| 脚本 | 用途 |
| --- | --- |
| `scripts/run_ut.py` | 运行 UT 并结构化提取失败用例（自动在 `tests/torch/` 下执行；支持 `--case`、`--dry-run`、`--out-dir`） |
| `scripts/check_report.py` | 自检报告：章节齐全、环境已填、diff 覆盖、无占位符 |

环境探测、建运行目录、日志追加、20 行阈值判定都**不用脚本**：
分别是几条 shell 命令、`mkdir`、shell 重定向、一条 `git diff --numstat | awk`（见 SKILL.md）。

## 运行位置：必须在 `tests/torch/` 下

`pip install` 的包名是 `mx_driving`，而仓库根目录下也有同名目录 `mx_driving/`。在仓库根目录运行时，Python 会优先导入**源树**而非已安装的包；源树的 `mx_driving/_C/` 只有 `__init__.pyi`、没有 `_C*.so`，于是报：

```text
ImportError: cannot import name 'npu_sparse_conv3d' from 'mx_driving._C' (unknown location)
```

`(unknown location)` 是识别特征 —— 说明加载到的是源树占位目录。**这不是算子缺陷，也不是安装失败**，不要重新编译或重装，换到 `tests/torch/` 下运行即可：

```bash
cd tests/torch && python test_<op>.py
```

`scripts/run_ut.py` 已通过 `cwd=tests/torch` 自动规避。

## 运行前置条件

```bash
source <CANN>/set_env.sh    # 设置 ASCEND_OPP_PATH / ASCEND_HOME_PATH
npu-smi info                # 确认有可用 NPU
python --version            # 需与 ci/build.sh --python= 一致
```

缺少 NPU 或依赖时，报告中会标注相应步骤"未执行"及原因，不会用编译通过代替测试通过。

## 相关工具与资料

- **ascend-kg（可选）**：核实 `DataCopy*`、`HardEvent` 等 API 语义。不可用时记录证据缺口并继续。
- **Git**：按需查看本地修改和修复历史；缺少历史不阻塞源码审查。
- **UT/golden**：既有用例用于回归，新增用例用于覆盖 agent 自行发现的边界输入。

执行细节见 [SKILL.md](SKILL.md)；报告结构见 [报告模板](references/audit-report-template.md)；修复规范见 [修复与验证工作流](references/fix-and-verify-workflow.md)；用例编写见 [边界用例指南](references/ut-boundary-cases.md)。
