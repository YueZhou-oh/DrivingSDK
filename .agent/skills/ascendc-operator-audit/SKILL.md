---
name: ascendc-operator-audit
description: 对 DrivingSDK 的 AscendC 算子执行"审查-方案评审-修复-编译-边界 UT 验证-出报告"的端到端 workflow，覆盖 kernels、mx_driving/ops 和 mx_driving/csrc 的跨层契约、算术、搬运和 Ascend 950 Scalar 同步；越界与同步类问题先出代码级报告并给出 git diff，经开发者确认后再改代码。
metadata:
  short-description: 审计、修复并验证 DrivingSDK AscendC 算子
---

# AscendC 算子审计与修复 workflow

以 UT/golden 的预期计算为起点，贯通 `mx_driving/ops -> mx_driving/csrc -> host/tiling -> kernel -> 返回结果`，检查各层是否实现同一算法；对确认的问题先出方案报告，经确认后用仓库自带方式编译、自建边界 UT 用例验证精度，最后输出结构化文档。

本 skill 是一条**有副作用**的 workflow：会修改源码、执行编译和运行 UT。所有写操作必须先取得授权并按阶段汇报。越界类与同步类问题**只出报告、等开发者确认后**才动代码。用户只要求审查时，执行到阶段 2 后停下。

## 阶段与授权

| 阶段 | 内容 | 副作用 | 所需授权 |
| --- | --- | --- | --- |
| **0 环境确认** | **探测 conda/CANN/NPU 型号与待检测文件列表，以表格列出并等用户确认** | 只读 | **必须确认后才进入阶段 1** |
| 1 审查 | 全链路对照、六维检查、形成问题清单 | 只读 | 随阶段 0 |
| 2 方案评审 | 输出问题报告；**越界类/同步类，以及单文件改动 >20 行的方案，必须等开发者确认** | 只读（写产物） | 随阶段 0 |
| 3 修复 | 静态检查类小改动可直接改；其余按已确认方案改 | 改源码 | 见「改动规模阈值」 |
| 3.5 本地提交 | 只提交本算子相关文件，留下可回退的还原点 | **建本地 commit（不 push）** | 自动执行 |
| 4 编译 | 用仓库自带方式编译并安装 | 生成构建产物 | 随阶段 3 |
| 5 测试 | 运行既有 UT + 自建边界用例，验证精度 | 运行算子、写测试文件 | 随阶段 3 |
| 6 报告 | 输出最终结构化文档与汇报，标注每条问题的最终状态 | 写产物文件 | 随阶段 0 |

阶段可以单独执行。用户说"审查这个算子"时执行阶段 0→2 后停下等待确认。

**关键约束**（不满足则不得继续）：

1. **未完成阶段 0 的环境与文件清单确认，不得开始审查或修改代码。**
2. 越界类与同步类问题，不先征求开发者意见就不得动代码。
3. 任何**单文件改动超过 20 行**的方案，必须先确认改动是否合理。
4. 所有中间产物必须写入 `{project}/.agent_ops_audit/`。
5. 改完算子代码后**先本地 commit 再编译**（阶段 3.5），只提交本算子相关文件，且**不 push**。

## 强制顺序

```text
0 环境确认 → 探测 conda/CANN/NPU/架构 → 列出待检测文件 → 【等待用户确认】  ← 起点关卡
1 审查 → 按已确认的范围做全链路对照与六维检查
2 方案评审 → 输出报告 → 【越界/同步类、或单文件>20行：等待开发者确认】   ← 关卡
3 修复 → 静态检查类小改动直接改；其余按已确认方案改
3.5 本地提交 → 改完立即 commit，留下可回退的还原点（有编译/UT 失败才能干净回退）
4 编译 → bash ci/build.sh --python=<ver>（Ascend 950 加 --a5）→ pip install whl
5 测试 → 既有 UT 回归 + 自建边界用例跑通精度
6 报告 → 回填最终状态（含 commit hash），向用户汇报
```

修复未通过编译或测试时，回到阶段 3 修正；不得把未验证的修复写成"已修复"。

## 阶段 0：环境确认（起点，必须等用户确认）

**在审查任何代码之前，先探测环境并以表格列出，等用户确认后再继续。** 环境判错会导致编译参数错误、UT 无法运行、或改了本机跑不到的代码分支却声称已验证。

### 0.1 探测环境

用下面这段 shell 一次拿到全部确认项（**不需要脚本**）：

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh" 2>/dev/null
echo "conda   : ${CONDA_DEFAULT_ENV:-未激活}  ${CONDA_PREFIX:-}"
echo "python  : $(python -V 2>&1)"
echo "CANN    : ${ASCEND_HOME_PATH:-未设置}"
python -c "import torch, torch_npu; print('torch   :', torch.__version__, '/', torch_npu.__version__); print('npu     :', torch.npu.get_device_name(0))"
ls -d kernels/<op>/op_kernel/arch35 kernels/<op>/op_host/arch35 2>/dev/null || echo "arch35 : 不存在"
```

芯片型号决定架构，`arch35/` 是否存在决定代码归属，两者合起来给出「代码归属」一项：

| 芯片型号 | `arch35/` | 代码归属 |
| --- | --- | --- |
| `Ascend910B*` / `Ascend910_93xx` | 无 | Atlas A2，按 arch35 外代码审查 |
| `Ascend910B*` / `Ascend910_93xx` | 有 | 按 arch35 外代码审查（arch35 内为 Ascend 950 专用，本机跑不到） |
| `Ascend950*` | 有 | Ascend 950，按 arch35 内代码审查 |
| `Ascend950*` | 无 | Atlas A2 / Ascend 950 **共用同一套代码**，Scalar 同步照常检查 |

### 0.2 向用户确认的表格

**只列必要项，避免信息过载。**确认表固定为下列内容：

| 项目 | 值 | 说明 |
| --- | --- | --- |
| conda 环境 | 环境名（路径） | 环境名与路径显示一个即可，不并列成两行 |
| Python | 版本 | 须与 `ci/build.sh --python=` 一致 |
| CANN | `ASCEND_HOME_PATH` | 含版本；**不列** `ASCEND_OPP_PATH` |
| NPU 芯片 | 型号及产品系列 | 如 `Ascend910_9382（Atlas A2 训练系列产品，A3 同）`；型号已足以确定设备架构，**不单列**数量 |
| torch / torch_npu | 版本 | 编译与 UT 依赖这两者 |
| 算子 | 算子名 | |
| 代码归属 | 本次审查哪一套实现 | 不单列"是否存在 arch35"，其结论已含在此项 |

以下情况**不写入确认表**（内部探测仍会做，仅不展示）：

- `ASCEND_OPP_PATH`、NPU 数量、`set_env.sh` 是否存在等次要路径与计数；
- CXX11 ABI 等框架细节（仅在**导入失败**时才作为异常提示）；
- "算子是否存在 `arch35/`"这一布尔值（其结论已体现在「代码归属」中）。

异常项仍然要提示：conda 未激活、CANN 未设置、无可用 NPU、torch 导入失败、算子目录不存在。异常提示与确认表分开呈现，见 0.4。

用户未确认前不得进入阶段 1。用户调整环境或范围后，重新探测并再次确认。

### 0.3 各层文件列表

按接口/适配、host/tiling/注册/构建、kernel、UT/golden 分组，列出**具体文件路径及用途**：

| 层 | 文件 | 用途 |
| --- | --- | --- |
| 接口/适配 | `mx_driving/ops/<op>.py` | Python 接口与参数校验 |
| 适配层 | `mx_driving/csrc/<Op>.cpp` | `_C` 扩展绑定、EXEC_NPU_CMD |
| host/tiling | `kernels/<op>/op_host/<op>.cpp` | Tiling、InferShape、注册 |
| kernel | `kernels/<op>/op_kernel/<op>.cpp` | 算子计算主体 |
| kernel（Ascend 950） | `kernels/<op>/op_kernel/arch35/<op>.cpp` | 仅存在 arch35 时列出 |
| UT/golden | `tests/torch/test_<op>.py` | 参考实现与断言 |

未找到的层注明缺失，不用目录或通配符代替文件清单。同时告知用户可选择「由 agent 自动确定范围」；未回复不等于自动授权。

### 0.4 环境异常的处理

确认表下方**另起一段**列出异常项（不要混进表格），并先与用户确认如何处理，不得静默继续：

| 异常 | 影响 | 处理 |
| --- | --- | --- |
| 未激活 conda 环境 | 依赖版本可能不符 | 确认目标环境名并 `conda activate` |
| `ASCEND_HOME_PATH` 未设置 | 无法编译 | 先 `source <CANN>/set_env.sh` |
| 无可用 NPU | 无法运行算子与 UT | 只能做静态审查，UT 结论记为未执行 |
| torch / torch_npu 导入失败 | 无法编译与跑 UT | 同上 |
| `--python` 版本与本机不一致 | `ci/build.sh` 直接退出 | 按实际版本传参 |
| 算子目录不存在 | 范围错误 | 与用户核对算子名 |

## 问题分流：什么能直接改，什么要先确认

按问题性质与改动规模共同决定能否直接进入修复：

| 问题类别 | 能否直接修复 | 原因 |
| --- | --- | --- |
| 静态检查类：空指针、除零/模零校验、dtype 溢出、未初始化 | **可以直接改**（规模内） | 改动局部、语义明确，编译与 UT 可判定对错 |
| 编译类（类型、注册、API 误用） | 可以直接改 | 编译结果即可判定对错 |
| 契约/布局/校验类 | 可以直接改 | UT 与 golden 能判定对错 |
| **越界 / 过拷贝类** | **必须等待确认** | 加 UT 基本测不出来，mssanitizer 也不一定测得出来；必须靠人工评审代码推导 |
| **Scalar 同步类（Ascend 950 Vector-to-Scalar（V_S）等）** | **必须等待确认** | agent 对同步语义理解有限，误改可能引入更隐蔽的竞态 |
| **任何单文件改动 >20 行** | **必须等待确认** | 见下节阈值规则 |

越界类与同步类的报告内容要求见 [越界类问题报告](#越界类问题报告) 与 [同步类问题报告](#同步类问题报告)；详细模板见 [audit-report-template.md](references/audit-report-template.md)。

## 改动规模阈值：单文件超过 20 行必须确认

静态检查类问题的改动通常很小（空指针判断、除零校验、dtype 扩宽），这类改动 agent 直接修改是合理的。但**改动一旦变大，正确性就不再显然**，必须让开发者判断是否合理。

| 规则 | 说明 |
| --- | --- |
| 阈值 | **单个文件改动超过 20 行** → 必须先向开发者确认改动是否合理 |
| 行数口径 | `git diff --numstat` 的新增行数 + 删除行数（含新增与删除） |
| 按文件判定 | 逐个文件判断，不是按改动总量 |
| **适用范围** | **仅限算子实现代码**（`kernels/`、`mx_driving/ops`、`mx_driving/csrc` 等） |
| **不受限** | **新增 UT 代码不受行数限制**（见下） |
| 确认内容 | 展示该文件的 diff 摘要、改动原因、涉及的问题编号，说明为何需要这么多行 |
| 确认前 | **不得进入阶段 4（编译）**，`git` 改动应保留在原处以便开发者查看 |
| 确认后 | 按开发者意见调整；若开发者认为不合理，回到阶段 3 缩小改动或改用其他方案 |

用下面这条命令判定（逐文件统计新增+删除行数，`tests/` 天然不在统计范围内）：

```bash
OP=<算子名>
git diff --numstat HEAD -- "kernels/$OP/" "mx_driving/ops/*$OP*" "mx_driving/csrc/*$OP*" \
  | awk -v t=20 '$1+$2>t {print $3" ("$1+$2" 行)"; n++} END {exit (n?3:0)}'
```

**必须限定到本次审查算子的路径，不要用 `-- kernels/ mx_driving/` 全量统计。** 开发者工作区里常带有
其他算子的未提交改动；全量统计会把这些改动一起算进来，于是**即使本次没改任何代码，也会报出超阈值文件**，
把 agent 引向一个根本不在审查范围内的算子去等确认。例如工作区里有 `subm_sparse_conv3d` 的既有改动时，
全量命令会稳定报出它的两个文件（41 行、370 行）并返回退出码 `3`。

退出码 `3` 表示存在超阈值文件，需向开发者确认；`0` 表示可直接继续。有文件超阈值时**停下等确认**，
把文件路径与实际行数展示给开发者，不要只报一个总数。

若发现超阈值的文件**不属于本次审查的算子**，说明它是工作区里既有的无关改动：不要为它走确认流程，
也不要提交它（见阶段 3.5 的「无关改动」约束），只需在报告中注明工作区存在无关改动即可。

`git diff` 看不到**未跟踪的新文件**。若新增了算子实现文件（少见），先用 `git add -N <file>`
使其可被 `git diff` 统计，再用上面的命令。

### UT 代码不受行数限制

**测试代码不参与阈值判定。** UT 的价值在于覆盖面，一个完整的边界用例通常要写上 `gen_inputs`、CPU golden、断言和用例本体，新增几十行是正常的。因此：

- `tests/` 下的新增与修改**不触发确认**，可自由增删 case；
- 鼓励一次补充多个 case 覆盖不同边界维度，不要为了控制行数而删减用例；
- 若同时改了算子实现与测试，只对**实现部分**计行数（上面的命令已排除 `tests/`）。

注意：UT 不受行数限制，**不等于**可以放宽正确性要求——新增用例仍必须真正跑通精度（见阶段 5），且不得修改既有断言来迁就实现。

注意：

- 统计时排除 `.agent/skills/`（属 skill 自身维护）与 `tests/`（UT 不受限）。
- 阈值可由开发者指定，但**不得自行上调**以绕过确认。

## 中间产物目录

**所有**中间产物统一输出到 `{project}/.agent_ops_audit/`，不写入 `build/`、仓库根目录或其他位置。

建目录用一条 shell 即可（`<标签>` 的取名规则见下节）：

```bash
RUN=".agent_ops_audit/runs/$(date +%Y%m%d-%H%M%S)-<标签>"
mkdir -p "$RUN/logs"
ln -sfn "runs/$(basename "$RUN")" .agent_ops_audit/latest
```

创建结构：

```text
{project}/.agent_ops_audit/
├── README.md                        # 目录说明（首次创建时写一次）
├── latest -> runs/<ts>-<op>         # 最近一次运行
└── runs/<YYYYmmdd-HHMMSS>-<标签>/
    ├── audit_<标签>.md              # 主报告（唯一权威产物）
    ├── procedure.log                # 流程记录（人读）
    ├── OPERATORS.txt                # 算子清单（文件名不承载全名）
    ├── reports/<算子>.md            # 分报告（仅多算子时生成）
    └── logs/
        ├── build.log                # 编译 + 安装日志（合并）
        └── ut_<case>.log            # UT 日志
```

**只保留这几类文件，不要额外产出。** 具体约定：

| 产物 | 内容 | 说明 |
| --- | --- | --- |
| `audit_<标签>.md` | **主报告，唯一权威产物** | 问题明细、git diff、用例、验证记录都在这里；阶段 2 初稿，阶段 6 **原地覆盖** |
| `procedure.log` | 流程记录（人读） | 跑过哪些步骤、得到什么结论、哪些没验证 |
| `reports/<算子>.md` | 每算子分报告 | 仅多算子时生成，含该算子的明细与 diff |
| `OPERATORS.txt` | 算子清单 | 多算子时用于查看本次审了哪些算子 |
| `logs/build.log` | `ci/build.sh` 与 `pip install` 的输出 | 多次构建追加到同一文件 |
| `logs/ut_<case>.log` | UT 运行日志 | 每个用例一份 |

不要做的几件事：

- **不要**再产出一份结构化元数据（`report.json` / `run.json` / `issues.json` / `changes.json`）。
  环境快照、问题计数、算子列表**全部写进 `audit_<标签>.md`**（§1 环境表、§3 统计行、§2 文件清单）。
  实测过：这类 JSON 没有读者，内容与报告重复，还会因为手工维护不及时而与报告不一致
  （曾出现 JSON 里留着已删除脚本产出的 `soc_arch`、以及违反约定的 `ASCEND_OPP_PATH`）。
- **不要**产出 `audit_<op>.final.md` —— 阶段 6 直接回填 `audit_<op>.md`，避免两份内容重复的报告。
- **不要**建 `snippets/` 目录 —— 代码片段与 `git diff` 直接写进报告正文；需要单独留存的 diff 作为独立文件放在运行目录下即可，不必建目录。
- **不要**给每条命令各建一个日志文件（如 `build.log` + `build_full.log` + `install.log`）—— 统一追加到 `logs/build.log`。

`procedure.log` 与机器日志的分工：

- `build.log` / `ut_*.log` 是 `logs/` 下的**原始输出**，只追加、不加工；
- `procedure.log` 放在运行目录**外层**（与报告同级），是**人读的流程小结**，写清「做了哪些步骤、得到什么结论、哪些没验证」，让人不必翻日志就能判断结论是否站得住。两类都保留，不要互相合并。

追加日志用 shell 重定向即可，每次编译/安装前先写一段带命令与时间的表头：

```bash
LOG=.agent_ops_audit/latest/logs/build.log
{
  echo; echo "======"
  echo "## 编译 ci/build.sh --python=3.11"
  echo "## 时间：$(date '+%Y-%m-%d %H:%M:%S')"
  echo "## 命令：bash ci/build.sh --python=3.11"
  echo "======"
} >> "$LOG"
bash ci/build.sh --python=3.11 >> "$LOG" 2>&1; echo "## 退出码：$?" >> "$LOG"
```

UT 日志由 `run_ut.py --out-dir` 指定并自动落到 `logs/`。中间产物**要随代码一起提交**（见阶段 6 的提交要求），便于回溯当时的证据。

### 文件命名规则（单算子与多算子）

**核心约束：名字长度必须有界，不随算子数增长。**

命名由**算子标签（operator label）**决定：

| 情形 | 算子标签 | 运行目录 | 报告文件 |
| --- | --- | --- | --- |
| 单算子 | `bev_pool_v3` | `…-bev_pool_v3/` | `audit_bev_pool_v3.md` |
| 多算子 | `ops10-50c660` | `…-ops10-50c660/` | `audit_ops10-50c660.md` |

多算子用 `ops<数量>-<6 位摘要>`，**不拼接算子全名**。原因：

- 拼接全名时长随算子数线性增长 —— 10 个算子已达 166 字符，20 个会撞文件系统 255 字节上限；
- 长文件名在终端、tab、编辑器里都无法阅读；
- 摘要取算子列表的 SHA1 前 6 位，同一个算子集合可稳定复现同一标签：

```bash
# 多算子标签：算子用换行连接后取 sha1 前 6 位
OPS="bev_pool_v3
bev_pool_v2
add_relu"
LABEL="ops$(echo "$OPS" | wc -l)-$(printf '%s' "$OPS" | sha1sum | cut -c1-6)"
# -> ops3-<6位摘要>；单算子直接用算子名作 LABEL
```

**算子清单不放在文件名里**，而是写入运行目录下的 `OPERATORS.txt`（完整列表，`cat` 即可查看）：

```bash
# 单算子
LABEL=bev_pool_v3
RUN=".agent_ops_audit/runs/$(date +%Y%m%d-%H%M%S)-$LABEL"; mkdir -p "$RUN/logs"
printf '%s\n' "$OPS" | nl -w2 -s'. ' > "$RUN/OPERATORS.txt"   # 顺序即审查顺序

# 多算子：LABEL 用上面的摘要形式，报告名随之变为 audit_<LABEL>.md
```

其余约定：

- 一次运行 = 一个运行目录；多算子的环境、清单、统计都写在**同一份主报告**里。
- 每个问题**必须**标明归属算子，多算子时主报告的问题总览要有「算子」列。
- 每个算子的 `arch35` 归属**分别判定**（`ls -d kernels/<op>/op_kernel/arch35`），不因多算子运行而互相污染。
- UT 日志名取自测试文件名（`ut_test_<op>.log`），本身含算子名，多个算子共用 `logs/` 不冲突。

### 多算子时的报告组织

算子多时**不要把全部明细塞进一份报告**（10 个算子的 diff 可达数百 KB）。采用**主报告 + 分报告**：

```text
<run>/
├── audit_ops10-50c660.md     # 主报告：环境、算子清单、问题总览、按算子汇总、覆盖、结论
├── reports/                  # 分报告：每个算子一份
│   ├── bev_pool_v3.md        # 该算子的问题明细、diff、边界用例、改动
│   └── …
├── OPERATORS.txt
└── logs/
```

| 报告 | 内容 |
| --- | --- |
| 主报告 | 环境确认、算子清单、问题总览（含「算子」列）、**按算子汇总表**、六维覆盖、验证记录、结论 |
| `reports/<算子>.md` | 该算子的级别分布、问题总览、**问题明细（含 git diff）**、边界用例、改动规模 |

生成方式：**agent 直接按模板写出 Markdown**（不再经由 JSON 渲染）。主报告写到
`.agent_ops_audit/latest/audit_<标签>.md`；多算子时每个算子的分报告写到同目录 `reports/<算子>.md`。

- 单算子运行**不生成** `reports/`，主报告即完整报告。
- 写完用 `check_report.py` 自检（章节是否齐全、环境是否填、diff 是否覆盖）。

## 架构归属细则

阶段 0 探测到设备架构后，按本节判定目标算子的代码归属与 Scalar 同步适用性。

脚本从 `npu-smi` 与 `torch_npu.get_device_name()` 读取芯片型号，并结合算子目录结构给出审查范围。

### 术语约定

文档、报告与代码注释统一使用下列命名（与 `docs/zh/` 一致）：

| 代码架构简称 | 对外产品名称 | 说明 |
| --- | --- | --- |
| Atlas A2 | Atlas A2 训练系列产品（A3 同） | `arch35/` 之外的实现；构建时 `USE_ARCH35=OFF` |
| Ascend 950 | Ascend 950 系列产品 | `arch35/` 内的实现；构建时加 `--a5`（`USE_ARCH35=ON`） |

首字母缩略形式（如 `A2`、`A5`）仅允许出现在命令行参数（`--a5`）、目录名（`arch35`）和变量名中，正文与报告一律写全称。

### 判定规则

| 环境 | 算子是否存在 `arch35/` | 代码归属与审查范围 |
| --- | --- | --- |
| **Ascend 950** | 存在 | `arch35/` 内为 **Ascend 950 专用实现**；`arch35/` 外为 Atlas A2。本次审查**只覆盖 arch35/ 内文件** |
| **Ascend 950** | 不存在 | **Atlas A2 与 Ascend 950 共用同一套代码**；该套代码在 Ascend 950 上同样运行，**Scalar 同步维度照常检查** |
| **Atlas A2** | 存在 | 当前设备运行 `arch35/` 外的 Atlas A2 实现。arch35/ 内代码**可审查但无法在本机验证**，须显式说明 |
| **Atlas A2** | 不存在 | Atlas A2 / Ascend 950 共用实现，按 Atlas A2 路径审查 |

这一规则与 `kernels/CMakeLists.txt` 的 `USE_ARCH35` 分支一致：开启时若存在 `op_host/arch35`、`op_kernel/arch35` 则优先取该目录，否则回落到同层文件。

### Ascend 950 Scalar 同步的适用范围

**只要环境是 Ascend 950，就要检查 Scalar 同步，不因缺少 `arch35/` 而跳过。**

| 情形 | 是否检查 Scalar 同步 | 理由 |
| --- | --- | --- |
| Ascend 950 + 存在 arch35 | **检查**（仅 arch35/ 内） | Ascend 950 专用路径 |
| Ascend 950 + 无 arch35 | **检查**（共用代码） | 共用实现同样在 Ascend 950 上运行，同步缺陷同样会触发 |
| Atlas A2（任意） | 不适用 | 本机非 Ascend 950；若代码共用，结论须标注"未在 Ascend 950 上验证" |

无 `arch35/` 时，同步维度状态写 `已检查` 或 `发现问题`，并在说明中注明"Atlas A2 / Ascend 950 共用实现，同步结论按共用代码推导"，**不得**写成 `不适用`。

### 对流程的影响

| 项 | 影响 |
| --- | --- |
| 编译参数 | Ascend 950 必须加 `--a5`（否则编的是 Atlas A2 分支） |
| 覆盖维度 | Scalar 同步在**所有 Ascend 950 环境**下展开，含无 arch35 的共用实现 |
| 结论表述 | 必须写明所验证的架构；跨架构结论标注为未在本机验证 |
| 修改范围 | 不得改与本次环境无关的架构分支；若确需修改，须先说明无法在本机验证 |

## 范围调整

阶段 0 已确认文件清单。审查过程中如需调整：

1. 审查中发现需纳入新文件时，人工模式先展示新增文件并等待确认，期间可继续审查已确认文件；自动模式说明补充范围后继续。
2. 用户明确排除的文件不得自行纳入，相关证据缺口写入报告。

范围确认只授权审查，不授权修改源码或运行代码。

范围确定后立即建立中间产物目录，后续所有产物写入其中：

```bash
RUN=".agent_ops_audit/runs/$(date +%Y%m%d-%H%M%S)-<标签>"
mkdir -p "$RUN/logs" && ln -sfn "runs/$(basename "$RUN")" .agent_ops_audit/latest
```

## 审查流程

范围确定后，按 [review-procedure.md](references/review-procedure.md) 执行以下流程。该文档集中维护检查方法，本节只说明顺序和参考入口。

1. **建立全链路对照**：从 UT 输入、golden 公式和断言出发，追踪 Python/C++ 适配、host/tiling、kernel 计算与最终返回结果。以同一张量或字段贯穿各层，记录布局、类型、单位、合法范围和实际表达式；契约检查与 golden 对照一起完成。缺少参考时记录缺口，继续其他静态推导。
2. **查阅相关历史案例**：先读 [案例库导读与目录](references/historical-fix-diffs.md)，按当前数据路径和风险选择案例，再将其审查要点带回目标代码。案例不能代替当前证据，也不能限制检查范围。
3. **深入风险检查**：基于上述输入范围，检查算术与防御性编码，分别证明搬运的 actual/aligned/allocated/source_available、地址、尾块和槽位。Ascend 950 环境下须证明 Vector-to-Scalar（V_S）依赖：有 arch35 时针对 arch35/ 内代码，无 arch35 时针对 Atlas A2 / Ascend 950 共用的同一套代码（共用实现同样在 Ascend 950 上运行，**不得跳过**）。Atlas A2 环境不展开该专项。
4. **核实疑点**：API 语义有疑问时按"可选：Ascend KG API 核验"查询 KG。确认缺陷必须有当前代码证据，未确认疑点另列。
5. **形成问题清单**：按 [问题分级](#问题分级) 编号，作为后续修复、测试和报告的唯一来源。清单在阶段 2~5 中持续维护状态。

## 统一状态

所有说明和报告只使用以下四种状态：

| 状态 | 含义 |
| --- | --- |
| 已检查 | 完成该维度的静态对照，未确认缺陷；不代表已证明绝对正确 |
| 发现问题 | 存在由当前代码证据支持的缺陷 |
| 无法核实 | 缺少文件、API 语义或其他关键证据，需写明具体缺口 |
| 不适用 | 该维度对目标实现不适用，需说明依据，例如 Atlas A2 环境下的 Scalar 同步专项 |

每次覆盖六个维度：实现书写与契约、ops/csrc/kernel 跨层逻辑、UT/golden 逻辑对照、防御性算术、数据搬运与过拷贝、Ascend 950 Scalar 同步。同一维度同时有缺陷和缺口时记为 `发现问题`，并保留缺口说明。

修复与测试引入第五种结果状态，仅用于问题清单的"处理状态"列，与上述审查状态分列，不得混用：

| 处理状态 | 含义 |
| --- | --- |
| 待处理 | 已确认，尚未修改 |
| 已修复待验证 | 已改代码，尚未编译/测试 |
| 已验证 | 编译通过且相关 UT/边界用例通过 |
| 修复失败 | 修改后编译或测试失败，需重新处理 |
| 不修复 | 用户明确排除，或修复风险大于收益，需说明理由 |

## 阶段 2：方案评审与问题报告

按 [audit-report-template.md](references/audit-report-template.md) 直接写出 Markdown 报告（agent 手写，不经 JSON 渲染）。
写完执行自检。脚本默认按"未修改源码"检查，**本次确实改了算子实现代码时必须加 `--source-changed`**，
否则会被误判为"未改码却写了 UT 通过结果"的矛盾：

```bash
# 改了算子实现代码（阶段 3 修过东西）
python .agent/skills/ascendc-operator-audit/scripts/check_report.py \
    --report .agent_ops_audit/latest/audit_<标签>.md --source-changed

# 只审查、没改代码
python .agent/skills/ascendc-operator-audit/scripts/check_report.py \
    --report .agent_ops_audit/latest/audit_<标签>.md
```

必须显式传 `--source-changed`，不要改成让脚本自己探测 git 状态：阶段 3.5 已经 commit 过，
此时工作区是干净的，按 git 探测会得出"没改源码"的错误结论。

报告写入 `{project}/.agent_ops_audit/latest/audit_<op>.md`，并在对话中给出结论摘要。先建立运行目录（见[中间产物目录](#中间产物目录)）。

<a id="越界类问题报告"></a>

### 越界 / 过拷贝类问题报告（必填项）

这类问题**加 UT 基本测不出来**，即使 mssanitizer 也不一定测得出来，因此不能靠测试证明，必须靠代码推导 + 人工评审。报告中每条越界问题必须完整给出：

| 必填项 | 要求 |
| --- | --- |
| 越界代码段位置 | 精确到 `文件:行号`，并**粘贴相关代码段**（含足够上下文，通常 5~15 行） |
| 越界量推导 | 逐项列出 `actual` / `aligned` / `allocated` / `source_available`，算出最大访问末端地址，与分配边界比较；说明是读越界还是写越界 |
| 可能的原因 | 说明为何会越界，例如"用 AlignUp 后的数量从 GM 读取"、"尾块复用了首个 task 的对齐量"、"混淆逻辑步长与分配步长" |
| 触发条件 | 具体 shape / dtype / 尾块 / 槽位条件，指明哪类输入会命中 |
| 影响 | 读到相邻张量、覆盖其他数据、结果不稳定或崩溃 |
| 修改方案（`git diff`） | **必须给出 unified diff 形式的修改方案**，含真实行号与足够上下文 |
| 待确认问题 | 明确列出需要开发者判断的点（如"该路径是否保证源张量尾部有 padding"） |

修改方案用 `git diff` 格式，示例：

```diff
--- a/kernels/<op>/op_kernel/<file>.cpp
+++ b/kernels/<op>/op_kernel/<file>.cpp
@@ -88,7 +88,9 @@
-    int32_t rankNum = AlignUp(actualRankNum, B32_DATA_NUM_PER_BLOCK);
-    DataCopy(ranksBev_[rankOffset0], ranksBevGm_[taskIdx * avgRankNum_], rankNum);
+    DataCopyPad(ranksBev_[rankOffset0], ranksBevGm_[taskIdx * avgRankNum_],
+                {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
```

报告后**停下等待开发者确认**。得到确认后再进入阶段 3，且只按确认的方案修改。

<a id="同步类问题报告"></a>

### 同步类问题报告（必填项）

agent 对同步语义的理解一般，因此这类问题同样**只报告、不直接改**。报告中每条同步问题必须给出：

| 必填项 | 要求 |
| --- | --- |
| 同步代码段位置 | 精确到 `文件:行号`，**粘贴生产者、同步点、消费者三段代码** |
| 数据依赖链 | 生产者（哪条指令写哪个 buffer/槽位）→ 同步点（SetFlag/WaitFlag/Barrier 的方向与事件 ID）→ 消费者（哪条指令读同一数据） |
| 疑点说明 | 说明缺什么依赖或哪个依赖方向/ID 不匹配，并注明**这是静态推导，未经运行验证** |
| 触发条件与影响 | 哪条路径（正常/尾块/提前返回/错误分支）会命中，后果是精度问题还是竞态 |
| 适用架构 | Ascend 950 环境均适用：有 arch35 时针对 arch35/ 内代码，无 arch35 时针对共用代码 |
| 修改方案（`git diff`） | 给出建议的 diff，并**明确标注为待确认**，说明不确定之处 |
| 待确认问题 | 列出需要开发者判断的点，例如"该 V→S 依赖是否已被更外层的 PIPE_ALL 覆盖" |

若对 API 语义没有把握，先按"可选：Ascend KG API 核验"查询，仍不确定时如实说明，不臆断。

报告后**停下等待开发者确认**。开发者可能直接给出正确改法，按其意见执行。

## 阶段 3：修复

按 [fix-and-verify-workflow.md](references/fix-and-verify-workflow.md) 执行。进入本阶段前确认：

1. 越界类与同步类问题**已获开发者确认**；
2. 预估单文件改动 **不超过 20 行**，或超阈值部分已获确认。

静态检查类小改动（空指针、除零校验、dtype 溢出、未初始化）可直接修改，改完按第 4、5 阶段编译并跑 UT。修完立即复核实际规模（命令见[改动规模阈值](#改动规模阈值单文件超过-20-行必须确认)，**注意限定本算子路径**）：

```bash
OP=<算子名>
git diff --numstat HEAD -- "kernels/$OP/" "mx_driving/ops/*$OP*" "mx_driving/csrc/*$OP*" \
  | awk -v t=20 '$1+$2>t {print $3" ("$1+$2" 行)"; n++} END {exit (n?3:0)}'
```

若退出码为 `3`（有文件超 20 行），**停下等待开发者确认**，不要直接进入编译。实际改动超出预估是常见情况（例如原本以为改一行、实际要重构循环），必须按实际行数判定。

## 阶段 3.5：改动后立即本地提交

**改完算子代码、进入编译之前，先在本地建一个 commit。** 这不是走形式：编译或 UT 一旦失败，需要把代码干净地退回改动前的状态；没有还原点时只能手工反向编辑，容易改错或漏改。

### 做法

```bash
# 1) 改动前先记下还原点
BEFORE=$(git rev-parse HEAD)    # 记到报告 §8，即"改前 commit"
git status --porcelain kernels/<op>/ mx_driving/csrc/ mx_driving/ops/   # 应为空，否则先问清来源

# 2) 改完只提交算子相关文件（不要把无关改动卷进来）
git add kernels/<op>/ tests/torch/test_<op>_boundary*.py
git commit -F - <<'MSG'
<op>: 修复 <问题编号列表>

<每条问题一行：结论 + 改法>

验证结果见 .agent_ops_audit/latest/audit_<op>.md §8
MSG
git rev-parse HEAD          # 记到报告 §8，即"修复 commit"
```

commit message **不写编译/UT 结果**：此时验证还没跑，写了只能是编的，事后也不会有人回来补。
结果统一记在报告 §8，commit message 只指向报告，保证提交信息在提交那一刻就是真话。

### 约束

| 项 | 要求 |
| --- | --- |
| 提交内容 | **只提交本次审查的算子相关文件**（算子源码 + 新增 UT） |
| 无关改动 | 工作区里与本算子无关的改动（其他算子、构建配置）**保持未提交**，不要顺手 `git add -A` |
| 中间产物 | `.agent_ops_audit/` 保留在本地即可；是否入库由用户决定，不与算子修复混在一个 commit |
| commit message | 只写问题编号与改法，**不写编译/UT 结果**（提交时验证还没跑，写了只能是编的），并指向报告 §8 |
| 验证失败 | 退回阶段 3 修正后**再加一个 commit**，不要 `--amend` 掩盖失败过程 |
| 需要回退时 | **按路径回退，不要 `git reset --hard`**（见下） |
| 不推送 | 阶段 3.5 **只做本地 commit**，不 push；推送与否由用户决定 |

**回退必须按路径做，禁止 `git reset --hard`。** 工作区里通常存在与本算子无关的未提交改动（其他算子、`kernels/CMakeLists.txt` 等），`git reset --hard` 会**把它们一起永久删除**，且这些改动从未进入任何 commit，删掉后无法用 git 恢复。

```bash
# 正确：只把本算子的文件恢复到改动前，无关改动原样保留
git checkout <改前 commit> -- "kernels/$OP/"     # 需要时补上适配层文件
git status --porcelain                            # 确认无关改动仍在

# 错误：会连带删除工作区里所有未提交的无关改动
git reset --hard <改前 commit>
```

回退后工作区里本算子的改动会重新变成「未提交」状态；确认不需要了再用 `git checkout --` 丢弃。

**没有修改源码时不做提交**，也不编译、不跑 UT（见阶段 4 的前置门槛）。

## 阶段 4：编译与安装

<a id="no-change-no-build"></a>

> **前置门槛：没有修改源码，就不要编译、不要跑 UT。**
>
> 进入本阶段前先确认本次**真的改动了算子实现代码**：
>
> ```bash
> git status --porcelain kernels/<op>/ mx_driving/csrc/ mx_driving/ops/
> ```
>
> - **输出为空**（只写了报告、只加了 UT、或方案还停在"待确认"）→ **阶段 4、5 全部跳过**。
>   报告 §8 写「本次未执行编译与 UT」并说明原因。
> - **有改动** → 正常执行编译、安装、UT，并把结果回填报告 §8。
>
> 为什么必须这样：报告 §5 里已经给出了 git diff 修改方案，如果 §8 又列出"编译 0 / UT OK"，
> 读者会合理地以为**那些 diff 已经改进去并验证过了**。未改码却给验证结果，是最容易造成
> 误判的一种报告缺陷。
>
> 唯一例外：为**确认某个缺陷是否存在**而做的最小复现实验（例如直接调用算子看是否报错）可以做，
> 但必须在报告中明确标注「该实验只用于确认缺陷存在，不构成对修改方案的验证」，
> 且过程写进 `procedure.log`，不要写进 §8 的验证表格。

**一律使用 DrivingSDK 仓库自带的构建方式**，不自行搭建编译工程、不手工拼 `cmake`/`ccec`/`opc` 命令。详见 [verification-ladder.md](references/verification-ladder.md)。

先 `source <CANN>/set_env.sh`（确认 `ASCEND_OPP_PATH` 已设置），在仓库根目录执行：

```bash
# ---- 编译（Atlas A2 / A3）----
bash ci/build.sh --python=<ver>

# ---- 编译（Ascend 950）----
bash ci/build.sh --a5 --python=<ver>

# ---- 安装（两种架构相同；必须放在编译之后）----
pip3 install --force-reinstall --no-deps dist/mx_driving-*.whl
```

**编译始终是全量的**：仓库自带构建会编译全部算子（本机约 10–20 分钟），无法只编译单个算子。
时间预算按全量估计，不要按"只编译一个算子"来承诺。

要点：

- `--python` 必须与本机实际 python 版本一致（支持 3.7~3.12），否则脚本直接退出。
- `ci/build.sh` 开头会 `rm -rf mx_driving/packages`，属正常清理。
- 改了 `arch35` 下的 Ascend 950 代码时加 `--a5`；结论中必须写明所验证的架构。
- 判据：退出码为 0 且日志无 `error:`；产物为 `dist/mx_driving-*.whl`。
- 安装后建议确认装的是新包：`pip3 show mx_driving | grep -i version`。
- **改完代码必须重新编译并重新安装 whl**，否则 UT 仍跑旧二进制，验证无效。
- 安装模块名与仓库目录同名（都是 `mx_driving`），运行 UT 前先读上文「必须在 `tests/torch/` 下运行」。

## 阶段 5：测试与边界用例

"跑通"的完整定义（三者缺一不可）：

```text
1. 既有 UT 全部通过（无回归）
2. agent 自行分析出：在哪种 shape/输入下该算子会报错或结果不对
3. 针对该输入自建 UT case，并在该 case 上跑通精度与功能
```

具体要求：

1. 先跑既有 UT 确认无回归：`cd tests/torch && python test_<op>.py`，或用 [scripts/run_ut.py](scripts/run_ut.py) 自动提取失败用例。
2. **agent 必须自己找出问题输入**：回到全链路推导，判断哪个 shape/dtype/属性组合会触发缺陷（例如通道数非对齐、索引越界、尾块、`groups>1`、大空间维度导致 int32 溢出）。不能只满足于既有用例通过。
3. 在 `tests/torch/test_<op>.py` 中**新增 UT case**，覆盖上述输入，见 [ut-boundary-cases.md](references/ut-boundary-cases.md)。
4. 新 case 必须**真正跑通精度与功能**：与 CPU golden 对比通过，或对非法输入正确拒绝。
5. 记录实际命令、退出码、`Ran N tests`、`OK`/`FAILED`、失败用例名与原始报错。

### 必须在 `tests/torch/` 下运行，不能在仓库根目录运行

**这是本仓库的硬性要求，违反会得到与真实情况无关的假报错。**

`pip install` 安装的包名为 `mx_driving`，而仓库根目录下**也存在同名目录** `mx_driving/`。Python 会把当前工作目录放在 `sys.path` 最前，因此在仓库根目录执行时：

- 导入到的是**源树** `mx_driving/`，而不是 site-packages 中已安装的包；
- 源树的 `mx_driving/_C/` 只有 `__init__.pyi`（类型存根），**没有编译产物 `_C*.so`**；
- 于是 `from mx_driving._C import ...` 失败，报出误导性的错误：

```text
ImportError: cannot import name 'npu_sparse_conv3d' from 'mx_driving._C' (unknown location)
```

关键特征是后缀 **`(unknown location)`** —— 它表示模块没有真实文件位置，说明加载到的是源树占位目录，而不是安装好的扩展。**不要把这个报错当成算子缺陷或安装失败**，也不要去重新编译或重装。

正确做法：

```bash
cd tests/torch          # 必须先进入该目录
python test_<op>.py     # 或 python -m pytest test_<op>.py
```

判断当前是否踩坑：

```bash
python -c "import mx_driving; print(mx_driving.__file__)"
# 正确：/home/.../site-packages/mx_driving/__init__.py
# 错误：.../DrivingSDK_new0708/mx_driving/__init__.py   （指向仓库源树 => 必然报错）
```

| 情形 | 结果 |
| --- | --- |
| 在 `tests/torch/` 下运行 | 导入 site-packages 中已安装的包，UT 正常 |
| 在仓库根目录运行 | 被源树 `mx_driving/` 遮蔽，报 `(unknown location)` |
| 在任意其他目录运行 | 只要不在仓库根、且源树不在 `sys.path`，通常正常 |

[scripts/run_ut.py](scripts/run_ut.py) 已通过 `cwd=tests/torch` 规避该问题；只有手工执行时才容易踩到。若确实需要在其他目录运行，可从 `tests/torch` 启动，或临时把源树排除出 `sys.path`。

**能测与不能测的边界**（不可混淆）：

| 问题类别 | 能否靠新增 UT 验证 |
| --- | --- |
| 算术溢出、窄化、精度 | 能，且必须用新增 case 验证 |
| 契约 / 布局 / 前反向不一致 | 能 |
| 校验缺失、非法输入 | 能（断言正确拒绝） |
| **越界 / 过拷贝** | **基本不能**，mssanitizer 也不一定测得出来 → 按阶段 2 报告并等确认 |
| **同步 / 竞态** | **不能可靠验证** → 按阶段 2 报告并等确认 |

因此对越界与同步类问题：**不要声称"已通过 UT 验证"**，报告中应写明"该类问题无法由 UT 判定，已提交代码级分析与修改方案供人工评审"。

## 阶段 6：结构化问题文档与汇报

回填最终状态后，把完整文档写入 `{project}/.agent_ops_audit/latest/audit_<op>.md`（**原地覆盖阶段 2 的初稿，不要另建 `.final.md`**），包含总览表、六维覆盖表、问题明细表、边界用例表、改动规模表和验证记录表。必须区分：

- 已完成静态审查但未确认缺陷 ≠ 已证明正确；
- 编译通过 ≠ 功能正确；
- 既有 UT 通过 ≠ 新增边界用例通过；
- 越界/同步类问题未经人工确认前，不得标记为已修复。

生成方式：agent 直接改 `audit_<op>.md` 对应章节。**没有修改源码时，§8 必须写明"未执行编译与 UT"，
不得出现通过/失败结果**（否则会让人误以为 §5 的 diff 已经验证过）。

```bash
python .agent/skills/ascendc-operator-audit/scripts/check_report.py \
    --report .agent_ops_audit/latest/audit_<op>.md
```

### 向用户汇报

流程结束后给出简明汇报，至少包含：

| 项 | 内容 |
| --- | --- |
| 结论 | 确认问题数（按 P0~P3）、本次修复了几条、剩余几条待处理 |
| 改动 | 逐文件改动行数，标注哪些超过 20 行及是否已获确认 |
| **代码版本** | **改前 commit / 修复 commit（本地，未 push）**，便于回退与复核 |
| 验证 | 编译命令与结果、whl 安装结果、UT 用例数与 `OK`/`FAILED` |
| 新增用例 | 用例名、对应问题、输入构造、结果 |
| 未验证项 | 越界/同步类中无法由 UT 判定的部分，以及未执行的原因 |
| 产物路径 | `{project}/.agent_ops_audit/latest/` 下的报告与日志 |
| 待决策 | 仍需开发者确认或决定的事项 |

汇报必须如实区分"已验证"与"未验证"，不得用编译通过代替测试通过。

## 可选：Ascend KG API 核验

先判断目标算子是否有 arch35：有则目录内为 Ascend 950、目录外为 Atlas A2；无则为 Atlas A2 / Ascend 950 共用实现。再按目标文件的架构归属，针对 `DataCopy*`、`HardEvent`、`SetFlag/WaitFlag`、Loop Mode 等 API 的疑问调用环境中已安装的 `ascend-kg` skill。它是可选补充，不要求配置完整 SDK 或版本矩阵。

1. 固定精确 API、调用方向、数据类型及代码归属。对于 Atlas A2 / Ascend 950 共用实现，分别核实所涉及架构的语义，不能因无 arch35 就只按 Atlas A2 解释。
2. 按 ascend-kg 自身说明初始化和定向检索，优先使用 `ascend-doc`、`ascend-c-kernel` 或 `Official-skills` 中的官方资料。每个疑点最多一次 `/search` 和一次 `/source`，避免无关扩展。
3. 记录 `node_id`、`source_file`、`score`、适用架构和结论，区分规范、示例及已有实测资料。KG 用于确认 API 语义，缺陷仍需当前代码的容量、偏移或事件依赖证明。
4. 未安装 skill、缺少 Key、服务不可用或检索证据不足时，将受影响项标为 `无法核实` 并继续其他审查。资料与本地头文件或用户提供的结果冲突时记录差异，不强行下结论。

## 问题分级

| 级别 | 判据 | 处理要求 |
| --- | --- | --- |
| P0 | 内存破坏、崩溃、竞态、安全越界 | 必须修复；修复后必须有边界用例 |
| P1 | 支持输入下的错误结果、溢出、未初始化控制数据 | 必须修复；优先补用例 |
| P2 | 边界条件、校验缺失、构建或兼容风险 | 建议修复，可标注理由 |
| P3 | 不影响运行时的规范与可维护性问题 | 可选，不阻塞 |

分级不能代替证据。同一根因跨多层的记为一个问题，位置列主位置，其余归入影响范围。

## Git 与案例库维护

普通审查优先使用现有案例库。Git 用于只读查看本地改动、相关 commit 和 diff；缺少 Git 或本地历史时，说明历史证据缺口并继续源码审查。

仅在用户要求刷新历史、现有案例不足、需要对比引入/修复 commit，或引用案例需要重新核实时查询历史。范围包含目标 `kernels/<operator>`、关联 `mx_driving/ops`、`mx_driving/csrc` 和 host 文件；检查所有本地 refs 的完整 commit message 和 diff，不因日期或缺少 PR 号排除修复。

记录完整 hash、日期、主题、PR 标识（如有）、修改文件及 diff 级修复内容。只有 `git patch-id --stable` 一致或 diff 能证明逻辑等价时才合并 backport，保留每个原始 hash，注明 exact-patch 或 semantic 去重依据；不能仅凭标题合并。

```text
git log --all --format='%H%x09%ad%x09%s' --date=iso -- kernels/<operator>
git show --format=fuller --find-renames --find-copies <commit> -- kernels/<operator>
git show <commit> --format= --binary | git patch-id --stable
```

实际使用时替换占位路径和 commit。查询历史不自动授权写入案例库；仅用户要求维护案例库时更新 historical-fix-diffs.md，保留修复前后片段和去重依据。

## 输出要求

先给结论和按 P0 到 P3 排序的问题，再给六维覆盖表、处理状态和待核实项。每个问题保留一个主位置（仓库相对路径:行号），同一模式的其他位置归入影响范围，包含触发条件、最短证据、影响、修改方案和验证结果。

修改方案一律用带真实行号和必要上下文的 unified diff（`git diff` 形式）。无法可靠给出补丁时明确待确定之处，不编造可应用的代码。已应用的修复必须附对应的实际 diff 与验证命令输出。

**越界类与同步类问题的报告必须超出普通"修复建议"的粒度**：前者要给出代码段、越界量推导、成因、触发条件与完整 `git diff` 方案；后者要给出生产者/同步点/消费者三段代码、依赖链、适用架构与待确认点。两者都要明确标注"待开发者确认"，并在确认前不得改代码。

每个问题只展开相关的契约、golden、地址或事件证据，不重复填充无关项。历史关联和 KG 记录仅在使用时列出。没有确认缺陷时明确说明，并保留待核实事项；不得把静态审查写成测试通过。
