# mx_driving PyPI 发布工具

## 一、脚本作用与参数

`release_wheels.py` 下载 wheel，可将 mx_driving 日构建包重打包为发布版本，并上传到 TestPyPI 或正式 PyPI。工具上传前运行 `twine check --strict`，上传后核验远端 SHA256。远端同名文件哈希一致时会跳过，不一致时会停止。

发布脚本需要 Python 3.11 或更高版本。以下命令从仓库根目录开始执行：

```bash
cd tools/wheel_release
python -m pip install -r requirements.txt
```

| 参数 | 用法 |
| --- | --- |
| `--url-file 文件` | 从 UTF-8 文本读取下载链接，每行一个；可重复传入。 |
| `--url URL` | 直接传入单个 HTTPS wheel 链接；可重复传入。 |
| `--version 版本` | 将 mx_driving 日构建包重打包为对应的 `post1` / `post2` 版本。省略时直接使用符合 PyPI 要求的 wheel。 |
| `--variant-url 变体 URL` | 路径无法识别变体时，显式指定 `torch21a2`、`torch271a2` 或 `torch271a5`，与 `--version` 一起使用。 |
| `--readme-dir 目录` | 从与 `--version` 匹配的 `pypi_release_<版本>` 目录读取各变体的 PyPI 说明。不能与下面两个文件参数同时使用。 |
| `--readme 文件` | 将 UTF-8 Markdown 写入重打包 wheel，作为 PyPI 项目说明；需要 `--version`。 |
| `--variant-readme 变体 文件` | 给指定变体覆盖通用 README；可重复传入，需要 `--version`。 |
| `--output-dir 目录` | 保存待上传的 wheel 和 `manifest.json`；默认 `dist/wheel-release`。 |
| `--dry-run` | 显式指定后只准备和校验产物，无需仓库或令牌。省略时，提供目标仓库及令牌后会执行上传。 |
| `--from-manifest 文件` | 核验并复用清单中的本地 wheel，无需重新下载；不能与下载参数一起使用。 |
| `--repository 目标` | `pypi-test`（也可写 `testpypi`）或 `pypi`；上传时必填。 |
| `--token-file 文件` / `--token-env 变量名` / `--token 令牌` | 三选一。建议用文件或环境变量；省略时读取 `TWINE_PASSWORD`。 |

使用 `--version` 时，工具沿用 `manylinux2014` 标签。请先确认源构建满足该平台的兼容要求；脚本不检测系统库 ABI。

## 二、发布示例：26.3.0

将 **26.3.0** 各构建变体的实际下载地址填入 `download_link.txt`（格式见附录）。请将 TestPyPI 和正式 PyPI 的令牌文件放在 Git 仓库之外，并在命令中指定实际路径。以下命令使用主目录中的 `pypi-test-token.txt` 和 `pypi-production-token.txt`。

PyPI 页面说明放在 `pypi_release_26.3.0/`，发布前按实际构建更新对应文件：

| 产品系列 | PyTorch | 说明文件 |
| --- | --- | --- |
| Atlas A2训练系列产品 | 2.1.0 | `README_torch_2.1.0_AtlasA2.md` |
| Atlas A2训练系列产品 | 2.7.1 | `README_torch_2.7.1_AtlasA2.md` |
| Ascend 950PR&950DT系列产品 | 2.7.1 | `README_torch_2.7.1_Ascend950.md` |

传入 `--readme-dir pypi_release_26.3.0` 后，脚本会为每个待发布变体读取对应的 UTF-8 Markdown，并写进 wheel 元数据。已有版本目录也可继续使用 `README_<变体>.md`。目录版本不匹配，或需要的 README 缺失、为空时，会在下载前停止。

### 分步骤上传

**1. 下载、重打包并校验。** 生成 `dist/26.3.0/manifest.json` 后，确认文件覆盖本次发布所需的构建变体、Python 版本和 CPU 架构。

```bash
python release_wheels.py --url-file download_link.txt --version 26.3.0 --readme-dir pypi_release_26.3.0 --output-dir dist/26.3.0 --dry-run
```

说明已随 wheel 写入，使用 `--from-manifest` 上传时无需再传 README。若同一输出目录已有不同内容的 wheel，请使用新的输出目录重新打包；已经发布的版本不能靠重传同名 wheel 更新说明。

**2. 上传 TestPyPI 并试装。**

```bash
python release_wheels.py --from-manifest dist/26.3.0/manifest.json --repository pypi-test --token-file "$HOME/pypi-test-token.txt"
```

看到工具输出 `远端 SHA256 已核验` 后，在已装好对应 PyTorch、torch-npu 和其他依赖的 Linux/NPU 环境中，按平台选择一条命令试装：

```bash
# Atlas A2训练系列产品 / PyTorch 2.1
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps mx-driving==26.3.0.post1

# Atlas A2训练系列产品 / PyTorch 2.7.1
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps mx-driving==26.3.0.post2

# Ascend 950PR&950DT系列产品 / PyTorch 2.7.1
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps mx-driving-a5==26.3.0.post2

python -c "import torch_npu; import mx_driving"
```

**3. 上传正式 PyPI。** TestPyPI 试装通过后，用同一份清单上传同一批 wheel：

```bash
python release_wheels.py --from-manifest dist/26.3.0/manifest.json --repository pypi --token-file "$HOME/pypi-production-token.txt"
```

看到 `远端 SHA256 已核验` 后，可打开输出中的项目链接查看发布结果。若上传中断，用同一份清单重试即可。

### 一步下载并上传

同时传入下载清单和 README 目录，省略 `--dry-run`，即可完成下载、写入说明、校验和上传。按目标选一条命令：

```bash
# 上传 TestPyPI
python release_wheels.py --url-file download_link.txt --version 26.3.0 --readme-dir pypi_release_26.3.0 --output-dir dist/26.3.0 --repository pypi-test --token-file "$HOME/pypi-test-token.txt"

# 直接上传正式 PyPI
python release_wheels.py --url-file download_link.txt --version 26.3.0 --readme-dir pypi_release_26.3.0 --output-dir dist/26.3.0 --repository pypi --token-file "$HOME/pypi-production-token.txt"
```

如果已经用第一条命令上传 TestPyPI 并试装通过，正式发布时请用上面的 `--from-manifest` 命令复用已验证的文件。

## 三、当前已发布版本

截至 2026-11-10，正式 PyPI 上最新的发布系列为 **26.2.0**。下表列出已发布的 26.x 系列；`26.3.0` 用于演示发布流程。

| 发布系列 | A2 / PyTorch 2.1 | A2 / PyTorch 2.7.1 | Ascend 950 / PyTorch 2.7.1 |
| --- | --- | --- | --- |
| **26.2.0** | [`26.2.0.post1`](https://pypi.org/project/mx-driving/26.2.0.post1/) | [`26.2.0.post2`](https://pypi.org/project/mx-driving/26.2.0.post2/) | [`26.2.0.post2`](https://pypi.org/project/mx-driving-a5/26.2.0.post2/) |
| 26.2.0rc1 | `26.2.0rc1.post1` | `26.2.0rc1.post2` | `26.2.0rc1.post2` |
| 26.1.0 | `26.1.0.post1` | `26.1.0.post2` | `26.1.0.post2` |
| 26.1.0rc1 | `26.1.0rc1.post1` | `26.1.0rc1.post2` | `26.1.0rc1.post2` |

完整记录见 PyPI 的 [`mx-driving` 发布历史](https://pypi.org/project/mx-driving/#history)和 [`mx-driving-a5` 发布历史](https://pypi.org/project/mx-driving-a5/#history)。

## 四、附录：`download_link.txt` 格式示例

将文件保存为 UTF-8。每行放一个完整的 HTTPS 下载链接，链接路径应以 `.whl` 文件名结尾。以下是路径格式示例，请用实际的构建产物链接替换，并为每个待发布的 Python 版本和 CPU 架构各写一行。

```text
Atlas A2训练系列产品：
# PyTorch 2.1.0
https://example.com/DrivingSDK/Daily/branch_v26.3.0/torch2.1.0/build-id/mx_driving-1.0.20261110-cp310-cp310-linux_aarch64.whl

# PyTorch 2.7.1
https://example.com/DrivingSDK/Daily/branch_v26.3.0/torch2.7.1/build-id/mx_driving-1.0.20261110-cp310-cp310-linux_aarch64.whl

Ascend 950PR&950DT系列产品：
# PyTorch 2.7.1
https://example.com/DrivingSDK/A5/Daily/branch_v26.3.0/torch2.7.1/build-id/mx_driving-1.0.20261110-cp310-cp310-linux_aarch64.whl
```

分组标题、空行和 `#` 注释仅用于阅读。指定 `--version` 时，工具根据链接路径中的 `torch2.1.0`、`torch2.7.1` 以及 `A5` 或 `950` 目录识别构建变体。
