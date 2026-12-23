# ReCogDrive for PyTorch

## 目录

- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
- [准备训练环境](#准备训练环境)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
    - [1. 获取 DrivingSDK 源码](#1-获取-drivingsdk-源码)
    - [2. 激活已有环境并安装模型依赖](#2-激活已有环境并安装模型依赖)
    - [3. 准备模型源码并应用适配补丁](#3-准备模型源码并应用适配补丁)
    - [4. 应用 DeepSpeed 依赖补丁](#4-应用-deepspeed-依赖补丁)
- [准备数据集](#准备数据集)
  - [获取预训练权重](#获取预训练权重)
  - [准备训练数据](#准备训练数据)
- [快速开始](#快速开始)
  - [单机8卡精度测试](#单机8卡精度测试)
  - [单机8卡训练性能测试](#单机8卡训练性能测试)
  - [训练脚本默认训练参数](#训练脚本默认训练参数)
  - [训练结果展示](#训练结果展示)
- [变更说明](#变更说明)
- [FAQ](#faq)

## 简介

### 模型介绍

ReCogDrive 是面向端到端自动驾驶的认知与规划框架。本示例以 InternVL3-8B 为基础模型，提供 Stage 1 驾驶图像问答的昇腾 NPU 训练适配，采用 BF16 全参数微调。

- 参考实现：[xiaomi-research/recogdrive](https://github.com/xiaomi-research/recogdrive)。
- 适配源码版本：`5831ee83c7a6a40bf6919715b96b0e9ba2b48335`。

### 支持任务列表

| 模型 | 任务列表 | 是否支持 |
| :---: | :---: | :---: |
| ReCogDrive | Stage 1 图像问答训练 | √ |

## 准备训练环境

### 安装昇腾环境

执行本文步骤前，应已按昇腾社区的[PyTorch 框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)完成与目标设备配套的驱动、固件和 CANN 安装，并在目标 Python 环境中通过 wheel 包安装好配套的 `torch` 和 `torch_npu`。

本次训练运行验证使用 Linux aarch64、8 × Ascend950DT（96 GiB/卡），软件版本如下。

| 软件类型 | 已验证版本 |
| :---: | :---: |
| CANN  | 9.3.0 |
| TorchNPU（`torch-npu`） | 26.3.0 |

### 安装模型环境

依赖版本如下，其他 Python 依赖见本目录的 [requirements.txt](requirements.txt)。

| 三方库 | 版本 |
| :---: | :---: |
| Python | 3.10（本次为 3.10.22） |
| PyTorch / torchvision | 2.11.0+cpu / 0.26.0+cpu |

准备 Conda、Git 和 C/C++ 编译工具。以下使用前序已安装 `torch` 和 `torch_npu` 的环境，环境名以 `recogdrive` 为例，按实际名称替换。安装和下载时需能访问 PyTorch 软件源、PyPI、GitHub、Hugging Face 及其文件存储地址。以下命令在同一 Bash 会话中依次执行。

#### 1. 获取 DrivingSDK 源码

```bash
git clone https://gitcode.com/Ascend/DrivingSDK.git
cd DrivingSDK/model_examples/ReCogDrive
```

#### 2. 激活已有环境并安装模型依赖

```bash
conda activate recogdrive

# 按实际 CANN 安装位置设置；此处为常见安装位置。
export CANN_ENV_FILE=/usr/local/Ascend/cann/set_env.sh
source "$CANN_ENV_FILE"

python -m pip install 'setuptools<81' wheel ninja packaging
python -m pip install torchvision==0.26.0+cpu --no-deps \
  --index-url https://download.pytorch.org/whl/cpu

# 读取并约束已安装的框架版本，避免安装模型依赖时替换现有框架包。
RECOGDRIVE_FRAMEWORK_CONSTRAINTS=$(mktemp)
python - <<'PY' > "$RECOGDRIVE_FRAMEWORK_CONSTRAINTS"
from importlib.metadata import version

for package in ("torch", "torchvision", "torch-npu"):
    print(f"{package}=={version(package)}")
PY
DS_BUILD_OPS=0 DS_ACCELERATOR=npu python -m pip install \
  -r requirements.txt --no-build-isolation \
  -c "$RECOGDRIVE_FRAMEWORK_CONSTRAINTS"
python -m pip install huggingface-hub==0.36.2 tensorboard==2.21.0 \
  -c "$RECOGDRIVE_FRAMEWORK_CONSTRAINTS"
rm -- "$RECOGDRIVE_FRAMEWORK_CONSTRAINTS"
```

#### 3. 准备模型源码并应用适配补丁

在 `model_examples/ReCogDrive` 目录下克隆上游模型仓库，切换到适配版本并应用补丁：

```bash
git clone https://github.com/xiaomi-research/recogdrive.git
cd recogdrive
git checkout 5831ee83c7a6a40bf6919715b96b0e9ba2b48335

git apply --check ../recogdrive.patch
git apply ../recogdrive.patch
cp ../test/train_8p.sh ./
```

#### 4. 应用 DeepSpeed 依赖补丁

DeepSpeed 0.16.8 的 ZeRO-1/2 梯度范数计算需要将 FP64 转换改为 FP32。当前环境的安装目录通过 Python 自动获取：

```bash
RECOGDRIVE_SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
git -C "$RECOGDRIVE_SITE_PACKAGES" apply --check < ../deepspeed.patch
git -C "$RECOGDRIVE_SITE_PACKAGES" apply < ../deepspeed.patch
```

两个补丁均只需应用一次。若检查失败，先确认源码版本、DeepSpeed 版本及补丁是否已应用；重新安装 DeepSpeed 后需重新应用其补丁。

## 准备数据集

### 获取预训练权重

在上游 `recogdrive` 源码根目录下载 [OpenGVLab/InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B)，使用固定版本：

```bash
hf download OpenGVLab/InternVL3-8B \
  --revision 853e3a797a661694b1b8ece0cb72dc2b23e3dac9 \
  --include '*.json' '*.py' '*.txt' '*.safetensors' '*.model' \
  --local-dir ./InternVL3-8B
```

模型目录需包含配置、tokenizer、`model.safetensors.index.json` 及其对应的 4 个权重分片，权重总计约 16 GB。另需为数据、下载缓存和训练 checkpoint 预留磁盘空间。

### 准备训练数据

以 CODA-LM 图像问答子集为例：

```bash
python ../scripts/prepare_coda.py --data_dir ./data/coda_lm
```

脚本下载 CODA-LM 图像分片和原始标注，匹配 [ReCogDrive_Pretraining](https://huggingface.co/datasets/owl10/ReCogDrive_Pretraining) 发布的 CODA-LM 问答，校验图像对应关系并生成训练数据。已验证输出为 641 张图像、1,279 条问答，可用于运行 Stage 1 示例；完整预训练需按上游要求准备完整语料。

准备后的主要目录如下：

```text
DrivingSDK/model_examples/ReCogDrive/
├── README.md
├── requirements.txt
├── recogdrive.patch
├── deepspeed.patch
├── scripts/
│   └── prepare_coda.py
├── test/
│   ├── train_8p.sh
└── recogdrive/
    ├── train_8p.sh
    ├── internvl_chat/
    │   └── zero_stage1_npu_config.json
    ├── InternVL3-8B/
    └── data/coda_lm/
        ├── images/
        ├── train.jsonl
        ├── meta.json
        └── manifest.json
```

`meta.json` 的 `root` 和 `annotation` 由脚本根据本次 `--data_dir` 自动生成，无需手工填写固定路径。移动数据目录后，在新位置重新执行数据准备命令，可复用已下载文件并更新路径。

## 快速开始

### 单机8卡精度测试

进入上述 `recogdrive` 源码根目录，激活环境并启动训练：

```bash
conda activate recogdrive
source "$CANN_ENV_FILE"

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash train_8p.sh \
  --num-npus 8 \
  --model-path ./InternVL3-8B \
  --meta-path ./data/coda_lm/meta.json
```

使用其他位置的权重或数据时，修改 `--model-path` 和 `--meta-path`；通过 `--output-dir` 设置输出目录。相对路径以执行命令时的上游源码根目录为基准。新开终端时，需重新设置 `CANN_ENV_FILE` 并加载 CANN 环境。

启动脚本调用 `torchrun`，启动 8 个 NPU 训练进程。训练使用离线模式，启动前需完成权重和数据下载。

### 单机8卡训练性能测试

在相同环境和源码目录执行：

```bash
bash train_8p.sh --performance-test \
  --batch-size 5 \
  --num-npus 8 --max-steps 100 \
  --model-path ./InternVL3-8B \
  --meta-path ./data/coda_lm/meta.json
```

`--performance-test` 开启性能测试模式，关闭周期 checkpoint 和最终模型保存，默认运行 100 步并关闭训练指标上报；可通过 `--max-steps` 和 `--report-to` 调整。脚本输出平均 loss、最后一次 loss，以及 Trainer 报告的 `train_samples_per_second`。这里的 FPS 为包含预热的训练全程平均吞吐率，单位为样本/秒。

### 训练脚本默认训练参数

| 参数 | 默认值 |
| :-- | :-- |
| 训练方式 | 视觉编码器、MLP 和语言模型全参数微调 |
| 精度 / 优化器 | BF16 / PyTorch AdamW |
| DeepSpeed | ZeRO-1，无 CPU / NVMe offload |
| 单卡 batch size / 梯度累计 | 1 / 1 |
| 全局 batch size | 8 × 1 × 1 = 8 |
| max_steps | 2000；性能入口默认 100 |
| Epoch | 3；仅在 `--max-steps -1` 时按 epoch 控制训练长度 |
| 学习率 / weight decay | `4e-5` / `0.05` |
| 调度器 / warmup ratio | cosine / `0.1` |
| 图像尺寸 / 最多动态图块数 | 448 / 16 |
| 最大序列长度 | 12,288 |
| Gradient checkpointing | 开启 |
| drop_path_rate / seed | `0` / `42` |
| DataLoader workers | 每个 rank 4 个，跨 epoch 复用 |
| 保存策略 | 每 200 步保存，最多保留 10 个 checkpoint；训练结束保存最终模型 |

### 训练结果展示

- 性能结果

|     芯片      | 卡数 | global batch size | FPS |
| :-----------: | :--: | :---------------: | :---------: |
|     竞品 A    |  8P  |         40       |  4.384  |
| Atlas 800T A3 |  8p  |         48       |  11.103 |
| Atlas 950 SuperPod |  8p  |      40     |  11.246  |

- 精度结果

|     芯片      | 卡数 | global batch size | max steps | Mean loss |
| :-----------: | :--: | :---------------: | :--------: | :--------: |
|    竞品 A     |  8P  |         8       |    1000    |   0.3971   |
|    Atlas 950 SuperPod   |  8p  |      8     |    1000    | 0.4079 |

## 变更说明

2026.11.06：新增Recogdrive NPU 适配说明

## FAQ
