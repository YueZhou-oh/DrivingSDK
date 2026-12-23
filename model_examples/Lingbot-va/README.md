# LingBot-VA

## 目录

- [LingBot-VA](#lingbot-va)
  - [目录](#目录)
- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
  - [代码实现](#代码实现)
- [准备训练环境](#准备训练环境)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
- [准备模型权重与数据集](#准备模型权重与数据集)
  - [模型权重](#模型权重)
  - [数据集](#数据集)
- [快速开始](#快速开始)
  - [训练和推理](#训练和推理)
    - [执行任务](#执行任务)
    - [训练结果展示](#训练结果展示)
    - [推理结果展示](#推理结果展示)
- [变更说明](#变更说明)
- [FAQ](#faq)

# 简介

## 模型介绍

LingBot-VA 是面向机器人控制的视频-动作世界模型（Video-Action World Model）：以视觉观测、语言指令和机器人状态为输入，在同一条自回归扩散序列里同时预测未来视觉动态与动作序列，把"世界模型"和"动作策略"统一到一个模型中训练。原仓库提供预训练权重和基于RoboTwin和LIBERO-LONG的权重，并支持在RoboTwin-2.0和LIBERO数据集上做微调和推理。

## 支持任务列表

本仓已经支持以下模型任务类型。

| 模型 | 任务列表 | 是否支持 |
| :--: | :------: | :------: |
| LingBot-VA | 微调 | ✔ |
| LingBot-VA | 推理 | ✔ |

## 代码实现

- 参考实现：

```shell
url=https://github.com/Robbyant/lingbot-va
```

# 准备训练环境

## 安装昇腾环境

请参考昇腾社区《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境。

**表 1** 昇腾软件版本支持表

| 软件类型 | 首次支持版本 |
| :------: | :----------: |
| TorchNPU | 26.3.0 |
| CANN | 9.3.0 |

## 安装模型环境

当前模型支持的 PyTorch 版本和已知三方库依赖如下表所示。

**表 2**  版本支持表

|      三方库       |  支持版本  |
|:--------------:|:------:|
|    Python      | 3.10.22 |
|    PyTorch     |  2.9.0   |

- 激活 CANN 环境

```shell
source {cann_install_path}/ascend-toolkit/set_env.sh
```

- 创建conda环境

```shell
conda create --name lingbot_va python=3.10
conda activate lingbot_va
```

- 模型环境

```shell
# 拉取mx_driving
git clone https://gitcode.com/Ascend/DrivingSDK.git
# 拉取lingbot va
git clone https://github.com/Robbyant/lingbot-va.git
cd lingbot-va
git checkout 7c6ffa9
git apply --ignore-whitespace ../DrivingSDK/model_examples/Lingbot-va/lingbot_va.patch
cp -r ../DrivingSDK/model_examples/Lingbot-va/test .
```

- 安装依赖

```shell
# 基本环境依赖
cd {install_path}/DrivingSDK/model_examples/Lingbot-va/
pip install -r requirement_npu.txt

# 后训练依赖
pip install lerobot==0.3.3 scipy wandb --no-deps
pip install -r requirement_npu_posttrain.txt
# mx_driving安装 (device为950)
pip install mx-driving-a5
```

- 仿真环境搭建（可选）

提供了基于LIBERO-LONG的仿真环境搭建脚本。用户可以根据需要选择是否搭建仿真环境。

```shell
# conda环境搭建
conda create -n libero_lingbot --clone lingbot_va
conda activate libero_lingbot

# 安装依赖
pip install -r requirement_npu_libero_performance.txt
python -m pip install --no-deps 'lerobot==0.3.3'

# 安装Libero
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO/
pip install -e .
```

# 准备模型权重与数据集

## 模型权重

自行在HuggingFace下载权重。

| 模型 | 用途 | 链接 |
| :-- | :-- | :-- |
| lingbot-va-base | 预训练权重 | https://huggingface.co/robbyant/lingbot-va-base |
| lingbot-va-posttrain-robotwin | 基于RoboTwin的微调权重 | https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin |
| lingbot-va-posttrain-libero-long | 基于LIBERO-LONG的微调权重 | https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long |

权重路径配置

```shell
cd {install_path}/lingbot-va/wan_va/configs/va_libero_cfg.py
cd {install_path}/lingbot-va/wan_va/configs/va_robotwin_cfg.py
# 修改配置文件路径，后训练配置为base，推理根据环境自行选择替换成对应的权重
va_robotwin_cfg.wan22_pretrained_model_name_or_path = "{install_path}/weight/lingbot_va"
```

## 数据集

官方仓库提供了处理过的后训练数据集，自行在HuggingFace下载。

| 数据 | 用途 | 链接 |
| :-- | :-- | :-- |
| robotwin-clean-and-aug-lerobot | RoboTwin数据集 | https://huggingface.co/datasets/robbyant/robotwin-clean-and-aug-lerobot |
| libero-long-lerobot   | LIBERO-LONG数据集 | https://huggingface.co/datasets/robbyant/libero-long-lerobot |

数据路径配置

```shell
cd {install_path}/lingbot-va/wan_va/configs/va_libero_train_cfg.py
cd {install_path}/lingbot-va/wan_va/configs/va_robotwin_train_cfg.py
# 修改配置文件路径，根据需求自行选择数据集
va_robotwin_train_cfg.dataset_path = "{install_path}/dataset/lingbot_va"
```

# 快速开始

## 训练和推理

### 执行任务

在应用过 NPU 适配的模型根目录下执行以下命令。

- 8卡后训练

根据数据集自行选择

```shell
# RoboTwin
NGPU=8 CONFIG_NAME='robotwin_train' bash test/run_va_posttrain.sh

# LIBERO
NGPU=8 CONFIG_NAME='libero_train' bash test/run_va_posttrain.sh
```

- 本地推理

```shell
NGPU=1 CONFIG_NAME='robotwin_i2av' bash test/run_launch_va_server_sync.sh

# 打开图模式命令：
LINGBOT_GRAPH=1 NGPU=1 CONFIG_NAME=robotwin_i2av bash test/run_launch_va_server_sync.sh
```

- 仿真推理

以LIBERO-LONG为例。

```shell
# 在conda环境lingbot_va拉起服务端
conda activate lingbot_va
bash evaluation/libero/launch_server.sh

# 在conda环境libero_lingbot拉起客户端
conda activate libero_lingbot
bash evaluation/libero/npu_libero_client.sh
```

### 训练结果展示

|     芯片      | 卡数 | GBS | 吞吐量(token/s) | 性能(s/it) | latent_loss | action_loss |
| :-----------: | :--: | :----: | :---: | :-----: | :--: | :--: |
|     竞品 H    |  8p  | 80 |  32.16k |  12.47  | 0.0124 | 0.0814 |
| Atlas 950DT |  8p  | 80 |  49.28k |  8.08 | 0.0126 | 0.0813 |

训练结果基于LIBERO-LONG数据集；

性能数据为step50~step100的平均值；

loss结果为step5000时的loss值。

### 推理结果展示

|     芯片      | 卡数 | 数据 | E2E时间(s) | 生成时间(s) | 备注 |
| :-----------: | :--: | :----: | :---: | :-----: | :--: |
|     竞品 H    |  1p  | i2av |  110 |  34  | - |
| Atlas 950DT |  1p  | i2av |  60 |  24 | - |
| Atlas 950DT |  1p  | i2av |  55 |  20 | 打开图模式 |

推理结果基于本地单条i2av数据集。

# 变更说明

2026.12.02：新增 LingBot-VA NPU 适配说明。

# FAQ

Q1: mx_driving的fused_adamw未生效情况

A: 参考[软件安装指南](../../docs/zh/installation/installation.md)，通过源码编译安装。

Q2：跑仿真测试的时候。报错PermissionError: [Errno 13] Permission denied: '/tmp/robosuite.log'

A: 参考下面配置关闭写入/tmp/robosuite.log

```bash
macros="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/robosuite/macros.py"
sed -i -E 's/^FILE_LOGGING_LEVEL[[:space:]]*=.*/FILE_LOGGING_LEVEL = None/' "$macros"
grep -n '^FILE_LOGGING_LEVEL' "$macros"
```

Q3：仿真测试服务端和客户端长时间无法连接

A: 可能是代理配置问题。在客户端处配置成默认代理。

```bash
export no_proxy="0.0.0.0,127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"
```

Q4：仿真客户端报错FileNotFoundError: [Errno 2] No such file or directory: './LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.pruned_init'

A：配置文件路径被覆盖，重新生成一次即可。

```bash
cd /user/models/lingbot-va
export LIBERO_CONFIG_PATH="$(mktemp -d)"
```

Q5： Libero-long的后训练权重报错，找不到empty_emb.pt

A：官方没放，从RobotoTwin的权重中复制一份即可。
