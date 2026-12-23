# OpenWAM for PyTorch

## 目录

- [OpenWAM for PyTorch](#openwam-for-pytorch)
  - [目录](#目录)
- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
  - [代码实现](#代码实现)
- [准备训练环境](#准备训练环境)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
  - [模型准备](#模型准备)
  - [数据集下载](#数据集下载)
- [快速开始](#快速开始)
  - [训练](#训练)
  - [训练结果展示](#训练结果展示)
- [版本说明](#版本说明)
  - [变更](#变更)
  - [FAQ](#faq)

# 简介

## 模型介绍

OpenWAM 是一个开放、模块化的世界-动作模型（World-Action Model，WAM）训练栈，把世界模型与动作学习解耦成可组合的组件。本仓适配其训练链路：DualSystem / JointSelfAttn 架构 + Wan2.2-TI2V-5B 视频主干 + LIBERO 数据集。

## 支持任务列表

本仓已经支持以下模型任务类型。如下列表中Released为Y的表示已经过测试验证，N的表示开发自验通过。

|    模型     | 任务列表 |  数据集  | 是否支持 | Released |
| :---------: | :------: | :------: | :------: | :------: |
|   OpenWAM   |  SFT训练  |  LIBERO  |    ✔    |    N     |

## 代码实现

- 参考实现：

```shell
url=https://github.com/OpenWAM-Official/OpenWAM.git
commit_id=1e103e1c61905c230dab6b0f99980370cf2f9e3c
```

- 适配昇腾 AI 处理器的实现：

```shell
url=https://gitcode.com/Ascend/DrivingSDK.git
code_path=model_examples/OpenWAM
```

# 准备训练环境

## 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境，本仓已支持表1中软件版本。

**表 1**  昇腾软件版本支持表

|  软件类型  | 首次支持版本 |
| :--------: | :----------: |
|  TorchNPU  |    26.3.0    |
|    CANN    |    9.3.0     |

## 安装模型环境

当前模型支持的 PyTorch 版本和已知三方库依赖如下表所示。

**表 2**  版本支持表

|  三方库   | 支持版本 |
| :-------: | :------: |
|  Python   |   3.10   |
|  PyTorch  |  2.12.0   |

0. 激活 CANN 环境（例如：source /usr/local/Ascend/ascend-toolkit/set_env.sh）

1. 创建环境

    ```sh
    conda create -n openwam python=3.10 -y
    conda activate openwam
    ```

2. 准备模型源码，应用 Patch 并安装依赖

   参考原仓下载 Driving SDK 加速库：<https://gitcode.com/Ascend/DrivingSDK>

    ```sh
    git clone https://gitcode.com/Ascend/DrivingSDK.git
    cd ./DrivingSDK/model_examples/OpenWAM
    ```

   在 OpenWAM 目录下，克隆原始仓，切换至指定 commit 并应用 patch

    ```sh
    git clone https://github.com/OpenWAM-Official/OpenWAM
    cd OpenWAM
    git checkout 1e103e1c61905c230dab6b0f99980370cf2f9e3c
    cp ../OpenWAM.patch .
    git apply --check OpenWAM.patch
    git apply OpenWAM.patch
    pip install -U pip
    pip install -r ../requirements.txt
    pip install -e .
    ```

## 模型准备

Wan2.2-TI2V-5B 权重约 32 GB，默认放在 `assets/video_backbone_ckpt/Wan2.2-TI2V-5B`。

- 方式一：使用 hf download

    ```sh
    export HF_ENDPOINT=https://hf-mirror.com
    hf download Wan-AI/Wan2.2-TI2V-5B --local-dir ./assets/video_backbone_ckpt/Wan2.2-TI2V-5B
    ```

- 方式二：使用仓库自带下载脚本

    ```sh
    python scripts/download_assets/download_video_backbone.py --name Wan2.2-TI2V-5B --source huggingface --yes
    ```

下载完成后目录结构如下：

```text
Wan2.2-TI2V-5B/
├── diffusion_pytorch_model-0000{1,2,3}-of-00003.safetensors   # DiT 分片
├── diffusion_pytorch_model.safetensors.index.json
├── models_t5_umt5-xxl-enc-bf16.pth                            # 文本塔
├── Wan2.2_VAE.pth                                             # VAE
├── config.json
└── configuration.json
```

## 数据集下载

LIBERO 数据集（LeRobot v3.0 原生动作格式，约 1.9 GB），默认放在 `assets/benchmark_data/libero`。

- 方式一：使用 hf download

    ```sh
    export HF_ENDPOINT=https://hf-mirror.com
    hf download OpenWAM/LIBERO --repo-type dataset --local-dir ./assets/benchmark_data/libero
    ```

- 方式二：使用仓库自带下载脚本（同时生成归一化统计量）

    ```sh
    python scripts/download_assets/download_benchmark_data.py --name LIBERO --yes
    ```

数据集共 1693 个 episode、273465 个训练窗口，目录结构如下：

```text
libero/
├── data/                       # LeRobot v3.0 分片（parquet + 视频）
├── videos/
└── meta/
    ├── info.json
    ├── conversion.json
    ├── stats.json
    ├── tasks.parquet
    └── episodes/
```

# 快速开始

## 训练

以下命令在 `DrivingSDK/model_examples/OpenWAM` 目录下执行（上游仓克隆在其 `OpenWAM/` 子目录）。

- 单机8卡精度训练

  运行脚本支持命令行参数（支持默认值+关键字参数）
  - `--nproc_per_node`：每节点NPU卡数，默认值8；
  - `--batch-size`：每卡batch size大小，默认值16；
  - `--max-steps`：最大运行步数，默认值10685（5 个 epoch）；
  - `--dataset_path`：LIBERO 目录，默认 `assets/benchmark_data/libero`；
  - `--model_path`：Wan2.2-TI2V-5B 目录，默认 `assets/video_backbone_ckpt/Wan2.2-TI2V-5B`；

  快速开始（参数均为默认值）

  ```shell
  bash test/train_full.sh
  ```

  参数配置

  ```shell
  bash test/train_full.sh --nproc_per_node=8 --batch-size=16 --max-steps=10685
  ```

- 单机8卡性能训练

  参数与精度跑一致，另有 `--perf-steps`：取日志末 N 步算稳态均值，默认值40。

  快速开始（参数均为默认值）

  ```shell
  bash test/train_performance.sh
  ```

  参数配置

  ```shell
  bash test/train_performance.sh --nproc_per_node=8 --batch-size=16 --max-steps=100 --perf-steps=40
  ```

## 训练结果展示

**表 3**  训练结果展示表

|          芯片           | 卡数 |  batch size  | max steps | Final loss |  SPS  |
| :---------------------: | :--: | :----------: | :-------: | :--------: | :---: |
|     竞品A（H100）       |  8p  |      16      |   10685   |   0.1001   | 62.6 |
| Atlas 950 SuperPod |  8p  |      16      |   10685   |  0.098205  | 66.49 |
| Atlas 950 SuperPod |  8p  |      96      |     -     |     -      | 78.03 |

**表 4**  结果字段说明

|    字段     | 说明 |
| :---------: | :--- |
|    卡数     | 训练使用的昇腾芯片数量 |
| batch size  | 每次训练迭代每卡处理的样本总数（global batch = 卡数 × batch size） |
|    SPS      | Samples Per Second，global batch / 平均步时 |

# 版本说明

## 变更

2026.10.15：首次发布。

## FAQ

Q: `ImportError: libGL.so.1`？

A：`opencv-python` 的运行时依赖，装上对应的系统库即可：

```sh
# Debian / Ubuntu
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1

# openEuler / CentOS
yum install -y mesa-libGL libglvnd-glx libSM libXext libXrender
```
