# BEVDet4D

## 目录

- [BEVDet4D](#bevdet4d)
- [目录](#目录)
- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [代码实现](#代码实现)
- [环境准备](#环境准备)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
- [准备数据集](#准备数据集)
  - [获取训练数据集](#获取训练数据集)
  - [获取预训练权重](#获取预训练权重)
- [快速开始](#快速开始)
  - [模型训练](#模型训练)
  - [训练结果](#训练结果)
- [变更说明](#变更说明)
  - [FAQ](#faq)

## 简介

### 模型介绍

BEVDet4D 是一种将 BEVDet 从仅空间的 3D 扩展到时空 4D 工作空间的多相机三维目标检测范式。
它通过融合前后帧特征，以极小的计算成本获取时间线索，将速度预测任务简化为位置偏移预测，在 nuScenes 基准测试中取得了优异的成绩。

### 代码实现

- 参考实现：

  ```shell
  url=https://github.com/HuangJunJie2017/BEVDet.git
  commit_id=58c2587a8f89a1927926f0bdb6cde2917c91a9a5
  ```

- 适配昇腾 AI 处理器的实现：

  ```shell
  url=https://gitcode.com/Ascend/DrivingSDK.git
  code_path=model_examples/BEVDet4D
  ```

## 环境准备

### 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境。本仓已支持表1中软件版本。

  **表 1**  昇腾软件版本支持表

  |        软件类型        |   首次支持版本   |
  |:------------------:|:--------:|
  | TorchNPU | 26.0.0  |
  |       CANN         | 9.0.0  |

### 安装模型环境

 当前模型支持的 PyTorch 版本和已知三方库依赖如下表所示。

  **表 2**  版本支持表

  |      三方库       |  支持版本  |
  |:--------------:|:------:|
  |     Python     |  3.10  |
  |    PyTorch     |  2.1.0 |
  |    PyTorch     |  2.7.1 |
  |      mmcv      |  1.x   |
  |     mmdet      | 2.28.2 |
  | mmsegmentation | 0.30.0 |

a. 激活 CANN 环境

  ```shell
  source {cann_install_path}/ascend-toolkit/set_env.sh
  ```

b. 创建并激活独立 Conda 环境

  ```shell
  conda create --name bevdet4d python=3.10 -y
  conda activate bevdet4d
  ```

c. 安装依赖

  ```shell
  pip install mx-driving torch==2.7.1 torch_npu==2.7.1.post6
  ```

d. 准备模型环境

可以选择一键安装模型环境，也可以分步安装。

- 一键安装模型环境

  ```shell
  cd {install_path}/DrivingSDK/model_examples/BEVDet4D/
  bash install_BEVDet4D.sh
  ```

- 分步安装

  ```shell
  a. 根据torch版本安装依赖
  # PyTorch版本2.1：
  pip install -r requirements.txt
  # PyTorch版本2.7.1：
  pip install -r requirements_pytorch2.7.1.txt
  pip uninstall -y opencv-python
  pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86

  b. 安装mmcv
  cd {install_path}/DrivingSDK/model_examples/BEVDet4D/
  bash install_mmcv.sh

  c. 拉取模型代码
  BEVDET4D_SKIP_DEPENDENCIES=1 bash install_BEVDet4D.sh
  ```

## 准备数据集

### 获取训练数据集

用户自行获取*nuscenes*数据集，在源码目录创建软连接`data/nuscenes`指向解压后的nuscenes数据目录

运行数据预处理脚本生成BEVDet模型训练需要的pkl文件

  ```shell
  # 完整 nuScenes trainval
  python migrate_to_ascend/prepare_nuscenes.py --version=v1.0-trainval

  # nuScenes-mini 验证
  python migrate_to_ascend/prepare_nuscenes.py --version=v1.0-mini
  ```

  整理好的数据集目录如下:

```shell
BEVDet/data
    nuscenes
        lidarseg
        maps
        samples
        sweeps
        v1.0-trainval
        bevdetv3-nuscenes_dbinfos_train.pkl
        bevdetv3-nuscenes_infos_train.pkl
        bevdetv3-nuscenes_infos_val.pkl
```

### 获取预训练权重

联网情况下，预训练权重会自动下载。无网络的情况参见 [FAQ](#faq)

## 快速开始

### 模型训练

1. 进入 DrivingSDK 的 BEVDet4D 示例目录

   ```shell
   cd model_examples/BEVDet4D
   ```

2. 通过独立迁移入口训练

- 单机8卡性能

  ```shell
  bash migrate_to_ascend/train.sh --performance --num_npu=8
  bash migrate_to_ascend/train.sh --performance --num_npu=8 --fp16
  ```

- 单机8卡精度

  ```shell
  bash migrate_to_ascend/train.sh --num_npu=8 --validate
  bash migrate_to_ascend/train.sh --num_npu=8 --validate --fp16
  ```

### 训练结果

**表 3** 训练结果展示表

|      芯片       | 精度 | 卡数 | Global BS | Loss  | FPS | 平均step耗时 | Max epochs |
|:-------------:|:------:|:----:|:----:|:----:|:----:|:----------:|:----------:|
|      竞品A      |FP32 |8p | 64 |19.513 | 5.59  | 11.44秒 |   3    |
| Atlas 800T A2 |FP32 |8p | 64 | 19.402 | 7.04 | 9.09秒|     3    |
| Atlas 800T A2 |FP16 |8p | 64 | 19.371 | 8.82 | 7.26秒|     3    |

## 变更说明

- 2025.8.8：首次发布。
- 2026.5.28：更新适配torch2.7.1。
- 2026.10.8：新增 BEVDet4D 一键 Patcher 入口。

### FAQ

Q: 在无网络或设有防火墙的环境下如何下载预训练权重？

A: 无网络情况下，用户可以自行下载 *SwinTransformer* 预训练权重 [*swin_base_patch4_window12_384_22k.pth*](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384_22k.pth)。将下载好的权重拷贝至以下目录，其中 ${torch_hub} 替换为实际下载位置，默认为 ~/.cache/torch/hub <!-- markdownlint-disable-line MD013 -->

```shell
${torch_hub}/checkpoints/swin_base_patch4_window12_384_22k.pth
```
