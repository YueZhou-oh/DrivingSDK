# Cosmos3 for PyTorch

# 目录

- [Cosmos3 for PyTorch](#cosmos3-for-pytorch)
- [目录](#目录)
  - [简介](#简介)
    - [模型介绍](#模型介绍)
    - [支持任务列表](#支持任务列表)
  - [准备训练环境](#准备训练环境)
    - [安装昇腾环境](#安装昇腾环境)
    - [安装模型环境](#安装模型环境)
  - [准备数据集](#准备数据集)
    - [获取预训练权重](#获取预训练权重)
    - [准备数据集](#准备数据集-1)
  - [快速开始](#快速开始)
    - [Cosmos Nano](#cosmos-nano)
    - [Cosmos Edge](#cosmos-edge)
    - [Cosmos Super](#cosmos-super)
  - [训练结果展示](#训练结果展示)
  - [变更](#变更)
  - [FAQ](#faq)

## 简介

### 模型介绍

Cosmos 3 是 NVIDIA 于 2026 年 5 月发布的新一代全模态世界模型, 它首次将语言、图像、视频、音频和动作五种模态统一到一个框架内，既能理解也能生成。 模型采用 Mixture-of-Transformers（MoT） 架构， 在运行时，它提供两个接口：Reasoner（推理器） 用于世界理解、物理推理和任务规划；Generator（生成器） 用于世界模拟、视频生成和动作预测。

* 参考实现： https://github.com/NVIDIA/cosmos/tree/main

### 支持任务列表

本仓已经支持以下模型任务类型。如下列表中Released为Y的表示已经过测试验证，N的表示开发自验通过。

| 模型| 任务列表 | 是否支持 | Released |
| :---:| :---: | :---: | :---: |
|  Cosmos3-Nano generator| SFT训练 | √ | N |
|  Cosmos3-Nano reasoner| SFT训练 | √ | N |
|  Cosmos3-Edge reasoner| SFT训练 | √ | N |
|  Cosmos3-Edge generator| SFT训练 | √ | N |
|  Cosmos3-Super reasoner| SFT训练 | √ | N |
|  Cosmos3-Super generator| SFT训练 | √ | N |

## 准备训练环境

### 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://link.gitcode.com/?target=https%3A%2F%2Fwww.hiascend.com%2Fdocument%2Fdetail%2Fzh%2FModelZoo%2Fpytorchframework%2Fptes&from=https%3A%2F%2Fgitcode.com%2FAscend%2FDrivingSDK%2Fblob%2Fmaster%2Fmodel_examples%2FGR00T-N1.6%2FREADME.md&lang=zh&theme=white)》文档搭建昇腾环境，本仓已支持表1中软件版本。

**表 1** 昇腾软件版本支持表

| 软件类型| 首次支持版本 |
| :---: | :---: |
| TorchNPU | 26.2.0 |
| CANN | 9.2.0 |
| Triton | 26.2.0 |

### 安装模型环境

当前模型支持的 Pytorch 版本和已知三方库依赖如下表所示：
**表 2** 版本支持表

| 三方库  | 支持版本 |
| --------- | ---------- |
| Python  | 3.12     |
| PyTorch | 2.11   |

0. 激活 CANN 环境
1. 创建环境
   创建conda环境

    ```sh
    conda create -n cosmos3 python=3.12
    conda activate cosmos3
    bash setup.sh
    ```

    参考原仓编译安装 Driving SDK 加速库：[https://gitcode.com/Ascend/DrivingSDK](https://gitcode.com/Ascend/DrivingSDK)

2. 准备模型源码，安装Cosmos3

    在 Cosmos3根目录下，克隆原始仓，替换其中部分代码并安装

    ```sh
    git clone https://github.com/NVIDIA/cosmos-framework.git packages/cosmos3
    cd packages/cosmos3
    git checkout 245d2b934c1a0a164d55193b90f724cc99760473
    cp -f ../../cosmos3.patch ./
    git apply cosmos3.patch
    pip install -e .
    cp -f ../../test/train* ./
    ```

3. 安装ffmpeg

    - 推荐基于conda安装

    ```sh
    # 安装ffmpeg
    conda install -c conda-forge ffmpeg=4.4.2
    export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH
    ```

    - 若采用源码安装，则步骤如下

    ```sh
    # 下载源码
    wget https://ffmpeg.org/releases/ffmpeg-4.4.2.tar.bz2
    tar -xvf ffmpeg-4.4.2.tar.bz2
    cd ffmpeg-4.4.2
    # 执行此步时环境中可能需要手动下载部分依赖包
    ./configure --prefix=/usr/local/ffmpeg --disable-doc --disable-openssl --enable-avresample --enable-demuxer=dash --enable-hardcoded-tables --enable-libfreetype --enable-libfontconfig --enable-libopenh264 --enable-gnutls --enable-libmp3lame --enable-libvpx --enable-pthreads --enable-gpl --enable-libx264 --enable-libx265 --enable-libaom --enable-libsvtav1 --enable-libxml2 --enable-pic --enable-shared --disable-static --enable-version3 --enable-zlib
    make -j 64
    make install
    cd ..

    # 编辑全局配置文件
    vim /etc/profile.d/ffmpeg.sh

    # 添加以下内容
    export PATH="/usr/local/ffmpeg/bin:$PATH"
    export LD_LIBRARY_PATH="/usr/local/ffmpeg/lib:$LD_LIBRARY_PATH"

    # 使配置立即生效
    source /etc/profile
    # 运行命令后应正常输出相关配置等信息
    ffmpeg
    ```

4. 安装torchcodec

    - 推荐基于conda安装

    ```sh
    # 安装pybind11
    conda install -c conda-forge pybind11
    # 源码安装torchcodec
    git clone https://github.com/meta-pytorch/torchcodec.git
    cd torchcodec
    git checkout v0.10.0
    pip install -e . --no-build-isolation
    cd ..
    ```

    - 若采用源码安装，则步骤如下

    ```sh
    # 源码安装pybind11
    git clone https://github.com/pybind/pybind11.git
    cd pybind11
    mkdir build && cd build
    cmake .. -DPYBIND11_TEST=OFF -DCMAKE_INSTALL_PREFIX=/usr/local
    make -j$(nproc)
    make install
    cd ..
    # 源码安装torchcodec
    git clone https://github.com/meta-pytorch/torchcodec.git
    cd torchcodec
    git checkout v0.10.0
    pip install -e . --no-build-isolation
    cd ..
    ```

## 准备数据集

### 获取预训练权重

下载模型权重Qwen3-VL-8B-Instruct —— Cosmos3 Nano所需权重

```sh
pip install huggingface-hub
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir $PRETRAINED_MODEL_PATH
```

下载模型权重Nemotron-2B-Dense-VL —— Cosmos3 Edge所需权重

```sh
pip install huggingface-hub
hf download nvidia/Cosmos3-Edge --local-dir $PRETRAINED_MODEL_PATH
```

下载模型权重Qwen3-VL-32B-Instruct —— Cosmos3 Super所需权重

```sh
pip install huggingface-hub
hf download Qwen/Qwen3-VL-32B-Instruct --local-dir $PRETRAINED_MODEL_PATH
```

下载模型权重Wan2.2_VAE —— Generator所需权重。`VAE_DIR` 为下载目录，训练时使用的 `VAE_PATH` 需指向具体的权重文件。

```sh
export VAE_DIR=/your/path/Wan2.2-TI2V-5B
export VAE_PATH="$VAE_DIR/Wan2.2_VAE.pth"
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir "$VAE_DIR"
```

### 准备数据集

* BridgeData2-Subset-Synthetic-Captions数据集下载 —— Cosmos3 generator数据集。`DATASET_DIR` 为数据根目录，下载后训练元数据应位于 `$DATASET_DIR/BridgeData2-Subset-Synthetic-Captions/sft_dataset_bridge/train/video_dataset_file.jsonl`。

  ```sh
  pip install uv
  uvx hf@latest download --repo-type dataset nvidia/BridgeData2-Subset-Synthetic-Captions \
      --revision 40d018ac1c1a2a4b9734f17fdb21f3d933c49a01 --local-dir "$DATASET_DIR/BridgeData2-Subset-Synthetic-Captions"
  ```

* VideoPhy-2数据集下载以及预处理 —— Cosmos3 reasoner数据集

  ```sh
  cd packages/cosmos3
  python -m cosmos_framework.scripts.reasoner.prepare_videophy2_from_hf --out_root "$VIDEOPHYSICS_ROOT" --split both
  ```

## 快速开始

进入到 Cosmos3 原始仓目录下（`/packages/cosmos3`），执行以下指令。精度测试通过 `--log-ce-avg-loss true` 开启各 rank 及全局平均 CE loss 日志，性能测试默认关闭该日志。

### Cosmos Nano

* 单机8卡generator训练-精度

```sh
bash train_generator.sh --node 8 --tier nano --vae_path $VAE_PATH --dataset_path $DATASET_DIR --pretrained_model_path $PRETRAINED_MODEL_PATH --log-ce-avg-loss true
```

* 单机8卡generator训练-性能

```sh
bash train_generator.sh --node 8 --tier nano --vae_path $VAE_PATH --dataset_path $DATASET_DIR --pretrained_model_path $PRETRAINED_MODEL_PATH --max_iter 50
```

* 单机8卡reasoner训练-精度

```sh
bash train_reasoner.sh --node 8 --tier nano --videophysics_root $VIDEOPHYSICS_ROOT --pretrained_model_path $PRETRAINED_MODEL_PATH --max_iter 500 --grad_accum 1 --log-ce-avg-loss true
```

* 单机8卡reasoner训练-性能

```sh
bash train_reasoner.sh --node 8 --tier nano --videophysics_root $VIDEOPHYSICS_ROOT --pretrained_model_path $PRETRAINED_MODEL_PATH --recompute off
```

### Cosmos Edge

* 单机8卡generator训练-精度

```sh
bash train_generator.sh --node 8 --tier edge --vae_path $VAE_PATH --dataset_path $DATASET_DIR --pretrained_model_path $PRETRAINED_MODEL_PATH --log-ce-avg-loss true
```

* 单机8卡generator训练-性能

```sh
bash train_generator.sh --node 8 --tier edge --vae_path $VAE_PATH --dataset_path $DATASET_DIR --pretrained_model_path $PRETRAINED_MODEL_PATH --max_iter 50
```

* 单机8卡reasoner训练-精度

```sh
bash train_reasoner.sh --node 8 --tier edge --videophysics_root $VIDEOPHYSICS_ROOT --pretrained_model_path $PRETRAINED_MODEL_PATH --max_iter 500 --log-ce-avg-loss true
```

* 单机8卡reasoner训练-性能

```sh
bash train_reasoner.sh --node 8 --tier edge --videophysics_root $VIDEOPHYSICS_ROOT --pretrained_model_path $PRETRAINED_MODEL_PATH --recompute off
```

### Cosmos Super

* 单机8卡generator训练-精度

```sh
bash train_generator.sh --node 8 --tier super --vae_path $VAE_PATH --dataset_path $DATASET_DIR --pretrained_model_path $PRETRAINED_MODEL_PATH --log-ce-avg-loss true
```

* 单机8卡generator训练-性能

```sh
bash train_generator.sh --node 8 --tier super --vae_path $VAE_PATH --dataset_path $DATASET_DIR --pretrained_model_path $PRETRAINED_MODEL_PATH --max_iter 50 --cp 1
```

* 单机8卡reasoner训练-精度

```sh
bash train_reasoner.sh --node 8 --tier super --videophysics_root $VIDEOPHYSICS_ROOT --pretrained_model_path $PRETRAINED_MODEL_PATH --max_iter 500 --freeze-tail true --grad_accum 1 --log-ce-avg-loss true
```

* 单机8卡reasoner训练-性能

```sh
bash train_reasoner.sh --node 8 --tier super --videophysics_root $VIDEOPHYSICS_ROOT --pretrained_model_path $PRETRAINED_MODEL_PATH
```

## 训练结果展示

**表 3** 训练结果展示表

* Cosmos3-Nano Reasoner

| 芯片          | 卡数 | max steps | Final loss | Iteration time(s)    | Tokens per second    |
| --------------- | ------  | ----------- | ------------ | -------- | -------- |
| 竞品A         | 8p   |  500     | 1.7041    | 26.69 | 38.73 K|
| Atlas 800T A3 | 8p-16die   |  500     | -     | 25.15 | 81.43 K|
| Atlas 950 SuperPod | 8p   |  500     | 1.6761    | **10.08** | **101.6 K** |

* Cosmos3-Nano Generator

| 芯片          | 卡数 | max steps | Final loss | Iteration time(s)    | Tokens per second   |
| --------------- | ------  | ----------- | ------------ | -------- | -------- |
| 竞品A         | 8p   |  500     |  0.8604   | 36.32 |19.85 K|
| Atlas 800T A3 | 8p-16die   |  500     | -     | 33.81 |42.64 K|
| Atlas 950 SuperPod | 8p   |  500     |   0.8593  | **11.35** | **63.5 K** |

* Cosmos3-Edge Reasoner

| 芯片          | 卡数 | max steps | Final loss | Iteration time(s)    | Tokens per second    |
| --------------- | ------  | ----------- | ------------ | -------- | -------- |
| 竞品A         | 8p   |  500     | 0.0009    | 22.7 |45.1 K|
| Atlas 800T A3 | 8p-16die   |  500     | -     | 18.6 |110.2 K|
| Atlas 950 SuperPod | 8p   |  500     | 0.0003    | **6.30** | **162.5 K** |

* Cosmos3-Edge Generator

| 芯片          | 卡数 | max steps | Final loss | Iteration time(s)    | Tokens per second   |
| --------------- | ------  | ----------- | ------------ | -------- | -------- |
| 竞品A         | 8p   |  500     |  0.5783   | 20.4 |35.4 K|
| Atlas 800T A3 | 8p-16die   |  500     | -     | 21.4 |67.2 K|
| Atlas 950 SuperPod | 8p   |  500     |   0.5719  | **3.0** | **240.3 K** |

* Cosmos3-Super Reasoner

| 芯片          | 卡数 | max steps | Final loss | Iteration time(s)    | Tokens per second    |
| --------------- | ------  | ----------- | ------------ | -------- | -------- |
| 竞品A         | 8p   |  500     | 1.0110    | - |-|
| Atlas 800T A3 | 8p-16die   |  500     | -     | 83.6 |24.5 K|
| Atlas 950 SuperPod | 8p   |  500     | 1.0121    | 45.6 |22.4 K|

* Cosmos3-Super Generator

| 芯片          | 卡数 | max steps | Final loss | Iteration time(s)    | Tokens per second   |
| --------------- | ------  | ----------- | ------------ | -------- | -------- |
| 竞品A         | 8p   |  500     |  0.9586   | 56.5 |6.38 K|
| Atlas 800T A3 | 8p-16die   |  500     | -     | 47.7 |15.1 K|
| Atlas 950 SuperPod | 8p   |  500     |   0.9655  | **40.4** | **17.8 K** |

## 变更

2026.12.4: 性能优化（VAE latent 在线缓存、冻结塔 dgrad 切断、融合 RMSNorm+RoPE、SwiGLU 融合），刷新性能数据。

2026.11.6: 训练脚本扩展至 edge、super 模型。

2026.9.1: 首次发布，Cosmos3-Nano NPU 适配。

## FAQ

* Atlas 950 SuperPod上reasoner nano进行训练时，支持关闭重计算，在Atlas 800T A3上关闭重计算可能会OOM，需要开启重计算;
* Atlas 950 SuperPod上generator super进行训练时，在默认lora模式的情况下，支持开启CP=1，在Atlas 800T A3上开启会OOM；
* 当前reasoner super训练时，不冻结部分参数，在竞品A 8卡80G显存的情况下，会OOM，因此在精度测试时考虑冻结部分参数；
* 如果异步保存检查点时报 `Too many open files`，请在 `packages/cosmos3` 目录下执行 `ulimit -n 1048576` 提高文件句柄限制，然后重新运行训练命令；
