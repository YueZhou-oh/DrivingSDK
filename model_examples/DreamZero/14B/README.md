# DreamZero 14B for PyTorch

## 目录

- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
- [准备训练环境](#准备训练环境)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
- [准备数据集](#准备数据集)
  - [获取预训练权重](#获取预训练权重)
  - [准备训练数据](#准备训练数据)
- [快速开始](#快速开始)
  - [单机8卡训练](#单机8卡训练)
  - [单机8卡训练精度测试](#单机8卡训练精度测试)
  - [单机8卡训练性能测试](#单机8卡训练性能测试)
  - [训练脚本默认训练参数](#训练脚本默认训练参数)
  - [训练结果展示](#训练结果展示)
- [变更说明](#变更说明)
- [FAQ](#faq)

## 简介

### 模型介绍

DreamZero是面向机器人控制的世界动作模型（World Action Model，WAM），联合预测未来视频和机器人动作。本示例基于Wan2.1-I2V-14B-480P，支持在昇腾NPU上使用DROID数据集进行BF16全参数微调，采用DeepSpeed ZeRO-3训练。

- 参考实现：[dreamzero0/dreamzero](https://github.com/dreamzero0/dreamzero)。
- 适配源码版本：`ab790c198fbce33503358efbbd4187ce9a89adf3`。

### 支持任务列表

| 模型 | 任务列表 | 是否支持 |
| :---: | :---: | :---: |
| DreamZero Wan2.1-I2V-14B-480P | DROID全参数微调 | √ |

## 准备训练环境

### 安装昇腾环境

请参考昇腾社区的[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)，安装配套的驱动、固件、CANN、PyTorch及TorchNPU。后续模型依赖安装使用此处已安装的TorchNPU。

| 软件类型 | 首次支持版本 |
| :---: | :---: |
| CANN | 9.3.0 |
| TorchNPU | 26.3.0 |

### 安装模型环境

使用Python 3.11环境，准备Conda、Git和C/C++编译工具。框架、构建工具和模型依赖及版本统一见[requirements.txt](requirements.txt)，TorchNPU使用前序步骤已安装的版本。以下命令在同一Bash会话中执行。

1. 获取DrivingSDK源码。

   ```bash
   git clone https://gitcode.com/Ascend/DrivingSDK.git
   cd DrivingSDK/model_examples/DreamZero/14B
   ```

2. 激活已安装配套PyTorch和TorchNPU的环境并加载CANN。

   按实际环境名替换`dreamzero`，按CANN安装路径设置`CANN_ENV_FILE`。

   ```bash
   conda activate dreamzero

   export CANN_ENV_FILE=/usr/local/Ascend/cann/set_env.sh
   source "$CANN_ENV_FILE"
   ```

3. 下载DreamZero模型源码并应用适配补丁。

   在`model_examples/DreamZero/14B`目录下执行：

   ```bash
   git clone https://github.com/dreamzero0/dreamzero.git dreamzero
   cd dreamzero
   git checkout ab790c198fbce33503358efbbd4187ce9a89adf3

   git apply --check ../dreamzero.patch
   git apply ../dreamzero.patch
   ```

4. 安装模型及依赖。

   在模型源码根目录执行：

   ```bash
   DS_BUILD_OPS=0 MAX_JOBS=8 python -m pip install -r ../requirements.txt
   ```

## 准备数据集

### 获取预训练权重

在模型源码根目录下载模型预训练权重：

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  --local-dir ./checkpoints/Wan2.1-I2V-14B-480P
hf download google/umt5-xxl \
  --local-dir ./checkpoints/umt5-xxl
```

DiT权重支持带索引的分片文件或单文件`diffusion_pytorch_model.safetensors`。请预留数据、权重和训练结果所需的磁盘空间。

### 准备训练数据

使用DROID LeRobot数据集，或参考模型源码中的`docs/DATASET_TO_GEAR_AND_TRAIN.md`准备自有数据：

```bash
hf download GEAR-Dreams/DreamZero-DROID-Data \
  --repo-type dataset --local-dir ./data/droid_lerobot
```

训练数据需包含Parquet轨迹、三视角视频、元数据和相对动作统计。准备后的主要目录如下：

```text
DrivingSDK/model_examples/DreamZero/14B/
├── README.md
├── dreamzero.patch
├── requirements.txt
├── scripts/
│   ├── validate_resources.py
│   ├── train.py
│   └── summarize_results.py
├── test/
│   └── train.sh
└── dreamzero/
    ├── scripts/train/droid_training_full_finetune.sh
    ├── checkpoints/
    │   ├── Wan2.1-I2V-14B-480P/
    │   │   ├── diffusion_pytorch_model.safetensors.index.json
    │   │   ├── diffusion_pytorch_model-*.safetensors
    │   │   ├── models_t5_umt5-xxl-enc-bf16.pth
    │   │   ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
    │   │   └── Wan2.1_VAE.pth
    │   └── umt5-xxl/
    │       ├── tokenizer_config.json
    │       └── tokenizer.json 或 spiece.model
    └── data/droid_lerobot/
        ├── data/chunk-000/episode_*.parquet
        ├── videos/chunk-000/<video_key>/episode_*.mp4
        └── meta/
            ├── info.json
            ├── episodes.jsonl
            ├── tasks.jsonl
            ├── modality.json
            ├── stats.json
            └── relative_stats_dreamzero.json
```

## 快速开始

以下命令在模型源码根目录执行。

### 单机8卡训练

```bash
conda activate dreamzero
source "$CANN_ENV_FILE"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

NUM_GPUS=8 \
DROID_DATA_ROOT=./data/droid_lerobot \
OUTPUT_DIR="./checkpoints/dreamzero_sft_zero3_$(date +%Y%m%d_%H%M%S)" \
bash scripts/train/droid_training_full_finetune.sh
```

### 单机8卡训练精度测试

```bash
bash ../test/train.sh --mode=full \
  --num_npus=8 --micro_batch_size=1 --global_batch_size=8 \
  --dataset_path=./data/droid_lerobot
```

### 单机8卡训练性能测试

```bash
bash ../test/train.sh --mode=perf \
  --num_npus=8 --micro_batch_size=2 --global_batch_size=16 \
  --max_steps=100 --warmup_steps=10 --perf_steps=90 \
  --dataset_path=./data/droid_lerobot
```

### 训练脚本默认训练参数

以下为`test/train.sh`使用全参数训练时的默认值。

| 参数 | 默认值 |
| :-- | :-- |
| 训练方式 / 精度 | 全参数微调 / BF16，关闭TF32 |
| DeepSpeed | ZeRO-3 |
| 节点数 / 每节点NPU数 | 1 / 8 |
| 每卡batch / 梯度累积步数 | 1 / 1 |
| 全局batch | 单机8卡时为8；指定后据此计算梯度累积步数 |
| 优化器步数 | 精度模式1,000；性能模式100 |
| 计时窗口 | 排除前10步，统计最后90步 |
| 学习率 / weight decay | `1e-5` / `1e-5` |
| 学习率预热比例 / 随机种子 | `0.05` / `42` |
| 帧数 / 视角数 / 图像尺寸 | 33 / 3 / 320 × 176 |
| `max_chunk_size` / `frame_seqlen` | 4 / 880 |
| DataLoader workers | 每个rank 1个，跨epoch复用 |
| 保存策略 | 保留Trainer状态、loss、计时和配置等测试结果 |

### 训练结果展示

|     芯片      | 卡数 | global batch size | max steps | Final loss | SPS |
| :-----------: | :--: | :---------------: | :--------------------: | :--------------------:  | :--------------------: |
|     竞品A     |  8p  |         8       | 1000 |  0.208 |  0.359 |
| Atlas 800T A3 |  8p-16die  |        16      | 1000 | - |  0.855 |
| Atlas 950 SuperPod |  8p  |        16      | 1000 | 0.204 |  0.874 |

> 竞品使用的是dreamzero原仓中的默认的zero2-cpuoffload配置，原仓无zero3配置

## 变更说明

- 2026-11-13：新增Dreamzero-14B适配说明。

## FAQ
