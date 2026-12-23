# Alpamayo2-Super for PyTorch

## 目录

- [简介](#简介)
- [准备训练环境](#准备训练环境)
- [准备模型权重和数据集](#准备模型权重和数据集)
- [快速开始](#快速开始)
- [性能优化](#性能优化)
- [变更说明](#变更说明)

## 简介

### 模型介绍

Alpamayo2-Super 是 NVIDIA 开源的 34B 多任务自动驾驶基础模型（Qwen3-VL 主干 + 扩散专家），
本目录提供其在 **Ascend NPU** 上的两阶段 SFT 适配补丁与启动脚本。

- 上游模型：[NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2)
- 上游配方：[NVlabs/alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes)
- 参考实现：https://github.com/NVlabs/alpamayo-recipes/tree/main/recipes/alpamayo2_sft

### 支持任务列表

| 模型 | 任务 | 是否支持 | Released |
|---|---|---|---|
| Alpamayo2-Super | Stage 1 VLM SFT | √ | N |
| Alpamayo2-Super | Stage 2 扩散专家 SFT | √ | N |

## 准备训练环境

### 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境，本仓已支持表1中软件版本。

**表 1** 昇腾软件版本支持表

| 软件类型| 首次支持版本 |
| :---: | :---: |
| TorchNPU | 26.3.0 |
| CANN | 9.2.0 |

### 安装模型环境

当前模型支持的 Pytorch 版本和已知三方库依赖如下表所示：
**表 2** 版本支持表

| 三方库  | 支持版本 |
| --------- | ---------- |
| Python  | 3.12     |
| PyTorch | 2.7.1    |
| transformers | 4.57.1    |
| DeepSpeed | 0.19.1   |

#### 0. 激活 CANN 环境

```bash
# 将路径替换为实际包含 set_env.sh 的 CANN Toolkit 安装目录。
export CANN_HOME=/path/to/ascend-toolkit
source "$CANN_HOME/set_env.sh"
```

#### 1. 创建 Conda 环境

```bash
conda create -n alpamayo2 python=3.12
conda activate alpamayo2
```

在这个环境中按上面的昇腾安装指南安装 PyTorch 2.7.1 和配套的 TorchNPU。

按本示例的昇腾环境安装 torchvision 0.23.0。若当前 Conda 环境尚未安装 torchvision，单独安装 CPU 版 wheel。这里使用 `--no-deps` 保留已安装的 PyTorch，后续步骤会安装其余运行依赖。

```bash
python -m pip install --no-deps torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cpu
```

在已激活的 Conda 环境中，从当前 DrivingSDK 仓库根目录编译并安装 `mx_driving`，详情见 [DrivingSDK 源码安装说明](../../docs/zh/installation/installation.md)

#### 2. 准备模型源码和安装依赖

继续在已激活的 `alpamayo2` Conda 环境中执行。将 `WORKSPACE` 和 `EXAMPLE` 改成实际路径。

```bash
export WORKSPACE=/path/to/workspace
EXAMPLE=/path/to/DrivingSDK/model_examples/Alpamayo2
RECIPES="$WORKSPACE/src/alpamayo-recipes"
MODEL_SRC="$WORKSPACE/src/alpamayo2"

mkdir -p "$WORKSPACE/src"
git clone https://github.com/NVlabs/alpamayo-recipes.git "$RECIPES"
git clone https://github.com/NVlabs/alpamayo2.git "$MODEL_SRC"
git -C "$RECIPES" checkout 9c56cbd15bbc6ad1e8e2225998c7d7b4d02d895c
git -C "$MODEL_SRC" checkout 59776920bbd981f2c989213bba5ee8594e71ed1d
```

下面先安装其余运行依赖，约束文件锁定当前环境已安装的 PyTorch 和 torchvision，便于 pip 在依赖不兼容时报错。

```bash
CONSTRAINTS="$WORKSPACE/alpamayo2-npu-constraints.txt"
python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' > "$CONSTRAINTS"

python -m pip install -c "$CONSTRAINTS" -r "$EXAMPLE/requirements.txt"

python -m pip install --no-deps \
  -e "$MODEL_SRC" -e "$RECIPES/src" -e "$RECIPES/recipes/alpamayo2_sft"
```

#### 3. 应用适配补丁

在同一个 Conda 环境里执行。DeepSpeed 补丁直接应用到该环境的安装目录。

```bash
# 模型与配置补丁以 Alpamayo Recipes 仓库根目录为起点。
git -C "$RECIPES" apply --check "$EXAMPLE/patches/alpamayo2_recipes.patch"
git -C "$RECIPES" apply "$EXAMPLE/patches/alpamayo2_recipes.patch"

# 使用启动训练的 Python 环境定位 DeepSpeed 安装目录。
SITE_PACKAGES=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("deepspeed").origin).parent.parent)')
(
  cd "$SITE_PACKAGES"
  git apply --check "$EXAMPLE/patches/thirdparty.patch"
  git apply "$EXAMPLE/patches/thirdparty.patch"
)
```

## 准备模型权重和数据集

### 获取预训练权重

在已激活的 Conda 环境中下载 NVIDIA 发布的完整模型快照，包括权重分片、配置、tokenizer 和 processor 文件。[Alpamayo2-Super 权重下载](https://huggingface.co/nvidia/Alpamayo2-Super/tree/main)

```bash
export MODEL_ID="$WORKSPACE/models/Alpamayo2-Super"
hf download nvidia/Alpamayo2-Super --local-dir "$MODEL_ID"
```

### 准备数据集

在 Hugging Face 登录并接受数据集许可，再在终端运行 `hf auth login`。使用已检出的 Alpamayo Recipes 自带下载脚本，选择编号 0 到 99 的 100 个分片，以及训练所需的七路相机、标定和自车运动数据。[PhysicalAI-Autonomous-Vehicles 数据集](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)

```bash
hf auth login
export PAI_DIR="$WORKSPACE/datasets/PhysicalAI-Autonomous-Vehicles"

python "$RECIPES/scripts/download_pai.py" \
  --chunk-ids 0-100 \
  --camera camera_cross_left_120fov camera_front_wide_120fov \
    camera_cross_right_120fov camera_rear_left_70fov camera_rear_tele_30fov \
    camera_rear_right_70fov camera_front_tele_30fov \
  --calibration camera_intrinsics sensor_extrinsics \
  --labels egomotion \
  --output-dir "$PAI_DIR"
```

分片范围右端不包含在内。`0-100` 下载编号 0 到 99。两个阶段默认使用 `TRAIN_CHUNKS=0-99` 训练（编号 0 到 98），使用 `VAL_CHUNKS=99-100` 验证（编号 99）。

下载完成后，`PAI_DIR` 指向下图的根目录。各数据子目录按分片编号存放文件，`*` 表示该类文件的实际扩展名。

```text
PhysicalAI-Autonomous-Vehicles/
├── features.csv
├── clip_index.parquet
├── metadata/
├── camera/
│   ├── camera_cross_left_120fov/
│   │   ├── camera_cross_left_120fov.chunk_0000.*
│   │   ├── ...
│   │   └── camera_cross_left_120fov.chunk_0099.*
│   ├── camera_front_wide_120fov/
│   ├── camera_cross_right_120fov/
│   ├── camera_rear_left_70fov/
│   ├── camera_rear_tele_30fov/
│   ├── camera_rear_right_70fov/
│   └── camera_front_tele_30fov/
├── calibration/
│   ├── camera_intrinsics/
│   └── sensor_extrinsics/
└── labels/
    └── egomotion/
```

## 快速开始

完成前面的准备并激活训练所需的 Python 环境后，可直接执行下方单机 8 卡的 Stage 1、Stage 2 训练命令。运行前请按实际安装位置核对脚本中的默认路径是否正确。

**若使用自定义安装的 Python，且其 `bin` 目录尚未加入 PATH，或需要切换 Python 环境时，先执行下面的配置；当前Conda环境可正常启动的用户直接跳过下列步骤。** 将 `/usr/local/python3.12/bin` 替换为实际 Python 环境的 `bin` 目录：

```bash
export PATH="/usr/local/python3.12/bin:$PATH"
command -v torchrun
```

确认 `command -v torchrun` 输出目标路径正确后，在同一终端执行下方的 Stage 1 和 Stage 2 训练命令。

Stage 1 和 Stage 2 默认关闭 checkpoint 保存（`SAVE_STRATEGY=no`）。启动时设置
`SAVE_STRATEGY=steps` 可开启保存，Stage 2 需通过 `STAGE1_CKPT` 指定已有的
Stage 1 checkpoint，因此下面命令中Stage 1 手动开启保存。

### 单机 8 卡训练精度

#### Stage 1 VLM 微调

```bash
STAGE1_OUT="$WORKSPACE/outputs/alpamayo2-stage1"
SAVE_STRATEGY=steps OUTPUT_DIR="$STAGE1_OUT" NPROC=8 MAX_STEPS=1500 GRAD_ACC=2 \
  bash "$EXAMPLE/run_stage1.sh"
```

#### Stage 2 扩散专家训练

```bash
STAGE1_CKPT="$STAGE1_OUT/checkpoint-1500" \
  NPROC=8 MAX_STEPS=1500 GRAD_ACC=2 bash "$EXAMPLE/run_stage2.sh"
```

精度对比时，按相同优化器步对齐训练日志中的 `loss`。比较不同平台的 Stage 2 时，使用同一份 Stage 1 checkpoint 和相同训练配置。

### 单机 8 卡训练性能

#### Stage 1 VLM 微调

```bash
STAGE1_OUT="$WORKSPACE/outputs/alpamayo2-stage1-perf"
SAVE_STRATEGY=steps OUTPUT_DIR="$STAGE1_OUT" NPROC=8 MAX_STEPS=500 GRAD_ACC=1 \
  bash "$EXAMPLE/run_stage1.sh"
```

#### Stage 2 扩散专家训练

```bash
STAGE1_CKPT="$STAGE1_OUT/checkpoint-500" \
  NPROC=8 MAX_STEPS=500 GRAD_ACC=1 bash "$EXAMPLE/run_stage2.sh"
```

`avg_sps` 表示每10个区间内的SPS吞吐，单位为样本/秒。

### 训练结果展示

**表 3** 训练结果展示表

* 性能结果-Stage1

| 芯片          | 卡数 | global batch size | max steps |  SPS    |
| --------------- | ------ | ------------------- | ----------- | -------- |
| Atlas 950 SuperPoD | 8p   | 8              | 500     | 1.102 |
| Atlas 800T A3 | 8p-16die   | 16              | 500     | 1.001 |

* 性能结果-Stage2

| 芯片          | 卡数 | global batch size | max steps |  SPS    |
| --------------- | ------ | ------------------- | ----------- | -------- |
| Atlas 950 SuperPoD | 8p   | 8              | 500     |   3.001 |
| Atlas 800T A3 | 8p-16die   | 16              | 500     | 2.965 |

* 精度结果-Stage1

| 芯片          | 卡数 | global batch size | max steps | Final loss |
| --------------- | ------ | ------------------- | ----------- | ------------ |
| 竞品A         | 8p   |   16             | 1500     | 1.625     |
| Atlas 950 SuperPoD | 8p   |   16            | 1500     | 1.622   |

* 精度结果-Stage2

| 芯片          | 卡数 | global batch size | max steps | Final loss |
| --------------- | ------ | ------------------- | ----------- | ------------ |
| 竞品A         | 8p   |  16              | 1500    |   0.447   |
| Atlas 950 SuperPoD | 8p   | 16             | 1500     |  0.434   |

## 性能优化

Stage 1 启用动态 padding、64 层 MLP `down_proj` 输出选择性缓存和 BF16 梯度预乘缩放；Stage 2 启用动态 padding。

上述优化已合入 `patches/alpamayo2_recipes.patch` 和 `patches/thirdparty.patch`。在准备源码一节指定的上游版本上执行以下命令；已完成“应用适配补丁”的环境无需重复执行。

```bash
# 应用模型、训练配置和性能优化补丁。
git -C "$RECIPES" apply --check "$EXAMPLE/patches/alpamayo2_recipes.patch"
git -C "$RECIPES" apply "$EXAMPLE/patches/alpamayo2_recipes.patch"

# 将 DeepSpeed 补丁应用到当前训练 Python 环境。
SITE_PACKAGES=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("deepspeed").origin).parent.parent)')
(
  cd "$SITE_PACKAGES"
  git apply --check "$EXAMPLE/patches/thirdparty.patch"
  git apply "$EXAMPLE/patches/thirdparty.patch"
)
```

应用补丁后，按[单机 8 卡训练性能](#单机-8-卡训练性能)中的命令启动，当前启动脚本默认开启上述优化。

### 优化后训练结果

* 性能结果-Stage1

| 芯片 | 卡数 | global batch size | max steps | SPS |
| --- | --- | --- | --- | --- |
| Atlas 950 SuperPoD | 8p | 8 | 500 | 1.406 |
| Atlas 800T A3 | 8p-16die | 16 | 500 | 1.524 |

* 性能结果-Stage2

| 芯片 | 卡数 | global batch size | max steps | SPS |
| --- | --- | --- | --- | --- |
| Atlas 950 SuperPoD | 8p | 8 | 500 | 3.381 |
| Atlas 800T A3 | 8p-16die | 16 | 500 | 3.186 |

SPS 取第 401～450 步的均值，精度验证无明显影响。

## 变更说明

2026.11.11： 首次发布

2026.12.02：增加上述性能优化，更新两阶段的训练性能结果，A5的 Stage1 提升27.5%，Stage2 提升12.7%
