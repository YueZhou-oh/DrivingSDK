# Spirit-v1.5 for PyTorch

## 目录

- [简介](#简介)
- [准备训练环境](#准备训练环境)
- [准备数据集](#准备数据集)
- [快速开始](#快速开始)
  - [推理](#推理)
- [变更说明](#变更说明)

## 简介

### 模型介绍

Spirit-v1.5 是 Spirit AI 开源的视觉-语言-动作（VLA）模型，采用 Qwen3-VL-4B-Instruct 视觉语言主干和基于流匹配的 DiT 动作头。本示例提供昇腾 NPU 上的单机 8 卡训练适配。

- 参考实现：[Spirit-AI-Team/spirit-v1.5](https://github.com/Spirit-AI-Team/spirit-v1.5)。
- 适配源码版本：`6d67377f16f67d6575447a1f29fdd83a2e0099d9`。

### 支持任务列表

| 模型 | 任务列表 | 是否支持 |
| :---: | :---: | :---: |
| Spirit-v1.5 | 单机 8 卡训练 | √ |

## 准备训练环境

### 安装昇腾环境

按设备型号安装配套的驱动、固件和 CANN，安装方式参见[软件安装指南](../../docs/zh/installation/installation.md)

**表 1**  昇腾软件版本支持表

|  软件类型  | 首次支持版本 |
| :--------: | :----------: |
|  TorchNPU  |    26.3.0    |
|    CANN    |    9.3.0     |

### 安装模型环境

当前模型支持的 PyTorch 版本和已知三方库依赖如下表所示。

**表 2**  版本支持表

|  三方库   | 支持版本 |
| :-------: | :------: |
|  Python   |   3.10   |
|  PyTorch  |  2.7.1   |

以下命令在同一 Bash 会话中依次执行。先创建 Python 环境并安装框架，按实际 CANN 安装位置调整环境脚本路径。

```bash
conda create -n spirit-npu python=3.10 -y
conda activate spirit-npu
source /usr/local/Ascend/ascend-toolkit/set_env.sh

python -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-npu==2.7.1.post10 --no-deps
```

请参照 [Driving SDK 仓库说明](https://gitcode.com/Ascend/DrivingSDK)编译并安装 Driving SDK。

安装后，在 DrivingSDK 仓库根目录执行以下命令，进入模型示例目录，安装[模型依赖](requirements.txt)，再获取上游源码并应用适配补丁。

```bash
cd model_examples/Spirit-v1.5
python -m pip install -r requirements.txt

git clone https://github.com/Spirit-AI-Team/spirit-v1.5.git
cd spirit-v1.5
git checkout 6d67377f16f67d6575447a1f29fdd83a2e0099d9
git apply --check ../spirit-v1.5.patch
git apply ../spirit-v1.5.patch
mkdir -p test
cp ../test/*.sh test/
```

## 准备数据集

### 获取预训练权重

下载 [Spirit-v1.5 基座权重](https://huggingface.co/Spirit-AI-robotics/Spirit-v1.5)和 [Qwen3-VL-4B-Instruct 主干](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。将下列目录替换为实际存储位置。

```bash
hf download Spirit-AI-robotics/Spirit-v1.5 --local-dir /path/to/Spirit-v1.5
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir /path/to/Qwen3-VL-4B-Instruct
```

`--model_path` 指向同时包含 `config.json` 和 `model.safetensors` 的基座目录。`--backbone_path` 指向包含主干权重、配置和处理器文件的完整目录，离线训练时用它覆盖基座配置中的 Hugging Face 模型 ID。

### 准备训练数据

下载 [RoboChallenge Table30 搬运任务数据集](https://huggingface.co/datasets/RoboChallenge/task_table30_move_objects_into_box)，并保留下载后的目录结构。

```bash
hf download RoboChallenge/task_table30_move_objects_into_box --repo-type dataset \
    --local-dir /path/to/task_table30_move_objects_into_box
```

`--dataset_path` 指向包含 `task_desc.json`、`meta/` 和 `data/` 的目录。每个 `data/episode_XXXXXX/` 下包含 `meta/episode_meta.json`、`states/states.jsonl` 和 `videos/`。训练脚本会在启动时计算状态和动作的归一化统计量。

## 快速开始

### 单机 8 卡训练

在已应用补丁的上游 `spirit-v1.5` 仓库根目录执行。先把路径变量设为本机的数据和权重目录。

```bash
DATASET=/path/to/task_table30_move_objects_into_box
MODEL=/path/to/Spirit-v1.5
BACKBONE=/path/to/Qwen3-VL-4B-Instruct

bash test/train_full_8p.sh \
    --dataset_path="$DATASET" --model_path="$MODEL" --backbone_path="$BACKBONE"
```

### 单机 8 卡训练性能测试

```bash
bash test/train_performance_8p.sh \
    --dataset_path="$DATASET" --model_path="$MODEL" --backbone_path="$BACKBONE"
```

两种脚本默认每卡 batch size 为 32，8 卡对应全局 batch size 256。完整训练默认运行 40000 步，性能测试默认运行 1000 步并用最后 300 步计算吞吐量。可用 `--batch_size`、`--max_train_steps` 和性能脚本的 `--perf_steps` 调整。训练日志和结果文件保存在 `test/output/` 下，模型产物默认保存在仓库根目录的 `output/`。

### 训练结果展示

| 平台 | 卡数 | 全局 batch size | 训练步数 | Loss | FPS（样本/秒） |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Atlas 800T A2 | 8 | 256 | 60 | 0.59 → 0.08 | 72.2 |
| 竞品A | 8 | 256 | \ | \ | 62.90 |
| Atlas 950 SuperPoD | 8 | 256 | \ | \ | 111.69 |
| Atlas 950 SuperPoD | 8 | 1024 | \ | \ | 125.51 |

Atlas 800T A2 结果为 BF16 短跑实测，FPS 取全局 batch size 除以最后 30 步的平均步时。

## 推理

推理适配在训练补丁之上以增量形式提供（transfer_to_npu 迁移、离线骨干构造、RoboChallenge 离线评测补丁），环境准备与补丁应用顺序请参考 [Spirit-v1.5 Ascend NPU 推理适配](./inference/README.md)。

## 变更说明

- 新增 Spirit-v1.5 的昇腾 NPU 训练示例，采用按 Transformer 块划分的 FSDP、BF16 参数和梯度归约、Qwen3-VL RMSNorm/RoPE 融合及 fused AdamW。
