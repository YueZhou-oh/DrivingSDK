# MTR for PyTorch

## 目录

- [MTR for PyTorch](#mtr-for-pytorch)
  - [目录](#目录)
- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
  - [代码实现](#代码实现)
- [MTR](#mtr)
  - [准备训练环境](#准备训练环境)
    - [安装昇腾环境](#安装昇腾环境)
    - [安装模型环境](#安装模型环境)
    - [模型数据准备](#模型数据准备)
  - [快速开始](#快速开始)
    - [训练任务](#训练任务)
    - [开始训练](#开始训练)
- [变更说明](#变更说明)
- [FAQ](#faq)

# 简介

## 模型介绍

MTR（Motion Transformer）是一种用于自动驾驶轨迹预测的神经网络架构，通过将运动预测建模为全局意图定位（global intention localization）与局部运动细化（local movement refinement）的联合优化，实现了更高精度与更快收敛。不同于基于稠密目标候选（goal candidates）的方法，MTR 采用一组可学习的运动查询对（motion query pairs）作为空间意图先验，每个查询对负责一种特定运动模式的轨迹预测与细化，从而稳定训练过程并提升多模态预测能力。MTR 在 Waymo Open Motion Dataset 的 marginal 与 joint motion prediction 挑战赛中均取得第一名，发表于 NeurIPS 2022（oral）。

## 支持任务列表

本仓已经支持以下模型任务类型

|   模型   | 任务列表 | 是否支持 |
| :------: | :------: | :------: |
|   MTR   |   训练   |    ✔     |

## 代码实现

- 参考实现：

```shell
url=https://github.com/sshaoshuai/MTR
commit_id=a5ba7bd
```

- 适配昇腾 AI 处理器的实现：

```shell
url=https://gitcode.com/Ascend/DrivingSDK.git
code_path=model_examples/MTR
```

# MTR

## 准备训练环境

### 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境，本仓已支持表1中软件版本。

**表 1** 昇腾软件版本支持表

|     软件类型      | 首次支持版本 |
| :---------------: | :------: |
|     TorchNPU      | 26.2.0 |
|       CANN        |  9.2.0   |
|     mindstudio-probe    |  26.2.0  |

### 安装模型环境

**表 2** 三方库版本支持表

|      三方库      | 支持版本 |
| :--------------: | :------: |
|     PyTorch      | 2.7.1+cpu |
|     torch_npu    | 26.2.0 |
|     Python       |  3.11    |

> 推荐使用 DrivingSDK 配套镜像部署环境（已预装 CANN 9.2.0 / torch_npu 26.2.0 / mx_driving / mindstudio-probe 等），镜像获取与容器创建参见 DrivingSDK《[部署 Driving SDK 环境](https://www.hiascend.com/developer/ascendhub/detail/696b50584fa04d4a8e99f7894f8eb176)》。按硬件型号选择配套镜像：
>
> | 硬件 | 配套镜像 |
> | :--: | :------ |
> | 昇腾 910C（Atlas A3 训练产品） | `26.2.0-9.2.0-torch_npu2.7.1.post11-a3-openeuler24.03-py3.11` |
> | 昇腾 950（Ascend 950PR & 950DT） | `26.2.0-9.2.0-torch_npu2.7.1.post11-950-openeuler24.03-py3.11` |
>
> 进入容器后执行 `conda activate torch2.7.1` 激活预装环境，可跳过下面第 0/1/5/6 步，仅做第 2/3 步。

0. 激活 CANN 环境

   ```shell
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   ```

1. 安装 PyTorch 框架和 TorchNPU 插件

    ```shell
    conda create -n MTR python=3.11
    conda activate MTR
    # 必须用 +cpu 构建，默认 CUDA 构建在纯 NPU 机器上 import 会预加载 CUDA 库失败
    pip install torch==2.7.1+cpu --no-deps --index-url https://download.pytorch.org/whl/cpu
    pip install torch_npu==2.7.1.post11 --no-deps
    # 补齐 torch 运行时依赖
    pip install typing_extensions sympy networkx jinja2 filelock fsspec
    ```

2. 拉取 MTR 模型源代码并打 NPU 适配补丁

    ```shell
    cd model_examples/MTR
    git clone https://github.com/sshaoshuai/MTR.git && cd MTR
    git checkout a5ba7bd
    git apply ../patch/mtr.patch
    cd ..
    ```

    > 补丁 `patch/mtr.patch` 基于上游纯净基线 `a5ba7bd` 生成，包含完整 NPU 适配：mx_driving NPU KNN 算子替换（去除 KNN 中 `.item()` host 同步循环）、`npu_scatter_add` 融合反向 scatter、`npu_fusion_attention` / `npu_fused_matmul` 算子替换、LayerNorm 切换、fused AdamW、HF32、以及按预测对象数分桶的负载均衡采样器 `BalancedDistributedSampler`。

3. 安装 MTR 运行依赖

    ```shell
    pip install -r requirements.txt --no-deps
    pip install numpy tensorboardX easydict pyyaml scikit-image tqdm
    ```

4. 安装 Driving SDK 加速库

   ```shell
   pip install mx-driving==26.2.0.post2   # Atlas A2 / A3 训练产品（昇腾 910B / 910C）
   # pip install mx-driving-a5==26.2.0.post2  # Ascend 950PR & 950DT
   ```

   > `mx-driving` 仅提供 `torch>=2.6.0,<2.9.0` 的预编译轮子（cp311），故本仓配套 PyTorch 2.7.1。其提供 `_C.knn` 等 NPU 算子。

5. 安装 mindstudio-probe（补丁引入的依赖）

   补丁在 `tools/train.py` 顶部 `from msprobe.pytorch import PrecisionDebugger, seed_all`（用于 `seed_all` 固定随机种子）。

   ```shell
   pip install mindstudio-probe==26.2.0
   ```

   > 注意：PyPI 上的 `msprobe`（0.1.4）是同名无关包，不要装它；本仓需要的是 Mind Studio 精度调试工具 `mindstudio-probe`。

### 模型数据准备

本模型使用 [Waymo Open Motion Dataset](https://waymo.com/open/data/motion/)（v1.2）作为训练与评估数据集。

方式一：下载数据并预处理

1. 进入 Waymo Open Dataset 官网，下载 Motion Prediction 数据集的 `training.tfrecord`（与可选的 `validation.tfrecord`）文件，放置或软链到任意路径下，目录结构如下：

   ```shell
     waymo_raw_data
       ├── training/
       │   ├── training.tfrecord-00000-of-01000
       │   └── ...
       └── validation/                # 仅评估时需要
           ├── validation.tfrecord-00000-of-01000
           └── ...
   ```

2. 执行数据预处理脚本，将 tfrecord 转为 MTR 所需的 pkl 格式。`raw_data_path` 为上述 waymo_raw_data 路径，`output_path` 即 yaml 中 `DATA_ROOT` 指向的目录（默认 `data/waymo`）：

   ```shell
   cd MTR
   python -m mtr.datasets.waymo.data_preprocess <raw_data_path> <output_path>
   ```

   预处理完成后，`output_path` 下将生成：

   ```shell
     data/waymo
       ├── processed_scenarios_training/
       │   └── sample_*.pkl
       ├── processed_scenarios_training_infos.pkl
       ├── processed_scenarios_validation/        # 仅评估时需要
       │   └── sample_*.pkl
       └── processed_scenarios_val_infos.pkl      # 仅评估时需要
   ```

   数据预处理总时长约 1～2 小时（取决于 CPU 核数，默认 16 workers）。

   > 注意：每个 `sample_<scenario_id>.pkl` 含全量场景数据，而 `*_infos.pkl` 仅存轻量摘要（`scenario_id` + `tracks_to_predict` 等），dataset loader 先用 infos 定位再从 per-scenario pkl 读全量。

方式二：使用已预处理数据

若已有预处理好的 `processed_scenarios_training/` 目录，但缺 `processed_scenarios_training_infos.pkl`，可从 per-scenario pkl 重建（无需 raw tfrecord）：

   ```shell
   # regen_infos.py 位于 model_examples/MTR/，从 per-scenario pkl 提取轻量 info 字段
   NWORKERS=32 python regen_infos.py <data_dir>/processed_scenarios_training <data_dir>/processed_scenarios_training_infos.pkl
   ```

随后将数据目录放置或软链到 yaml 中 `DATA_ROOT` 指向的路径（默认 `data/waymo`）。最简方式是在 `MTR/` 下建软链：

   ```shell
   cd MTR
   mkdir -p data
   ln -sfn /path/to/your/processed_data data/waymo
   # 确保 data/waymo 下有 processed_scenarios_training/、processed_scenarios_training_infos.pkl
   # 以及 model 所需的 cluster_64_center_dict.pkl（本仓 git 已跟踪，首次 clone 后在 data/waymo/ 下）
   ```

训练脚本通过 `--data_path` 参数经 `--set DATA_CONFIG.DATA_ROOT` 覆盖 yaml 默认值，也可不建软链直接传 `--data_path`。

> 本仓性能/精度脚本均加 `--not_eval_with_train` 跳过评估，故仅需 training 数据即可跑通；validation 数据仅在需要 Waymo 评估时才需准备（还需额外装 `waymo-open-dataset-tf-2-11-0`）。

## 快速开始

### 训练任务

本任务主要提供**单机**的**8卡**训练脚本。

### 开始训练

运行训练脚本前，先激活 conda 环境与 CANN 环境：

```shell
conda activate torch2.7.1            # 或自建的 MTR 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd model_examples/MTR
```

- 单机8卡性能

  ```shell
  # epoch = 1，开 FLOPs 计数，输出 step_wall / mfu / tflops / FPS
  bash script/train_performance.sh --data_path /path/to/data/waymo --batch_size 112
  ```

  > `--data_path` 缺省时使用 yaml 默认 `data/waymo`；`--batch_size` 缺省 112（14/卡 × 8）。

- 单机8卡精度

  ```shell
  # epoch = 30，仅训练（已加 --not_eval_with_train 跳过评估），输出训练 loss 曲线
  bash script/train.sh --data_path /path/to/data/waymo --batch_size 112 --epochs 30
  ```

  > 精度脚本带 `--not_eval_with_train` 跳过评估，输出首/末 step loss 看收敛趋势，不产出 minADE/minFDE（需 Waymo validation 数据，当前未补）。

> 两个脚本都 `source script/env_npu.sh` 设置 combo5 NPU 优化栈环境变量（CPU 绑核 / fused AdamW / HF32 / mx_driving NPU KNN / bmm 等），并加 `--not_eval_with_train` 跳过 Waymo 评估（评估需 validation 数据 + waymo_open_dataset 包）。训练日志在 `script/output/` 下。

## 精度对齐

**表 3** 8卡训练精度对齐（FP32，global batch size=112，14/卡×8）

| 训练 loss | 950DT | 竞品 |
| :-------: | :---: | :--: |
| 1 轮 epoch 后 final_loss | 183.37 | 182.95 |
| 2 轮 epoch 后 final_loss | 79.26 | 79.03 |

> 950DT 与竞品在 1 轮 / 2 轮 epoch 后的 final_loss 均基本一致（差距 < 0.5），训练收敛趋势对齐，验证 NPU 适配未引入精度偏差。

# 变更说明

2026.11.26：首次发布 MTR NPU 适配版本。

主要适配内容：

- mx_driving NPU KNN 算子替换纯 PyTorch KNN host 循环，去除 `.item()` 同步，单步 step_wall 下降约 2.2%。
- gather 反向走 fused `npu_scatter_add`，替代 Python 循环 scatter。
- forward 两个 reduce 转 Cube（bmm 路径），提升 Cube 算力利用率。
- `npu_fusion_attention` / `npu_fused_matmul` NPU 算子替换。
- LayerNorm、fused AdamW、HF32、CPU 绑核等优化栈。
- `BalancedDistributedSampler`：按预测对象数分桶轮转，缓解多卡场景复杂度不均导致的快慢卡问题。

# FAQ

**Q1：性能脚本的 `--data_path` 缺省行为是什么？**

A：缺省时使用 yaml 中 `DATA_ROOT: 'data/waymo'` 默认值。可通过 `--data_path /your/path` 覆盖，脚本内部经 `--set DATA_ROOT <path>` 传入。

**Q2：性能脚本与精度脚本的差异？**

A：两者共用 `env_npu.sh`（平台环境 + combo5 优化栈），均加 `--not_eval_with_train` 跳过 Waymo 评估。差异：性能脚本额外设 `MTR_PROFILE=0`、`MTR_COUNT_FLOPS=1`、`MTR_PEAK_TFLOPS=216` 开 FLOPs 计数，输出 step_wall/mfu/tflops/FPS；精度脚本设 `MTR_COUNT_FLOPS=0`（不开 FLOPs 计数），仅输出训练 loss 曲线。

**Q3：为何 MFU 偏低（~0.5%）？**

A：MTR 单步 host dispatch 间隙占比高（8869 个小算子逐个下发，NPU 等待 host launch），属 launch-bound 而非 compute-bound 模型，Cube 算力未被充分利用，这是当前架构特性，精度不受影响。另外 mfu 按脚本 `MTR_PEAK_TFLOPS=216`（Ascend950DT Cube fp32 峰值）作分母计算，昇腾 910C 与 950DT 算力档位不同，该 mfu 仅作同口径参考。

**Q4：为何精度脚本不输出 minADE/minFDE？**

A：精度脚本带 `--not_eval_with_train` 跳过 Waymo 评估。原因：Waymo validation 数据（`processed_scenarios_validation/` 的 sample 文件）当前未补齐，仅有 `val_infos.pkl` 索引而无对应 sample 数据，评估会因读不到 sample 文件而失败。故精度脚本改为仅验证训练可跑通 + loss 收敛（首 step → 末 step loss 下降）。补齐 validation 数据后去掉 `--not_eval_with_train` 即可产出 minADE/minFDE/mAP。

**Q5：`CPU_AFFINITY_CONF` 如何按 NPU 拓扑绑核？**

A：`env_npu.sh` 默认 `export CPU_AFFINITY_CONF=1`（粗粒度，两线程绑同一段 24 核），不感知 NPU 拓扑，8 卡全挤同一段核。要按 NPU NUMA 亲和分别绑核，可给每张卡单独指定核段，格式为 `CPU_AFFINITY_CONF=<档位>,npu0:<核段>,npu1:<核段>,...`：

```shell
export CPU_AFFINITY_CONF=1,npu0:192-215,npu1:216-239,npu2:0-23,npu3:24-47,npu4:48-71,npu5:72-95,npu6:240-263,npu7:264-287
```

> 上面的核段（192-215、216-239、…）需按本机 NUMA 拓扑自行修改。每张卡的 CANN runtime worker 线程（`acl_thread` 算子下发 / `release_thread` 资源回收）只在该卡对应的核段上运行，锁单 NUMA、避免跨片访存。档位仍为 0/1/2：=1 粗粒度（两线程共绑该核段），=2 细粒度（每线程独占该核段内单核）。
