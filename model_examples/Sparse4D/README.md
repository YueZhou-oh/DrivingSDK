# Sparse4D

# 目录

- [Sparse4D](#sparse4d)
- [目录](#目录)
- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [代码实现](#代码实现)
- [准备训练环境](#准备训练环境)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
- [准备数据集](#准备数据集)
  - [获取训练数据](#获取训练数据)
  - [获取预训练权重](#获取预训练权重)
  - [使用高性能内存库（可选）](#使用高性能内存库可选)
- [快速开始](#快速开始)
  - [训练模型](#训练模型)
  - [训练结果](#训练结果)
- [版本说明](#版本说明)
  - [变更](#变更)
  - [FAQ](#faq)

# 简介

## 模型介绍

近年来，基于鸟瞰图的方法在多视角三维检测任务中取得了很大进展。与基于BEV的方法相比，稀疏方法在性能上有所落后，但仍有许多不可忽视的优点。为了进一步推动稀疏3D检测，地平线提出一种名为Sparse4D的新方法，该方法通过稀疏采样和融合时空特征对锚框进行迭代细化。

- 稀疏四维采样:对于每个3D锚点，作者分配多个四维关键点，然后将其投影到多视图/尺度/时间戳图像特征上，以采样相应的特征;
- 层次特征融合:对不同视角/尺度、不同时间戳、不同关键点的采样特征进行层次融合，生成高质量的实例特征。

这样，Sparse4D可以高效有效地实现3D检测，而不依赖于密集的视图变换和全局关注，并且对边缘设备的部署更加友好。

## 代码实现

- 参考实现：

  ```shell
  url=https://github.com/HorizonRobotics/Sparse4D
  commit_id=c41df4bbf7bc82490f11ff55173abfcb3fb91425
  ```

- 适配昇腾AI处理器的实现：

  ```shell
  url=https://gitcode.com/Ascend/DrivingSDK.git
  code_path=model_examples/Sparse4D
  ```

# 准备训练环境

## 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境。本仓已支持表1中软件版本。

  **表 1**  昇腾软件版本支持表

  |        软件类型        |   首次支持版本   |
  |:------------------:|:--------:|
  | TorchNPU | 7.0.0  |
  |       CANN         | 8.1.RC1  |

## 安装模型环境

 当前模型支持的PyTorch版本和已知三方库依赖如下表所示。

  **表 2**  版本支持表

  |      三方库       |  支持版本  |
  |:--------------:|:------:|
  |    PyTorch     |  2.1.0, 2.7.1   |
  |      mmcv      |  1.x   |
  |     mmdet      | 2.28.2 |

- 安装Driving SDK

  本模型的运行时适配依赖Driving SDK的Patcher 2.0接口，请使用支持Patcher 2.0的版本（v26.1.0及后续版本，或当前master分支）。
  请参考昇腾[Driving SDK](https://gitcode.com/Ascend/DrivingSDK)代码仓说明编译安装，Patcher接口用法参见[一键Patcher](../../docs/zh/features/patcher.md)。
  仅支持Patcher 1.0的旧版本无法运行本适配。

- 克隆代码仓到当前目录

- 推荐使用依赖安装一键配置脚本，可使用如下指令完成后续基础依赖、`mmcv`和`mmdet`的安装：

   ```shell
   cd DrivingSDK/model_examples/Sparse4D
   bash install_Sparse4D.sh
   ```

   安装脚本检出上述固定版本的Sparse4D，保留官方模型源码，不修改其中的文件。
   昇腾适配代码位于`migrate_to_ascend/`目录，通过训练和测试入口在运行时加载，
   自动选择A2/A3或A5补丁。`mmcv`和`mmdet`依赖仍需使用编译补丁。

  一键安装会检测当前PyTorch版本，并选择对应的依赖清单。
  如需手动安装，请依次完成下方依赖安装和模型源码准备步骤。

- 安装基础依赖

  在模型根目录下执行命令，根据PyTorch版本安装模型需要的依赖

  若服务器为A2/A3，安装步骤如下：

  ```shell
  cd DrivingSDK/model_examples/Sparse4D
  # PyTorch 2.1.0
  pip install -r requirements.txt
  # PyTorch 2.7.1
  pip install -r requirements_pytorch2.7.1.txt
  ```

  若服务器为A5，安装步骤如下：

  ```shell
  cd DrivingSDK/model_examples/Sparse4D
  pip install -r requirements_pytorch2.7.1_a5.txt
  ```

- 源码安装mmcv

  若服务器为A2/A3，安装步骤如下：

  ```shell
  git clone -b 1.x https://github.com/open-mmlab/mmcv.git
  cp mmcv.patch mmcv
  cd mmcv
  git apply mmcv.patch
  MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py install
  cd ..
  ```

  若服务器为A5，安装步骤如下：

  ```shell
  git clone -b 1.x https://github.com/open-mmlab/mmcv.git
  cp mmcv_a5.patch mmcv
  cd mmcv
  git apply mmcv_a5.patch
  MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py install
  cd ..
  ```

- 源码安装mmdet

  ```shell
  git clone -b v2.28.2 https://github.com/open-mmlab/mmdetection.git
  cp mmdet.patch mmdetection
  cd mmdetection
  git apply mmdet.patch
  pip install -e . --no-build-isolation
  cd ..
  ```

- 准备模型源码（手动安装）

  在`DrivingSDK/model_examples/Sparse4D`目录执行以下命令，仅检出官方源码，不应用模型补丁。
  已通过一键安装准备好源码时，跳过此步骤。

  ```shell
  git clone https://github.com/HorizonRobotics/Sparse4D.git
  git -C Sparse4D checkout --detach c41df4bbf7bc82490f11ff55173abfcb3fb91425
  ```

# 准备数据集

## 获取训练数据

以下数据预处理、锚框生成和预训练权重下载均在官方模型源码目录`DrivingSDK/model_examples/Sparse4D/Sparse4D`中执行。
从上一步的适配目录进入源码目录：

  ```shell
  SPARSE4D_ADAPTER_DIR="$(pwd)"
  cd Sparse4D
  ```

用户自行获取*nuscenes*数据集，创建软连接`data/nuscenes`指向解压后的nuscenes数据目录。

  ```shell
  mkdir -p data
  ln -s path/to/nuscenes ./data/nuscenes
  ```

运行数据预处理脚本生成Sparse4D模型训练需要的pkl文件

  ```shell
  pkl_path="data/nuscenes_anno_pkls"
  mkdir -p ${pkl_path}
  python3 tools/nuscenes_converter.py --version v1.0-trainval,v1.0-test --info_prefix ${pkl_path}/nuscenes
  ```

通过K-means生成初始锚框

  ```shell
  export OPENBLAS_NUM_THREADS=2
  export GOTO_NUM_THREADS=2
  export OMP_NUM_THREADS=2
  python3 tools/anchor_generator.py --ann_file ${pkl_path}/nuscenes_infos_train.pkl --output_file_name nuscenes_kmeans900.npy
  ```

## 获取预训练权重

下载backbone预训练权重

  ```shell
  mkdir ckpt
  wget https://download.pytorch.org/models/resnet50-19c8e357.pth -O ckpt/resnet50-19c8e357.pth
  ```

## 使用高性能内存库（可选）

安装tcmalloc（适用OS: __openEuler__）

```shell
mkdir gperftools
cd gperftools
wget https://github.com/gperftools/gperftools/releases/download/gperftools-2.16/gperftools-2.16.tar.gz
tar -zvxf gperftools-2.16.tar.gz
cd gperftools-2.16
./configure --prefix=/usr/local/lib --with-tcmalloc-pagesize=64
make
make install
echo '/usr/local/lib/lib/' >> /etc/ld.so.conf
ldconfig
export LD_LIBRARY_PATH=/usr/local/lib/lib/:$LD_LIBRARY_PATH
export PATH=/usr/local/lib/bin:$PATH
export LD_PRELOAD=/usr/local/lib/lib/libtcmalloc.so.4
```

注意：需要安装OS对应tcmalloc版本（以下以 __Ubuntu__ 为例）

```shell
# 安装autoconf和libtool
apt-get update
apt install autoconf
apt install libtool
git clone https://github.com/libunwind/libunwind.git
cd libunwind
autoreconf -i
./configure --prefix=/usr/local
make -j128
make install
cd ..

# 安装tcmalloc
wget https://github.com/gperftools/gperftools/releases/download/gperftools-2.16/gperftools-2.16.tar.gz
tar -xf gperftools-2.16.tar.gz && cd gperftools-2.16
./configure --prefix=/usr/local/lib --with-tcmalloc-pagesize=64
make -j128
make install
export LD_PRELOAD="$LD_PRELOAD:/usr/local/lib/lib/libtcmalloc.so"
```

# 快速开始

## 训练模型

请先按照[安装昇腾环境](#安装昇腾环境)和[安装模型环境](#安装模型环境)完成环境搭建，并准备数据集和预训练权重。

1. 返回DrivingSDK仓库中的模型适配目录。

   ```shell
   # 返回准备数据集前记录的适配目录
   cd "${SPARSE4D_ADAPTER_DIR}"
   ```

2. 单机8卡训练。

   - 8卡精度

     ```shell
     bash test/train_full_8p.sh --num-npu=8 --max-epochs=100
     ```

   - 8卡性能

     ```shell
     bash test/train_performance_8p.sh --num-npu=8 --batch-size=12
     ```

   训练脚本参数说明如下。

   | 参数 | 说明 | 默认值 |
   | :--- | :--- | :--- |
   | `--num-npu=N` | 每个节点使用的NPU设备数，不得超过当前可见设备数 | 自动探测当前可见NPU设备数 |
   | `--batch-size=N` | 每个设备的batch size | 性能12；精度沿用模型配置（标准配置为6）|
   | `--max-epochs=N` | 训练Epoch数 | 沿用模型配置（标准配置为100）|
   | `--workers-per-gpu=N` | 每个设备的数据加载进程数 | 沿用模型配置 |
   | `--config=PATH` | Sparse4D配置文件路径，相对路径以Sparse4D源码目录为基准 | `projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704.py` |
   | `--work-dir=PATH` | 训练权重和日志的输出目录 | `output/sparse4d` |
   | `--performance` | 性能模式，训练500 step后停止且不执行评估 | 性能脚本默认开启 |
   | `--no-eval` | 训练结束后跳过评估 | 关闭 |
   | `--checkpoint=PATH` | 训练结束后用于评估的权重路径 | 输出目录下的`latest.pth` |

   配置按合并后的`model.type=Sparse4D`识别，不限制文件名；自定义配置可继承默认配置并使用其他文件名。
   `--batch-size`、`--max-epochs`和`--workers-per-gpu`仅在显式指定时覆盖模型配置（性能脚本的 batch 默认 12 除外）；也可通过对应的`SPARSE4D_BATCH_SIZE`、`SPARSE4D_MAX_EPOCHS`、`SPARSE4D_WORKERS_PER_GPU`环境变量设置。
   每个Epoch的迭代次数根据训练标注中的样本数和global batch size计算；自定义数据集可用`SPARSE4D_ITERS_PER_EPOCH`显式指定。
   芯片探测失败时会在启动阶段报错；可设置`SPARSE4D_A5=1`选择A5，或设置`SPARSE4D_A5=0`选择A2/A3。
   脚本会探测当前可见NPU设备数；未指定`--num-npu`时使用全部可见设备，指定值超过可见设备数时会在训练前报错。

   性能模式的训练步数可通过环境变量`SPARSE4D_BRAKE_AT`调整。
   多机训练通过环境变量`NNODES`、`NODE_RANK`、`MASTER_ADDR`和`MASTER_PORT`配置节点数、节点序号、主节点地址和端口。

3. 查看训练结果。

   训练权重保存在`--work-dir`指定目录下，训练日志、评估日志和性能报告保存在该目录的`logs/`下。
   完整训练结束后，脚本默认使用`latest.pth`执行`bbox`评估，并在报告中输出mAP。
   性能报告跳过前10条有效step日志，统计平均step耗时和FPS；对比性能时应保持设备数、batch size和统计窗口一致。

4. 单独评估模型。

   ```shell
   source migrate_to_ascend/env_npu.sh
   torchrun --nproc_per_node=8 migrate_to_ascend/test.py \
     "$(pwd)/Sparse4D/projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704.py" \
     "$(pwd)/output/sparse4d/latest.pth" --eval bbox --launcher pytorch
   ```

   训练和评估入口在加载官方模型脚本前应用昇腾运行时补丁，自动选择A2/A3或A5补丁集合。
   评估入口的配置文件、权重和评估参数沿用官方`tools/test.py`用法。

   定位补丁问题时，可使用`--disable-patch=NAME`单独关闭补丁（支持重复指定），
   或设置环境变量`SPARSE4D_PATCH_DISABLE`，以逗号分隔补丁名。
   指定名称可以关闭任意已注册补丁，包含必需兼容补丁。
   `--no-legacy-optimizations`或`SPARSE4D_PATCH_DISABLE='*'`仅关闭以下可选性能补丁：
   `sparse4d_project_points`、`sparse4d_detection_blocks`、`sparse4d_detection_target`和`sparse4d_head`，
   A5还会关闭`sparse4d_focal_loss`。通配符保留算子加载、并行和优化器等兼容补丁，避免关闭后无法运行。
   `--no-sparse4d-patch`跳过所有模型补丁，仅用于已适配源码的诊断。关闭必需的兼容补丁可能导致模型无法运行。

## 训练结果

以下表格沿用旧侵入式适配的测试记录。旧实现进入Patcher上下文后将`torch.npu.config.allow_internal_format`设为False，
当前运行时入口通过`patcher.disallow_internal_format()`保持相同设置。
新旧适配的A3训练对照日志均确认模型训练前的最终内部格式为False（底层选项为`b'disable'`）。

**表 3** 训练结果展示表

A2单机八卡精度：

|      芯片       | 卡数 | global batchsize  | Max epochs  |mAP |
|:-------------:|:----:|:----:|:----------:|:----------:|
|      竞品A      | 8p | 48 |100 |0.4534  |
| Atlas 800T A2   | 8p | 48 |100 |0.4509  |

A2单机八卡性能：

昇腾单机8卡结果与下方线性度表统一引用4 Epoch历史测试基线：平均step耗时1.27秒，FPS为75.59。
竞品沿用500 step历史结果，测试轮次分别列出。

|      芯片       | 卡数 | global batchsize  | 测试轮次 |  FPS |
|:-------------:|:----:|:----:|:----------:|:----------:|
|      竞品A      | 8p | 96 | 500 step |  65.75   |
| Atlas 800T A2   | 8p | 96 | 4 Epoch |   75.59   |

Atlas 950 SuperPoD单机八卡性能：

|      芯片       | 卡数 | global batchsize  | Max steps |  FPS |
|:-------------:|:----:|:----:|:----------:|:----------:|
| Atlas 950 SuperPoD   | 8p | 96 | 500 |   109.09   |
| Atlas 950 SuperPoD   | 8p | 192 | 500 |   153.60   |

A2多机多卡线性度：

单机8卡基线与上方性能表保持一致，线性度按同组历史测试中的8卡和16卡FPS计算。

|      芯片       | 卡数 | global batchsize | 平均step耗时(s) | Max epochs  | FPS | 线性度 |
|:-------------:|:----:|:----:|:----:|:----------:|:----------:|:----------:|
| Atlas 800T A2   | 8p | 96 |1.27  | 4 |     75.59     | -  |
| Atlas 800T A2   | 16p | 192 | 1.32 |     4     |   145.60   |     96.31%      |

# 版本说明

## 变更

2025.1.23: 首次发布。

2025.4.22: 更新训练脚本，刷新性能数据。

2025.5.6: 增加多机多卡训练脚本，增加多机多卡训练性能数据。

2025.7.22: 性能优化，更新patcher方式，刷新性能数据。

2025.8.5: 更新性能数据。

2025.8.26: 关闭图模式，更新性能数据。

2025.11.25: 新增PyTorch 2.7.1支持。

2026.05.12：新增A5模型适配步骤。

## FAQ

Q: 训练时报错`ImportError: cannot import name 'gcd' from 'fractions'`

A: 报错原因是networkx版本低，使用`pip install networkx==3.1`升级依赖版本即可。

Q: 训练时报错`torch`没有`uint64_t`属性

A: 报错原因是`safetensors`版本与`PyTorch`版本不匹配，`PyTorch`版本为2.1.0，需匹配0.6.0以下的`safetensors`，使用`pip install safetensors==0.5.1`改变依赖版本即可。

Q: tcmalloc的动态库文件找不到报错

A: 报错原因是tcmalloc的动态库文件位置可能因环境配置会有所不同，找不到文件时可以进行搜索，一般安装在`/usr/lib64`或者`/usr/local`目录下：

```shell
find /usr -name libtcmalloc.so*
```

找到对应路径下的动态库文件，`libtcmalloc.so`或者`libtcmalloc.so.版本号`都可以使用。
