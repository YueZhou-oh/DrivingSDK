# 版本说明

## 关键特性

Driving SDK是基于昇腾NPU平台开发的，适用于自动驾驶场景、具身智能VLA及世界模型的算子和模型加速库。新增Spirit-v1.5、Alpamayo2-Super、ReCogDrive和OpenWAM等模型，新增DrivingSDK Wheel发布工具，Driving SDK软件包支持Python 3.12及PyTorch 2.12版本构建。

## 版本配套说明

### 产品版本信息

<table><tbody><tr><th class="firstcol" valign="top" width="26.25%"><p>产品名称</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p><span>Driving SDK</span></p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>产品版本</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>26.3.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>版本类型</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>Release版本</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>发布时间</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>2026年12月</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>维护周期</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>6个月</p>
</td>
</tr>
</tbody>
</table>

> [!NOTE]
> 有关Driving SDK的版本维护，具体请参见[分支维护策略](../../../README.md#driving-sdk-分支维护策略)。

### 相关产品版本配套说明

**表 1** Driving SDK软件版本配套表

|Driving SDK代码分支名称|CANN版本|TorchNPU版本|Python版本|PyTorch版本|
|--|--|--|--|--|
|master（在研版本）|在研版本|在研版本|3.10, 3.11, 3.12|2.12.0|
|26.3.0|9.3.0|26.3.0|3.10, 3.11, 3.12|2.12.0|
|branch_v26.2.0|9.2.0|26.2.0|3.9, 3.10, 3.11|2.7.1|
|branch_v26.1.0|9.1.0|26.1.0|3.9, 3.10, 3.11|2.7.1|
|branch_v26.0.0|9.0.0|26.0.0|3.9, 3.10, 3.11|2.7.1|

> [!NOTE]
> 用户可根据需要选择Driving SDK代码分支下载源码并进行安装。

## 版本兼容性说明

> [!NOTE]
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。

**表 2** Driving SDK与TorchNPU版本兼容

<table style="table-layout: fixed; width: 750px">
  <thead>
    <tr>
      <th rowspan="2">Driving SDK</th>
      <th colspan="5">TorchNPU版本</th>
    </tr>
    <tr>
      <th>7.3.0</th>
      <th>26.0.X</th>
      <th>26.1.X</th>
      <th>26.2.X</th>
      <th>26.3.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

**表 3** Driving SDK与CANN版本兼容

<table style="table-layout: fixed; width: 750px">
  <thead>
    <tr>
      <th rowspan="2">Driving SDK</th>
      <th colspan="5">CANN版本</th>
    </tr>
    <tr>
      <th>8.5.0</th>
      <th>9.0.X</th>
      <th>9.1.X</th>
      <th>9.2.X</th>
      <th>9.3.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

## 版本使用注意事项

[Driving SDK 26.3.0](https://gitcode.com/Ascend/DrivingSDK/tree/26.3.0)软件包的构建基于9.3.0 CANN与26.3.0 TorchNPU版本，最高支持PyTorch2.12.0，但[Driving SDK仓上模型](../../../model_examples/)最高支持仅到PyTorch2.7.1版本。模型版本未随Driving SDK软件包升级的原因如下：

由于[PyTorch社区](https://github.com/pytorch)在PyTorch 2.10合入的[PyObject保留机制重构](https://github.com/pytorch/pytorch/pull/167564)重构了Storage的释放路径，使得DataLoader传出的CPU UntypedStorage在析构时，MapAllocator的munmap从“GIL已释放”变成“持GIL执行”。在num_workers>0的多进程 DataLoader场景下，这段耗时操作落在pin_memory线程上并占住GIL，导致训练主线程长期拿不到GIL，阻塞下发进程。如需了解该问题更详细的成因，可参考[社区链接](https://github.com/pytorch/pytorch/pull/207358)。

该重构发生在PyTorch2.10及以上版本，对于Driving SDK模型，升级PyTorch版本会受到该重构带来的性能劣化影响。为保证模型性能，Driving SDK模型版本均未随Driving SDK软件包升级。

由于[TorchNPU2.7.1已于2026/10/15进入EOL阶段](https://gitcode.com/Ascend/pytorch/blob/master/SUPPORT.md)，因此，若用户需要使用PyTorch2.7.1以进行模型环境配置和模型训练，需参考[Driving SDK branch_v26.2.0配套版本](https://gitcode.com/Ascend/DrivingSDK/blob/branch_v26.2.0/docs/zh/release_note/release_notes.md)，选择26.2.0 TorchNPU版本。

## 更新说明

### 新增特性

- 新增Spirit-v1.5模型适配
- 新增Alpamayo2-Super模型适配
- Cosmos3模型支持Nano、Edge、Super三种尺寸
- 新增ReCogDrive模型适配
- 新增OpenWAM模型适配
- deformable_conv2d_v4、deformable_conv2d_grad_v4算子性能优化
- 新增DrivingSDK Wheel发布工具
- Driving SDK支持Python 3.12及PyTorch 2.12版本

### 删除特性

无

### 接口变更说明

无

### 已解决问题

无

### 遗留问题

无

## 升级影响

### 升级过程中对现行系统的影响

- 对业务的影响

    软件版本升级过程中会导致业务中断。

- 对网络通信的影响

    对通信无影响。

### 升级后对现行系统的影响

无

## 配套文档

|文档名称|内容简介|更新说明|
|--|--|--|
|《[软件安装](../installation/installation.md)》|指导用户在NPU上完成Driving SDK的安装，内容涵盖硬件与操作系统兼容性说明、软件版本配套说明、驱动固件安装，以及三种软件安装的方式：镜像安装、在线安装、源码安装。帮助用户快速搭建Driving SDK开发环境。|-|
|《[快速入门](../get_started/quick_start_guide.md)》|以`scatter_max`算子和BEVFusion模型为例，指导初次接触Driving SDK的开发者完成NPU上的高性能算子调用和模型训练任务，帮助用户快速上手自动驾驶模型分布式训练。|-|
|《[模型优化](../migration_tuning/model_optimization.md)》|指导开发者对已迁移到昇腾NPU的自动驾驶模型进行性能优化，内容包括优化方法指导与一个端到端优化示例。|-|
|《[一键Patcher（快速上手）](../features/patcher.md)》|介绍一键Patcher是什么、为什么需要以及如何最快跑通一个模型。|-|
|《[一键Patcher（功能详解）](../features/patcher_features.md)》|详细说明一键Patcher各项特性的底层逻辑、实现原理与接口的具体说明。|-|
|《[精度对比工具](../tools/precision_compare.md)》|通过精度对比工具`precision_compare`逐点比较NPU输出与CPU标杆结果。|-|
|《[性能对比工具](../tools/ops_perf.md)》|通过性能对比工具`ops_performance`采集算子或代码流程的性能，并比较优化前后或不同历史版本的性能变化。|-|

## 病毒扫描结果

|防病毒软件名称|防病毒软件版本|病毒库版本|扫描时间|扫描结果|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-12-17 08:00:00.0|2026-12-18|无病毒，无恶意|
|Kaspersky|12.0.0.6672|2026-12-18 10:05:00|2026-12-18|无病毒，无恶意|
|Bitdefender|7.5.1.200224|7.101721|2026-12-18|无病毒，无恶意|

## 漏洞修补列表

无

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-15 | 第一次正式发布。 |
