#!/bin/bash

# -----------------------------------------------------------------------------
# MTR (Motion Transformer) NPU 环境变量
#   - 平台/算子栈环境(ASCEND_*, TASK_QUEUE, CPU_AFFINITY, 算子缓存, 显存分配)
#   - MTR combo5 NPU 适配优化栈(mx_driving KNN / scatter_add / bmm / HF32 / LayerNorm)
# 本文件被 train.sh 与 train_performance.sh 同时 source, 二者共享同一优化栈。
# -----------------------------------------------------------------------------

# ---- Host 日志/级别 ----
# 将Host日志输出到串口, 0-关闭/1-开启
export ASCEND_SLOG_PRINT_TO_STDOUT=0
# 设置默认日志级别, 0-debug/1-info/2-warning/3-error
export ASCEND_GLOBAL_LOG_LEVEL=3
# 设置Event日志开启标志, 0-关闭/1-开启
export ASCEND_GLOBAL_EVENT_ENABLE=0

# ---- NPU Task Queue / 绑核 / Combined ----
# 设置是否开启taskque, 0-关闭/1-开启/2-流水优化
export TASK_QUEUE_ENABLE=2
# 设置是否开启均匀绑核, 0-关闭/1-开启粗粒度绑核/2-开启细粒度绑核
# 绑核对象: CANN runtime 内部 worker 线程 (acl_thread 算子下发 / release_thread 资源回收,
#   算子下发时惰性创建), 只绑这 2 个 runtime 线程, 不绑主进程。
#   =0: 不绑, 线程在 192 核间自由迁移
#   =1: 粗粒度, 两线程绑同一段 24 核 (锁单 NUMA, 但互挤; 不感知 NPU 拓扑, 8 卡全挤同段)
#   =2: 细粒度, 每线程独占单核 (零竞争, 但单核可能成瓶颈)
# 只绑 CANN runtime 内部 worker 线程, 不绑训练主进程。
export CPU_AFFINITY_CONF=1
# 设置是否开启combined标志, 0-关闭/1-开启
export COMBINED_ENABLE=1

# ---- 显存/算子缓存 ----
# NPU 显存分配: 可扩展段, 减少碎片化的反复申请/释放
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# 设置算子缓存数量, 取值范围[1,10000000], 默认10000
export ACLNN_CACHE_LIMIT=500000

# ---- HCCL / 通信 ----
# 限制 Device 间最大连接数, NPU 上等价控制 HCCL 通信流复用
export CUDA_DEVICE_MAX_CONNECTIONS=1
# 性能测试用异步下发(0); 调试可改 1(同步) 定位 host dispatch 瓶颈
export ASCEND_LAUNCH_BLOCKING=0
# 避开默认 16666 端口(连续重试 TIME_WAIT 冲突)
export HCCL_NPU_SOCKET_PORT_RANGE=17000-17100

# ---- MTR combo5 NPU 适配优化栈(两脚本共用) ----
# 关闭 CUDA 语义分支, 走 NPU 原生路径
export MTR_USE_CUDA=0
# 走 mx_driving(DrivingSDK) NPU KNN 算子, 替代纯 PyTorch host 循环(去 .item() 同步)
export MTR_USE_PYTORCH_KNN=0
# LayerNorm 替代 LayerNorm1P(NPU 上更稳, 走 fused kernel)
export MTR_NORM_TYPE=ln
# fused AdamW(融合 reduce-scatter + optimizer step)
export MTR_FUSED_ADAMW=1
# HF32(Cube 高精度输入, TF32 语义), FP32 算力 216 TFLOPS 下不动精度
export MTR_HF32=1
# 方案A: gather 反向走 fused npu_scatter_add(替代 Python 循环 scatter)
export MTR_GATHER_SCATTER_KERNEL=1
# route B: forward 两个 reduce 转 Cube(bmm), 把 vector reduce 搬到 Cube 提升算力利用率
export MTR_LOCAL_ATTN_MODE=bmm

# ---- Device 侧日志设为 error ----
for d in 0 1 2 3 4 5 6 7; do
    msnpureport -g error -d $d 2>/dev/null
done
msnpureport -e disable 2>/dev/null
