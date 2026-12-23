# 历史修复案例库

## 如何使用

本文件收录 24 个代码级案例，按缺陷机制分为五组。先按目录定位相关案例，再阅读其“问题与修复 → diff → 审查要点”，将线索带回当前算子的完整逻辑对照。案例只是检查假设，不能单独证明当前实现有 bug；没有匹配案例也不能跳过审查流程中的检查项。

- **保留原始证据**：提交标识、日期、PR 和代码片段用于追溯；解释以中文组织，原始提交标题、API 和代码保持原文。
- **正确理解片段**：diff 可能省略上下文或使用摘要式位置标记，不是可以直接应用的修复补丁。结合当前操作数类型、分支和布局判断，不照搬写法。
- **按需核实历史**：普通审查直接参考案例；确需确认原始修改时，按 [SKILL.md](../SKILL.md) 的 Git 规则读取本地提交。部分旧条目只保留短 hash，不能臆造完整 hash 或未记录的文件路径。
- **保留适用边界**：Ascend 950 Scalar 同步案例用于对应的 arch35 代码及无 arch35 时的共用代码；验证场景在阶段 1 用于静态推演，在阶段 4 可转为边界用例，见 [边界用例指南](ut-boundary-cases.md)。

完整流程见 [审查流程](review-procedure.md)，结论写入 [报告模板](audit-report-template.md)。

## 案例目录

### 数据搬运与尾块

检索线索：剩余量、GM 过读、拷贝单位。

- [01. SubM scatter 拷贝数量遗漏循环起点](#case-01)
- [02. BEVPoolV3 ping-pong 尾块使用对齐数量读取 GM](#case-02)
- [03. HardVoxel 尾块在需要字节语义时使用了 block 单位](#case-03)

### 对齐、步长与类型宽度

检索线索：dtype 对齐、紧凑布局、偏移溢出。

- [04. Ascend 950 SubM 梯度计算混用 FP16 对齐与 FP32 散射数据](#case-04)
- [05. Ascend 950 SubM SIMT 快速路径误用分配步长](#case-05)
- [06. 空间索引偏移超出 int32_t 范围](#case-06)

### Ascend 950 同步与初始化

检索线索：V_S、跨核初始化、事件 API。

- [07. GraphSoftmax 标量读取向量结果前缺少 Vector-to-Scalar（V_S）依赖](#case-07)
- [08. RoiawarePool3d 提取 Cos/Sin 结果前需要 Vector-to-Scalar（V_S）同步](#case-08)
- [09. MSDA 在核 0 初始化完成前发生跨核读取](#case-09)
- [10. Ascend 950 同步 API 迁移需要明确事件类型](#case-10)

### Host 契约与初始化

检索线索：空指针、分支赋值、矩阵形状。

- [11. BEVPool 形状推导未检查嵌套指针](#case-11)
- [12. ScatterAddGrad 分支使用未初始化的任务数](#case-12)
- [13. DCN 矩阵乘 tiling 未指定实际形状](#case-13)

### 适配层边界与契约

检索线索：参数范围、中间溢出、布局及反向。

- [14. C++ 适配层缺少输入约束导致 host tiling 风险](#case-14)
- [15. points_in_box 与 dynamic_scatter 的安全整改](#case-15)
- [16. assign_score_withk 的 32 位中间乘法溢出](#case-16)
- [17. HardVoxel 参数与数据布局不匹配](#case-17)
- [18. grid_sampler2d 的适配层 fallback 阈值错误](#case-18)
- [19. ModulatedDeformableConv2d 输出布局与反向输入布局不一致](#case-19)

### 补充案例（跨层、UT 与 golden）

检索线索：有符号下溢、跨流水同步、golden 静默失败、硬编码维度、参考实现失配。

- [20. DCNv2 有符号/无符号混算导致下溢](#case-20) —— 算术类型
- [21. dynamic_scatter 反向缺少 Vector 到 MTE3 同步](#case-21) —— 跨流水同步（Atlas A2 实现）
- [22. SparseConv3dGrad CPU golden 超大中间张量导致静默零梯度](#case-22) —— **UT/golden 缺陷**
- [23. BEVPoolV3 depth=None 的 channel/layout 契约错误](#case-23) —— 跨层 layout
- [24. dynamic_scatter UT 参考分支与约束不一致](#case-24) —— **UT 缺陷，非内核修复**

> 案例 22 与 24 修的是 `tests/torch/` 下的测试代码，不是算子实现。引用时不要把它们当作算子缺陷证据；它们的作用是提醒"UT 失败时先判断是被测代码错还是参考实现错"。
>
> 案例 21 与 24 同属 `dynamic_scatter`，但一个是内核同步修复、一个是 UT 修复，**互相独立**，不可合并引用。

## 数据搬运与尾块

本组关注“拷贝起点、实际剩余量、源容量”是否一致。重点区分循环内消耗量与全局起点，以及两个 ping-pong 槽位各自的尾块。

<a id="case-01"></a>

### 01. SubM scatter 拷贝数量遗漏循环起点

**提交依据**：`8fe28830a0d0`，2026-08-25，`fix subm MTE bug`（PR `!2292`）。

**问题与修复**：提交说明指出，A3 SubM 前向 scatter-add 路径拷贝了过多数据，触发该路径的模型会稳定失败。本地缓冲区按 `scatterBufLen_` 重新填充，但剩余数量没有扣除 `singleLoopTaskStart` 已经消耗的工作量。

```diff
@@ KernelSubmSparseConv3dV3::ProcessSparseMatmul
 if (curLoopValidTask_ % scatterBufLen_ == 0) {
-    int32_t copyInTaskCount = validTaskCount - curLoopValidTask_ < scatterBufLen_
-        ? validTaskCount - curLoopValidTask_ : scatterBufLen_;
+    int32_t copyInTaskCount =
+        validTaskCount - curLoopValidTask_ - singleLoopTaskStart < scatterBufLen_
+        ? validTaskCount - curLoopValidTask_ - singleLoopTaskStart : scatterBufLen_;
     WaitFlag<HardEvent::MTE3_MTE2>(ping2_);
     CopyInFeatures((singleLoopTaskStart + curLoopValidTask_) * outChannels_, copyInTaskCount);
 }
```

**审查要点**：每次重新填充都应推导 `remaining = total_valid - loop_start - consumed_in_loop`，不能复用第一次 buffer 计算出的数量。应静态推演至少完成一次完整填充后，再发生最后一次部分填充的场景。

<a id="case-02"></a>

### 02. BEVPoolV3 ping-pong 尾块使用对齐数量读取 GM

**提交依据**：`ac221deb5581`，2026-08-27，`fix the bev_pool_v3 ops mte error problem v26.1.0`（PR `!2303`；对应的较早补丁为 `24e2f8bf9928`，PR `!2279`）。

**问题与修复**：第二个 ping-pong task 可能就是最后一个 task，因此它的逻辑 rank 数量与第一个 task 不同。从 GM 读取 `rankNum = AlignUp(actualRankNum, ...)` 导致越界读取。

```diff
@@ BEVPoolV3Kernel::ProcessSingle
 int32_t rankNum = AlignUp(actualRankNum, B32_DATA_NUM_PER_BLOCK);
 ...
-DataCopy(ranksBev_[rankOffset0], ranksBevGm_[taskIdx * avgRankNum_], rankNum);
-DataCopy(ranksFeat_[rankOffset0], ranksFeatGm_[taskIdx * avgRankNum_], rankNum);
+DataCopyPad(ranksBev_[rankOffset0], ranksBevGm_[taskIdx * avgRankNum_],
+    {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
+DataCopyPad(ranksFeat_[rankOffset0], ranksFeatGm_[taskIdx * avgRankNum_],
+    {1, uint32_t(actualRankNum * sizeof(int32_t)), 0, 0, 0}, {});
 ...
 uint64_t taskIdx1 = taskIdx + 1;
+uint32_t actualRankNum1 = actualRankNum;
+if (taskIdx1 == totalTaskNum_ - 1) {
+    actualRankNum1 = tailRankNum_;
+}
-DataCopy(ranksBev_[rankOffset1], ranksBevGm_[taskIdx1 * avgRankNum_], rankNum);
+DataCopyPad(ranksBev_[rankOffset1], ranksBevGm_[taskIdx1 * avgRankNum_],
+    {1, uint32_t(actualRankNum1 * sizeof(int32_t)), 0, 0, 0}, {});
```

同一个补丁还将标量 depth 搬运从按 block 大小拷贝改为按精确字节数拷贝：

```diff
-DataCopy(depthTmp_[depOff + j * B32_DATA_NUM_PER_BLOCK], depthGm_[rd], B32_DATA_NUM_PER_BLOCK);
+DataCopyPad(depthTmp_[depOff + j * B32_DATA_NUM_PER_BLOCK], depthGm_[rd],
+    {1, uint32_t(sizeof(float)), 0, 0, 0}, {});
```

**审查要点**：UB 的 padding 容量不代表可以从 GM 读取 padding 数据。必须分别证明槽位 0 和槽位 1 的源范围与目标范围。

<a id="case-03"></a>

### 03. HardVoxel 尾块在需要字节语义时使用了 block 单位

**提交依据**：`e32962395e07`，2025-10-29，`[bug] fix hardVoxel operator transfer out of bounds`（PR `!1693`）。

**问题与修复**：尾块拷贝参数在 `DataCopyParams` API 中使用了按 block 对齐后的数值，修复后改为带 padding 的扩展拷贝，并使用精确字节长度。

```diff
@@ HardVoxelizeDiffKernel::Init
-cpTailParam_.blockLen = static_cast<uint16_t>(Ceil(tailPts_, B32_DATA_NUM_PER_BLOCK));
+cpTailParam_.blockLen = static_cast<uint32_t>(tailPts_ * B32_BYTE_SIZE);
 ...
-DataCopyParams cpParam_, cpTailParam_;
-DataCopyExtParams cpExtParam_;
+DataCopyParams cpParam_;
+DataCopyExtParams cpExtParam_, cpTailParam_;
@@ HardVoxelizeDiffKernel::CopyIn<is_tail>
-DataCopy(idxT0, uniIdxsGm_[curPtsIdx_], cpTailParam_);
-DataCopy(idxT1, uniIdxsGm_[curPtsIdx_ + 1], cpTailParam_);
+DataCopyPad(idxT0, uniIdxsGm_[curPtsIdx_], cpTailParam_, {0, 0, 0, 0});
+DataCopyPad(idxT1, uniIdxsGm_[curPtsIdx_ + 1], cpTailParam_, {0, 0, 0, 0});
```

**审查要点**：检查每个 `blockLen` 字段要求的单位，不能因为辅助函数名为 `Ceil` 就推断访问安全。验证时使用刚好越过 block 边界一个元素的尾块。

## 对齐、步长与类型宽度

本组关注同一逻辑数据在不同 dtype、布局和索引类型下的表示差异。分配空间足够，不代表步长正确或中间乘法不会溢出。

<a id="case-04"></a>

### 04. Ascend 950 SubM 梯度计算混用 FP16 对齐与 FP32 散射数据

**提交依据**：`e1a6fe86e927`，2026-05-21，`fix a5 subm precision bug`（PR `!2051`）。

**问题与修复**：散射缓冲区存储 `float`，分配和索引却使用随输入元素宽度变化的 `inChannelsAligned_`。修复引入 FP32 专用对齐量，并同步修改分配、偏移和拷贝。

```diff
@@ SubmSparseConv3dGradV2::Init
 inChannelsAligned_ = AlignUp(inChannels_, BYTE_SIZE_PER_BLOCK / byteSizePerElement_);
+inChannelsFP32Align_ = AlignUp(inChannels_, BYTE_SIZE_PER_BLOCK / FLOAT32_BYTE_SIZE);
 featureBufSize_ = innerLoopTask_ * inChannelsAligned_;
+scatterFP32BufSize_ = innerLoopTask_ * inChannelsFP32Align_;
@@ SubmSparseConv3dGradV2::InitUB
-pipe_->InitBuffer(scatterLocalBuf_, BUFFER_NUM * PROCESS_NUM_PER_STEP * featureBufSize_ * FLOAT32_BYTE_SIZE);
+pipe_->InitBuffer(scatterLocalBuf_, BUFFER_NUM * PROCESS_NUM_PER_STEP * scatterFP32BufSize_ * FLOAT32_BYTE_SIZE);
 ...
-scatterFeatureLocal1_ = scatterFeatureLocal0_[BUFFER_NUM * featureBufSize_];
+scatterFeatureLocal1_ = scatterFeatureLocal0_[BUFFER_NUM * scatterFP32BufSize_];
@@ scatter output
-scatterFeatureLocal0[idx * inChannelsAligned_]
+scatterFeatureLocal0[idx * inChannelsFP32Align_]
```

**审查要点**：按每种缓冲区的数据表示分别定义步长。`T` 类型输入与 FP32 累加缓冲区可以共用逻辑通道数，但不能默认共用对齐量。

<a id="case-05"></a>

### 05. Ascend 950 SubM SIMT 快速路径误用分配步长

**提交依据**：`674bc4c9fe9a`，2026-08-27，`fix a5 subm bug with inChannels=8`（PR `!2065`）。

**问题与修复**：快速路径读取紧凑排列的散射特征，却用 `channelsAligned` 计算元素地址，混淆了逻辑步长和分配步长。

```diff
-template <int32_t channels, int32_t channelsAligned>
+template <int32_t channels>
 inline void scatterAddFeatureFastSIMT(...) {
 ...
-    int32_t featureOffset = i * channelsAligned + xId;
+    int32_t featureOffset = i * channels + xId;
 }
@@ callScatterSIMTFunc
-Simt::VF_CALL<scatterAddFeatureFastSIMT<8, 16>>(...);
+Simt::VF_CALL<scatterAddFeatureFastSIMT<8>>(...);
```

**审查要点**：逐条路径确认输入是紧凑排列还是包含填充的行。静态推演最小通道特化及所有会改变对齐量的 dtype。

<a id="case-06"></a>

### 06. 空间索引偏移超出 int32_t 范围

**提交依据**：`cc92b513e5bd`，2026-08-21，`bugfix: fix subm forward int32 boundary offset bug`（PR `!2272`）。

**问题与修复**：大空间维度和大 batch 使索引映射前的乘积或偏移超出 32 位范围。

```diff
-int32_t totalSpatialShape = spatialShape0 * spatialShape1 * spatialShape2;
+int64_t totalSpatialShape = spatialShape0 * spatialShape1 * spatialShape2;
 ...
-int32_t mapOffset = bs * totalSpatialShape + (k0Idx + sp0) * spatialShape12 + ...;
+int64_t mapOffset = bs * totalSpatialShape + (k0Idx + sp0) * spatialShape12 + ...;
```

**审查要点**：仅扩大接收结果的变量类型，无法补救此前的 32 位乘法溢出。逐一追踪地址、workspace、任务数和 tiling 序列化的中间表达式；片段未展示操作数声明，须结合完整代码判断运算宽度。

## Ascend 950 同步与初始化

本节案例用于 Ascend 950 环境下的 Scalar 同步检查，常见路径为 `kernels/<operator>/op_kernel/arch35/`。有该目录时，目录外的 kernel 代码属于 Atlas A2，不进入本节检查。**没有该目录时，Atlas A2 / Ascend 950 共用同一套代码，本节案例同样适用**——共用实现在 Ascend 950 上运行，同步缺陷同样会触发。Atlas A2 环境下不展开该专项，也不应仅因案例包含 Vector-to-Scalar（V_S）、跨核或其他同步 API 就在 Atlas A2 上启动。

<a id="case-07"></a>

### 07. GraphSoftmax 标量读取向量结果前缺少 Vector-to-Scalar（V_S）依赖

**提交依据**：`6cfef83e35c58a91a33095f7f7374f79989b1962`，2026-08-13，`perf(graph-softmax): optimize grouped softmax execution`（PR `!2205`）。

**问题与修复**：新路径先由 Vector `Compare` 生成比较掩码，再由 Scalar `GetValue` 读取；片段在两者之间加入专用 `V_S` 事件。

```diff
@@ GraphSoftmaxKernel::LocalIndexesStrictlyIncreasing
             LocalTensor<uint8_t> orderMaskLocal = runLengthLocal_.ReinterpretCast<uint8_t>();
             Compare(orderMaskLocal, shiftedIndexLocal, indexIntLocal, CMPMODE::LE, vectorCount);
+            SyncVectorToScalar();

             LocalTensor<uint64_t> orderMaskWords = orderMaskLocal.ReinterpretCast<uint64_t>();
             for (uint32_t word = 0; word < vectorCount / COMPARE_ELEMENTS; ++word) {
                 if (orderMaskWords.GetValue(word) != 0UL) {
                     return false;
                 }
@@
     __aicore__ inline void SyncVectorToScalar() {
+        SetFlag<HardEvent::V_S>(eventVS_);
+        WaitFlag<HardEvent::V_S>(eventVS_);
     }
```

**审查要点**：仅在适用的 arch35 实现中，追踪 `Compare`、`Muls`、`Add`、`Reduce`、`Cos`、`Sin` 等向量写入与后续标量操作之间的数据依赖。区分 `GetValue` 读取与 `SetValue` 写入，检查最后一次向量写入、首次标量读取，以及尾块和提前返回路径；不能用无关 MTE/V 事件或仅凭 `PipeBarrier` 替代 V→S 依赖证明。

<a id="case-08"></a>

### 08. RoiawarePool3d 提取 Cos/Sin 结果前需要 Vector-to-Scalar（V_S）同步

**提交依据**：`157a6cf8eab3f78343d65f3a41fd903c2991b0fa`，2026-08-14，`roiaware_pool3d` 优化（PR `!2189`）。

**问题与修复**：优化将 ROI 级三角函数计算移出点循环，结果随即由 Scalar `GetValue` 读取，因此片段在每次向量运算后增加一对 `V_S` 信号与等待。

```diff
@@ KernelRoiawarePool3d::LoadRoiForBox
         rz.SetValue(0, -angleRoi);

         Cos(cosVal[0], rz[0], 1);
+        SetFlag<HardEvent::V_S>(0);
+        WaitFlag<HardEvent::V_S>(0);
         cosa = cosVal.GetValue(0);
         Sin(sinVal[0], rz[0], 1);
+        SetFlag<HardEvent::V_S>(0);
+        WaitFlag<HardEvent::V_S>(0);
         sina = sinVal.GetValue(0);
```

**审查要点**：向量计算移出循环后仍需证明 V→S 依赖，尤其要检查用于坐标、索引、数量、角度和分支条件的标量取值。

<a id="case-09"></a>

### 09. MSDA 在核 0 初始化完成前发生跨核读取

**提交依据**：`1ad1c04b3239`，2026-02-12，`fix MSDA precision problem in some cases`（PR `!1905`）。

**问题与修复**：只有核 0 写入 `zeroGm_`，而所有核随后都会从中拷贝；单核流水线屏障不足以保证其他核读取时初始化已经完成。

```diff
 if (!fastMode && aligned && this->blkIdx_ == 0) {
     SetFlag<HardEvent::V_MTE3>(0);
     WaitFlag<HardEvent::V_MTE3>(0);
     DataCopy(this->zeroGm_, value, this->cornerRpt_ * B32_DATA_NUM_PER_REPEAT);
 }
 PipeBarrier<PIPE_ALL>();
+SyncAll();
 SetFlag<HardEvent::V_MTE2>(this->copyEvt_);
```

**审查要点**：区分同核流水线顺序与跨核数据可见性。当前代码存在一个核初始化共享 GM/workspace、其他核读取的路径时，须证明对应的跨核同步。

<a id="case-10"></a>

### 10. Ascend 950 同步 API 迁移需要明确事件类型

**提交依据**：`1ec5a23e919`，2026-05-08，`change sync ascendc api to adapt to Ascend 950`（PR `!2017`）。

**问题与修复**：迁移涉及 41 个 `op_kernel` 文件，将旧式通用接口替换为显式指定事件方向的调用。

```diff
-set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
-wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
+SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
+WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
 ...
-pipe_barrier(PIPE_MTE2);
+PipeBarrier<PIPE_MTE2>();
```

**审查要点**：类型正确不等于事件逻辑正确。按槽位追踪“生产 → SetFlag → WaitFlag → 消费 → 复用”，检查所有分支及尾块的事件方向和 ID 是否匹配。

## Host 契约与初始化

本组关注 host 传给 kernel 的对象、字段和形状是否有效。将其与 UT/golden、适配层和 kernel 使用方式一起对照，不能只补局部检查。

<a id="case-11"></a>

### 11. BEVPool 形状推导未检查嵌套指针

**提交依据**：`10047043ea74`，2025-09-03，`BEVPool operator adds null pointer checks`（PR `!1589`）。

**问题与修复**：形状推导直接解引用 context、shape 和属性返回值；片段在每次解引用前补齐检查。

```diff
 static graphStatus InferShapeForBEVPoolGrad(gert::InferShapeContext* context) {
+    CHECK_NULLPTR(context);
     const gert::Shape* GeomFeatShape = context->GetInputShape(GEOM_FEAT_IDX);
+    CHECK_NULLPTR(GeomFeatShape);
     auto attrs = context->GetAttrs();
-    auto c = *attrs->GetInt(C_IDX);
+    CHECK_NULLPTR(attrs);
+    auto cPtr = attrs->GetInt(C_IDX);
+    CHECK_NULLPTR(cPtr);
+    auto c = *cPtr;
     gert::Shape* gradFeatShape = context->GetOutputShape(0);
+    CHECK_NULLPTR(gradFeatShape);
 }
```

**审查要点**：在解引用前逐一检查返回指针，包括输出 shape 对象和属性值；父 context 非空不代表其嵌套对象非空。

<a id="case-12"></a>

### 12. ScatterAddGrad 分支使用未初始化的任务数

**提交依据**：`14ce0a69b0dd`，2025-10-29，`fix scatter_add_grad taskEachLine not initialized in else branch`（PR `!1705`）。

**问题与修复**：修复避免在尾块 UB 容量计算中使用仅在其他分支完成初始化的任务数。

```diff
 uint64_t gradOutUbSize = 1;
 ...
 if (...) {
     gradOutUbSize = CeilAlign(tail, dataEachBlock) * taskEachLine;
-    uint64_t totalTailUb = ubSize - taskEachLine * indexDsize;
+    uint64_t totalTailUb = ubSize;
     dbTimes = std::min(totalTailUb / gradDsize / std::min(tail, MAX_DEAL_NUM), BUFFER_NUM_MAX);
 }
```

**审查要点**：枚举每个 tiling 字段和 UB 运算操作数的赋值路径。只有默认值具备正确语义时才能在声明处初始化，否则应在序列化 tiling 前拒绝该配置。

<a id="case-13"></a>

### 13. DCN 矩阵乘 tiling 未指定实际形状

**提交依据**：`7b55667d8ad8`，2025-09-08，`fix DCN host matmul shape setting`（PR `!1602`）。

**问题与修复**：矩阵乘 tiling 的实际形状使用未指定值；片段改为与任务数、卷积核和通道数一致的维度。

```diff
 mm0Tiling.SetOrgShape(cubeTileTaskCount, kH * kW * cIn, cOut);
-mm0Tiling.SetShape(-1, -1, -1);
+mm0Tiling.SetShape(cubeTileTaskCount, kH * kW * cIn, cOut);
 ...
 mm1Tiling.SetOrgShape(cOut, kH * kW * cIn, cubeTileTaskCount);
-mm1Tiling.SetShape(-1, -1, -1);
+mm1Tiling.SetShape(cOut, kH * kW * cIn, cubeTileTaskCount);
```

**审查要点**：将 `OrgShape`、`Shape`、dtype、转置标记和 kernel 矩阵乘维度整体对照；不能假设未指定形状会在所有硬件路径上得到相同解释。

## 算子适配层边界、溢出与契约

本组关注用户输入经 Python/C++ 适配后，是否仍满足 host/kernel 的范围、布局和数值语义。前向与反向应追踪到最终返回结果。

<a id="case-14"></a>

### 14. C++ 适配层缺少输入约束导致 host tiling 风险

**提交依据**：`e2c2b38600116f0572e402e764317a3321abfece`，2026-05-18，`fix: add input validation in C++ adaptor layer to prevent host tiling vulnerabilities`（PR `!2038`）。

**问题与修复**：该修复集中补齐 `mx_driving/csrc` 的输入校验：空的 `ptr_x/ptr_y` 会使 `size(0) - 1` 下溢，points 坐标列不足 3 会与 kernel 的固定读取不匹配，`num_voxels <= 0` 会触发除零或异常 workspace，`N <= 0` 会在转换为无符号参数后变成巨大值，`nsample <= 0` 或过大则会破坏 kernel 的任务计算。

```diff
@@ Radius.cpp
+TORCH_CHECK(ptr_x.size(0) >= 1, "ptr_x must have at least 1 element...");
+TORCH_CHECK(ptr_y.size(0) >= 1, "ptr_y must have at least 1 element...");
 int batch_size = ptr_x_shape[0] - 1;
@@ PointToVoxel.cpp
+TORCH_CHECK(points.size(1) >= 3,
+    "points must have at least 3 coordinate columns (x, y, z)...");
@@ DynamicScatter.cpp
+TORCH_CHECK(num_voxels > 0, "num_voxels must be positive...");
@@ GraphSoftmax.cpp
+TORCH_CHECK(N > 0, "N must be positive...");
@@ CylinderQuery.cpp
+TORCH_CHECK(new_xyz.size(2) == 3, "new_xyz Coordinates...");
+TORCH_CHECK(xyz.size(2) == 3, "xyz Coordinates...");
+TORCH_CHECK(nsample > 0, "The value of nsample should be greater than 0.");
+TORCH_CHECK(nsample <= xyz.size(1), "The value of nsample...");
```

**审查要点**：适配层是 host tiling 的安全边界，不应只依赖 kernel 隐式处理非法输入。对每个传入 kernel 的维度、计数、索引上限和除数检查正值及可表示范围，并特别追踪有符号值到无符号字段的转换；同时核对属性名与 `op_host` 注册名是否一致。

<a id="case-15"></a>

### 15. points_in_box 与 dynamic_scatter 的安全整改

**提交依据**：`4ae19e1a31046a73fdf99aee26b54cade3aa5183`，2024-12-18，`!784 points_in_box 和 dynamic_scatter正反向 安全送检问题修复`（PR `!784`）。

**问题与修复**：修复覆盖 host tiling 和 Python/C++ 适配层：context、shape、platform、raw tiling buffer 等嵌套指针均可能为空；对齐后维度为 0 会导致除零；`maskNum`、`core_data`、`box_number` 需要 64 位承载，UB 可用空间为 0 时不能继续计算，Python 入口也必须拒绝空 tensor。

```diff
@@ dynamic_scatter host tiling
-uint32_t maskNum;
+uint64_t maskNum;
-uint32_t core_data;
+uint64_t core_data;
-uint32_t box_number;
+uint64_t box_number;
@@ tiling validation
+CHECK_NULLPTR(context);
+CHECK_NULLPTR(input_shape);
+CHECK_NULLPTR(platform);
+CHECK_NULLPTR(raw_tiling_data);
+CHECK(ub_available_size > 0);
@@ Python adapter
+TORCH_CHECK(input.numel() > 0, "input must be non-empty");
```

**审查要点**：逐层检查可能为空的 API 返回值，不能用父对象非空代替子对象非空。所有 UB、workspace、core/task 数量的乘法都要在扩大类型后计算；对齐、分块和空输入路径应单独验证，避免零值进入除法或循环边界。

<a id="case-16"></a>

### 16. assign_score_withk 的 32 位中间乘法溢出

**提交依据**：`15f4a1635cf2727071c2e2fdb8fb2cad0daf44c0`，2024-12-17，`!760 assign_score_withk算子正向安全整改，更改unint64数据类型，增加除零校验和空指针校验`（PR `!760`）。

**问题与修复**：`batchSize * numFeatures * npoint` 在 32 位中间表达式中可能先溢出，再写入更宽的 tiling 字段；同时 host input、context、raw tiling 和 UB 除零条件缺少校验。

```diff
-uint32_t total = batchSize * numFeatures * npoint;
+uint64_t total = static_cast<uint64_t>(batchSize) * numFeatures * npoint;
-uint32_t batchSize;
+uint64_t batchSize;
-uint32_t npoint;
+uint64_t npoint;
+CHECK_NULLPTR(context);
+CHECK_NULLPTR(input_shape);
+CHECK(ub_available_size > 0);
```

**审查要点**：把结果变量改成 `uint64_t` 不能修复已经发生的 32 位溢出，必须让第一个乘数进入宽类型后再连乘。相同规则适用于地址偏移、workspace、task 数量、stride 和序列化 tiling 字段。

<a id="case-17"></a>

### 17. HardVoxel 参数与数据布局不匹配

**提交依据**：`47128a1c7c6b89445c0e076c486beb4281b42826`，2026-01-28，`修复hardvoxel .view导致sort报错问题，同时添加max_points数值范围check`（PR `!1878`）。

**问题与修复**：适配层允许过大的 `max_points` 会使 kernel/UB 分配超出能力范围；`.view(at::kFloat)` 则把整数 tensor 的位模式重新解释成浮点值，导致 sort 输入语义错误。

```diff
+TORCH_CHECK(max_points > 0 && max_points <= MAX_POINTS,
+    "max_points is out of supported range");
-points.view(at::kFloat)
+points.to(at::kFloat)
```

**审查要点**：参数范围必须与 kernel 的 UB、循环上限和 tiling 表示能力一致；检查 reshape/view、cast 和 dtype 变换是否保持数值语义，尤其不能把“同字节宽度”误当成“同类型转换”。

<a id="case-18"></a>

### 18. grid_sampler2d 的适配层 fallback 阈值错误

**提交依据**：`5a7bef2d816bda7d6b3765f57a56814c7894c637`，2025-01-16，`!900 grid_sampler2d_v2 约束补充及bug修复`（PR `!900`）。

**问题与修复**：Python 适配层将 channel 大于 8 的输入错误地切换到 fallback，实际 kernel 支持上限为 128，造成适配层能力与 kernel 能力不一致。

```diff
-if input.size(1) > 8:
+if input.size(1) > 128:
```

**审查要点**：不要凭经验复制约束。逐项对照 Python 条件、C++ shape 检查、host tiling 字段和 kernel 循环/向量宽度，确认 fallback、拒绝条件与实际支持范围完全一致。

<a id="case-19"></a>

### 19. ModulatedDeformableConv2d 输出布局与反向输入布局不一致

**提交依据**：`009982395c7a786f00e8c764756d3c8feb714ba5`，2025-03-18，`!1114 fix modulated_deformable_conv2d bug`（PR `!1114`）。

**问题与修复**：C++ 适配层分配 output 的维度顺序与最终 permute 不匹配，`offset_output` 也遗漏 groups 维度；Python backward 按旧布局 permute grad，导致前向结果和反向梯度的布局契约不一致。

```diff
-at::empty({n, h_out, w_out, c_out}, input.options())
+at::empty({n, h_out, c_out, w_out}, input.options())
-at::empty({n, h_out, w_out, kh * kw * c_in}, input.options())
+at::empty({n, h_out, w_out, groups, kh * kw * c_in / groups}, input.options())
-output.permute({0, 3, 1, 2})
+output.permute({0, 2, 1, 3})
-grad_out.permute(0, 2, 3, 1)
+grad_out.permute(0, 2, 1, 3)
```

**审查要点**：将适配层、`EXEC_NPU_CMD`、kernel 期望的 layout、groups/deformable_groups 维度和 backward permute 作为一个整体核对。shape 数量相同不代表布局正确；应覆盖 groups > 1、非方形空间尺寸和前反向互相校验的场景。

## 补充案例（跨层、UT 与 golden）

本节案例不与上面按代码层划分的组别重叠，按"问题性质"独立成组。其中案例 21 位于 `arch35/` 外，属 Atlas A2 实现；在 Ascend 950 环境下若该算子无 arch35 目录（共用实现），本案例同样适用。

<a id="case-20"></a>

### 20. DCNv2 有符号/无符号混算导致下溢

**提交依据**：`bf1ff642afdd1e3776054c237136d473068df027`（2026-07-01，`fix the dcnV2 ops bug`，PR `!2112`）、`bda1a85d59663d3ed346def6307686fc7b885bdf`（stable 分支 backport）。stable patch-id：`b2f1e1d2c64d7958694bffa5823861a5905ebe03`。修改文件：`kernels/deformable_conv2d_v2/op_kernel/deformable_conv2d_v2.cpp`（98 增 113 删）。

**问题与修复**：缺陷发生在 `ProcessVector` 的全局位置计算。`hOutIdx`、`wOutIdx` 声明为 `int16_t`，而 `kH_ / 2`、`kW_ / 2` 是 `uint32_t` 常量。按 C++ 整型提升规则，`int16_t - uint32_t` 会先把左操作数转成 `uint32_t`，负结果（输出坐标小于卷积核半径时）下溢为一个接近 2^32 的巨大正数，再经 `Adds` 加到位置张量上，导致采样坐标全部错位、精度异常。修复在减法中显式 `static_cast<int32_t>`，让表达式在 32 位有符号域内计算。

该提交同时做了大量 `.clang-format` 风格调整（`template<bool>` → `template <bool>`、`const int32_t&` → `const int32_t &`、左花括号上提等），**这些是格式化改动，不是修复内容**，审查与引用时应只关注语义变化的那两行。

```diff
--- a/kernels/deformable_conv2d_v2/op_kernel/deformable_conv2d_v2.cpp
+++ b/kernels/deformable_conv2d_v2/op_kernel/deformable_conv2d_v2.cpp
@@ -399,8 +389,8 @@ __aicore__ inline void DeformableConv2dV2Kernel<modulated>::ProcessVector(uint32
     Adds(rightPosLocal_, leftPosLocal_, 1.0f, X_OFFSET_ALIGNED_SIZE);

     // global position
-    Adds(topPosLocal_, topPosLocal_, hOutIdx - kH_ / 2 + 0.0f, 2 * X_OFFSET_ALIGNED_SIZE);
-    Adds(leftPosLocal_, leftPosLocal_, wOutIdx - kW_ / 2 + 0.0f, 2 * X_OFFSET_ALIGNED_SIZE);
+    Adds(topPosLocal_, topPosLocal_, hOutIdx - static_cast<int32_t>(kH_ / 2) + 0.0f, 2 * X_OFFSET_ALIGNED_SIZE);
+    Adds(leftPosLocal_, leftPosLocal_, wOutIdx - static_cast<int32_t>(kW_ / 2) + 0.0f, 2 * X_OFFSET_ALIGNED_SIZE);

     // global Offset
     Muls(topPosLocal_, topPosLocal_, wOut_ + 0.0f, 2 * X_OFFSET_ALIGNED_SIZE);
```

**同类格式化改动（非修复内容，勿误引）**：

```diff
-template<bool modulated>
-__aicore__ inline void DeformableConv2dV2Kernel<modulated>::ProcessVector(uint32_t taskIdx)
-{
+template <bool modulated> __aicore__ inline void DeformableConv2dV2Kernel<modulated>::ProcessVector(uint32_t taskIdx) {
```

**审查要点**：查 offset、padding、stride、坐标换算等**混合类型表达式**，逐项确认最终计算类型；重点看 `int16_t`/`int32_t` 与 `uint32_t`/`size_t` 混算的减法。可用"负边界 + 元素宽度"构造用例：令输出坐标小于卷积核半径（例如 `kH_ = 3`、`hOutIdx = 0`），此时中间结果为 `-1`，修复前会变成 `4294967295`。注意 `+ 0.0f` 只影响后续 `Adds` 的浮点语义，**不能**阻止前面的无符号下溢——这是本案例最易误判之处。

<a id="case-21"></a>

### 21. dynamic_scatter 反向缺少 Vector 到 MTE3 同步

**提交依据**：`bccbe4430f11bae1248f013e80ce9eeb8f1f723c`（2026-07-02，`fix dynamic_scatter precision bug`，PR `!2128`）、`47d9c0565948837f3bcdc2270eacb871b2d15124`（stable 分支 backport，patch-id 相同）。stable patch-id：`bc32e96e4893400ff4a57d61d373975d5b11f17e`。修改文件：`kernels/dynamic_scatter/op_kernel/dynamic_scatter_grad_mean.h`。

> **架构归属**：该改动位于 `kernels/dynamic_scatter/op_kernel/`，**不在 `arch35/` 内**，因此按本案例库的约定属于 **Atlas A2** 实现。此处 `SetFlag/WaitFlag<HardEvent::V_MTE3>` 是跨流水同步，Atlas A2 / Ascend 950 共用实现时两套架构都需核对。若目标算子存在 `arch35/` 目录，仅以此判断 Ascend 950 专项是否适用。

**问题与修复**：`Compute()` 中 `Div` 由 **Vector** 流水产生 `pointGradLocal`（除法结果），随后 `CopyPointGradOut` 由 **MTE3** 流水把该 buffer 搬出到 GM。原实现两条流水之间**没有任何同步**：MTE3 可能在 `Div` 尚未写完整块时就发起搬运，搬出的是残缺数据 → 精度异常（该提交标题即 `precision bug`）。

修复在 `Div` 之后插入 `SetFlag<HardEvent::V_MTE3>(0)`，并在循环搬出之前插入配对的 `WaitFlag<HardEvent::V_MTE3>(0)`。

注意同步点的**位置**：`WaitFlag` 放在 `for` 循环**之前**（循环内只搬出、不再产生新的 Vector 结果），因此一对 Flag 覆盖整个循环；若把 `WaitFlag` 放进循环体内，第二轮起将没有对应的 `SetFlag` 而挂死。事件 ID 使用 `0`，而非结构体中其他位置使用的 `this->eventId*` 成员。

```diff
--- a/kernels/dynamic_scatter/op_kernel/dynamic_scatter_grad_mean.h
+++ b/kernels/dynamic_scatter/op_kernel/dynamic_scatter_grad_mean.h
@@ -47,6 +43,7 @@ class DynamicScatterGradMean : public DynamicScatterGradBase<T> {
             WaitFlag<HardEvent::S_V>(this->eventIdSToV);
             Duplicate(pointNumDupLocal, static_cast<T>(static_cast<int32_t>(this->pointNum)), this->featDimAligned);
             Div(pointGradLocal, voxelGradLocal, pointNumDupLocal, this->featDimAligned);
+            SetFlag<HardEvent::V_MTE3>(0);

             SetFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
             WaitFlag<HardEvent::S_MTE2>(this->eventIdSToMTE2);
@@ -54,6 +51,7 @@ class DynamicScatterGradMean : public DynamicScatterGradBase<T> {

             SetFlag<HardEvent::MTE2_S>(this->eventIdMte2ToS);
             WaitFlag<HardEvent::MTE2_S>(this->eventIdMte2ToS);
+            WaitFlag<HardEvent::V_MTE3>(0);
             for (uint32_t idx = 0; idx < this->pointNum; idx++) {
                 this->point_idx = argsortCoorLocal.GetValue(idx);
                 this->CopyPointGradOut(pointGradLocal);
```

**审查要点**：按"生产者 → 同步点 → 消费者"核对 V、MTE2、MTE3、S 四类流水的依赖。判别方法是看**同一条 buffer** 的写方与读方分别由哪条流水执行：写方 Vector、读方 MTE3 就必须有 `V_MTE3`；写方 MTE2、读方 Vector 就需要 `MTE2_V`，以此类推。常见的漏同步形态包括：跨流水的复用 buffer、循环外产生/循环内搬出、以及"上游已有同步"导致误以为覆盖了下游。该缺陷属于典型的 UT 难以稳定复现的精度问题，建议以代码级推导为主证据。

<a id="case-22"></a>

### 22. SparseConv3dGrad CPU golden 超大中间张量导致静默零梯度

**提交依据**：`07955e3e0c36f653cb33db286538d4a9ae4ff434`（`fix: rewrite sparse_conv3d_grad cpu golden function to avoid oom-induced silent zero gradients`）。修改文件：`tests/torch/test_sparse_conv3d_grad.py`（36 增 30 删）。

> **归属说明**：本案例修的是 **UT 的 CPU golden 参考实现**，不是 kernel。它列入案例库的意义在于：当 NPU 结果与 golden 不一致时，**必须先用同样的标准怀疑 golden 本身**，否则会把参考实现的缺陷误判为算子缺陷。

**问题与修复**：旧 golden 一次性构造 `img2col_mat`，形状为 `(out_length, k_size, in_channels)`，在 `out_length` 较大时中间张量极大。内存压力下部分写入静默失效（不报错、拿到零值），于是 `weight_grad = img2col_mat.reshape(...).T @ grad` 产出**恒为零的梯度**，看起来像"算子梯度全错"。修复改为按 kernel position 分组累加，把峰值内存从 `O(out_length × k_size × in_channels)` 降到 `O(M_k × in_channels)`。

同时修正两处索引缺陷：`% k_size` 与 `/ k_size` 的结果由 `.int()` 改为 `.long()`（`.int()` 在后续用作索引时可能截断/溢出），除法改为整除 `//` 以明确语义。

```diff
--- a/tests/torch/test_sparse_conv3d_grad.py
+++ b/tests/torch/test_sparse_conv3d_grad.py
@@ -1,6 +1,4 @@
-import torch_npu
-
-
-    def sparse_conv3d_grad_cpu(self, sorted_indices, indices_offset, features, weight, grad=None, benchmark="single_benchmark"):
+    def sparse_conv3d_grad_cpu(
+        self, sorted_indices, indices_offset, features, weight, grad=None, benchmark="single_benchmark"
+    ):
-        k_pos = (sorted_indices[indices_offset[0] : indices_offset[-1]] % k_size).int()
-        input_idx = (sorted_indices[indices_offset[0] : indices_offset[-1]] / k_size).int()
-
-        img2col_mat = torch.zeros(
-            (out_length, k_size, features.shape[-1]), device=features.device, dtype=features.dtype
-        )
-        img2col_mat[arange_idx, k_pos] = features[input_idx]
+        k_pos = (sorted_indices[indices_offset[0] : indices_offset[-1]] % k_size).long()
+        input_idx = (sorted_indices[indices_offset[0] : indices_offset[-1]] // k_size).long()
+
+        # 按 kernel position 分组计算，避免 (out_length, k_size * in_channels) 超大中间张量
+        weight_by_kp = weight.reshape(k_size, in_channels, out_channels)
+        weight_grad = torch.zeros(k_size, in_channels, out_channels, device=features.device, dtype=features.dtype)
+        feature_grad = torch.zeros_like(features)
+        arange_idx_long = arange_idx.long()
+
+        for kp in range(k_size):
+            mask = k_pos == kp
+            if not mask.any():
+                continue
+            ai_kp = arange_idx_long[mask]  # 对应 output voxel 的 index
+            ii_kp = input_idx[mask]        # 对应 input point 的 index
+            feat_kp = features[ii_kp]      # (Mk, in_channels)
+            grad_kp = grad[ai_kp]          # (Mk, out_channels)
+            # weight_grad[kp] += feat_kp.T @ grad_kp  -> (in_channels, out_channels)
+            weight_grad[kp] = feat_kp.T @ grad_kp
+            # feature_grad contribution: grad_kp @ weight[kp].T -> (Mk, in_channels)
+            sg_kp = grad_kp @ weight_by_kp[kp].T
+            feature_grad.scatter_add_(0, ii_kp.unsqueeze(1).expand(-1, in_channels), sg_kp)
+
-        # (out_num, k*k*k*cIn).T @ (out_num, cOut) = (k*k*k*cIn, cOut)
-        weight_grad = img2col_mat.reshape(out_length, -1).T @ grad
-
-        # (out_num, cOut) @ (k*k*k*cIn, cOut).T = (out_num, k*k*k*cIn)
-        img2col_feature_grad = grad @ weight.reshape(-1, out_channels).T
-
-        flat_index = arange_idx * k_size + k_pos
-        selected_grad = img2col_feature_grad.reshape(-1, in_channels)[flat_index]
-        feature_grad = torch.zeros_like(features, device=features.device, dtype=features.dtype)
```

**审查要点**：核对 golden 时重点看三件事——(1) 是否构造了与 `out_length`、`k_size`、`in_channels` 成正比的**超大中间张量**；(2) 索引计算是否用 `.int()`（应优先 `.long()`，避免大索引截断）；(3) 是否用 `/` 做整数除法（Python 中 `/` 产生浮点，应显式 `//`）。当 NPU 输出与 golden 的差异表现为**整块零值**而非数值偏差时，优先怀疑 golden 的静默失败，而不是直接判算子错。覆盖场景：大点数、非连续索引、fp16。

<a id="case-23"></a>

### 23. BEVPoolV3 depth=None 的 channel/layout 契约错误

**提交依据**：`dc10419b9657a39c1182d72cab069efecc84d121`（`fix: fix bev_pool_v3 depth-none golden and unify channel index to last dim`）。修改文件：`kernels/bev_pool_v3/op_host/bev_pool_v3.cpp`、`mx_driving/csrc/BEVPool.cpp`、`mx_driving/ops/bev_pool_v3.py`、`mx_driving/_C/__init__.pyi`、`tests/torch/test_bev_pool_v3.py`（合计 163 增 234 删）。

**问题与修复**：当 `depth is None` 时，输入 feature 的**通道维不再固定在 1 或 4**，但实现仍用硬编码常量取通道数：

```cpp
constexpr int32_t CHANNEL_IDX = 1;            // depth 存在时
constexpr int32_t CHANNEL_IDX_WITH_DEPTH = 4; // depth 为 None 时
```

`depth=None` 下真实布局为 `(B, N, C, H, W)`，通道维是 **最后一维**（`dim = -1`），而 `CHANNEL_IDX = 1` 取到的是 `N`。通道数取错会连带影响 `avgRankNum` 的 UB 分配计算，进而导致读越界或精度异常。修复统一改为按最后一维取值：

```diff
--- a/kernels/bev_pool_v3/op_host/bev_pool_v3.cpp
+++ b/kernels/bev_pool_v3/op_host/bev_pool_v3.cpp
@@
-constexpr int32_t CHANNEL_IDX = 1;
-constexpr int32_t CHANNEL_IDX_WITH_DEPTH = 4;
@@ TilingForBEVPoolV3
-    auto channel = featShape->GetOriginShape().GetDim(withDepth ? CHANNEL_IDX_WITH_DEPTH : CHANNEL_IDX);
+    auto channel = featShape->GetOriginShape().GetDim(featShape->GetOriginShape().GetDimNum() - 1);
@@
-    uint64_t avgRankNum = withDepth ?
-                         RANK_NUM_PER_TASK :
-                         (ubSize - RESERVE_UB) / (sizeof(float) * (channel + 1) * 2) / ONE_BLK_SIZE * ONE_BLK_SIZE;
+    uint64_t avgRankNum = withDepth
+        ? RANK_NUM_PER_TASK
+        : (ubSize - RESERVE_UB) / (sizeof(float) * (channel + 1) * 2) / ONE_BLK_SIZE * ONE_BLK_SIZE;
```

Python 侧 `depth=None` 分支补上 layout 变换（把通道维 permute 到最后再转连续），与 kernel 的"通道在最后一维"约定对齐：

```diff
--- a/mx_driving/ops/bev_pool_v3.py
+++ b/mx_driving/ops/bev_pool_v3.py
@@
-        feat = feat.contiguous()
+        out = out.permute(0, 4, 1, 2, 3).contiguous()
```

**审查要点**：把 Python、C++ 适配层、`_C`、host tiling、kernel、UT golden 的**维度约定逐项对齐**，重点检查"硬编码维度索引"（`CHANNEL_IDX = 1/4` 这类常量）是否在某个分支下失效。判别信号：同一语义量在不同层用不同的 dim 常量表达。shape 的**元素个数相同不代表布局正确**——本案例中 `depth=None` 与 `depth` 存在两条路径，必须分别核对。覆盖场景：`depth=None` 与有 `depth` 两条路径、前反向配对、二维 ranks 到线性索引的转换。

<a id="case-24"></a>

### 24. dynamic_scatter UT 参考分支与约束不一致

**提交依据**：`71228284c8eecb96c15efbee136566f0964be5a3`（`fix dynamic_scatter ut bug`）。修改文件：`tests/torch/test_npu_dynamic_scatter.py`（13 增 15 删）。

> **重要区分**：这是 **UT 修复**，不是内核同步修复。案例 21 修的是同算子的 kernel 同步问题，两者**互相独立**，不要因为算子名相同就合并引用。本案例的价值在于：当 UT 失败时，先判断是**被测代码错**还是**测试参考错**。

**问题与修复**：测试的参考实现中存在一个与算子坐标约束**不一致的分支**——它在首元素坐标小于 0 时丢弃首个元素，并整体左移 `coors_map`：

```python
if out_coors[0][0].lt(0):
    out_coors = out_coors.slice(0, 1)
    reduce_count = reduce_count.slice(0, 1)
    coors_map = coors_map - 1
```

该分支假设"第一个体素总是填充用的无效坐标"，但算子的实际约束并非如此。残留这个分支会使参考结果与算子结果系统性错位，表现为无谓的精度失败。修复删除该分支，并清理不再使用的 `unittest`、`numpy`、`torch_npu` 导入与多余空行（顺带统一了换行格式）。

```diff
--- a/tests/torch/test_npu_dynamic_scatter.py
+++ b/tests/torch/test_npu_dynamic_scatter.py
@@
-import unittest
-
-import numpy as np
-import torch_npu
-from data_cache import golden_data_cache
 import mx_driving.point, mx_driving._C
@@
-        out_coors, coors_map, reduce_count = clean_coors.unique(dim=0, sorted=True, return_inverse=True,
-                                                                return_counts=True)
+        out_coors, coors_map, reduce_count = clean_coors.unique(
+            dim=0, sorted=True, return_inverse=True, return_counts=True
+        )
-        if out_coors[0][0].lt(0):
-            out_coors = out_coors.slice(0, 1)
-            reduce_count = reduce_count.slice(0, 1)
-            coors_map = coors_map - 1
-        return (output_feats.cpu().numpy(), output_coors.cpu().numpy()), (output_feats2.cpu().numpy(), output_coors2.cpu().numpy())
+        return (output_feats.cpu().numpy(), output_coors.cpu().numpy()), (
+            output_feats2.cpu().numpy(),
+            output_coors2.cpu().numpy(),
+        )
@@
-        output_feats, _, _ = DynamicScatterFunction.backward(ctx, torch.ones_like(output_feats), torch.ones_like(output_coors))
+        output_feats, _, _ = DynamicScatterFunction.backward(
+            ctx, torch.ones_like(output_feats), torch.ones_like(output_coors)
+        )
```

**审查要点**：审 UT 时先确认**参考实现与算子契约一致**，再怀疑算子。重点检查这类"防御性特判"分支——它们往往是为兼容某个历史行为而写，算子契约变更后会变成错误来源。判别信号：参考实现中存在 `if <首元素>.lt(0)`、丢弃首个元素、整体平移索引等**改变数据对应关系**的逻辑。修复 UT 时不要连带修改内核，也不要把 UT 修复写进内核同步结论。

## 如何沉淀新案例

仅在用户要求维护案例库时新增或更新条目。沿用“提交依据、问题与修复、关键 diff、审查要点”的结构，说明触发条件、受影响层及架构边界；记录完整 hash、日期、原始标题、PR（如有）和修改文件。跨分支合并保留全部原始 hash，并注明 patch-id 相同或逻辑等价的依据。同步更新目录，不用一句经验总结替换代码级证据。
