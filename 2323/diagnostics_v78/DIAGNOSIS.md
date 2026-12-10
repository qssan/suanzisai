# 2323 V7.8 指令与流水诊断

2026-12-10，Asia/Shanghai。只诊断 ConfusionTransposeD；未修改算子源码、提交 ZIP、其他题目或自动化。

结论：当前有两类不同的瓶颈。奇数行、高维及未对齐回退主要受碎片 DMA 限制；规则大矩阵则值得优先消除设备端选块计算。不能统一归因为寄存器溢出、向量 Gather 或队列模板深度。

## 证据来源与限制

- SSH 实例实际为 Ascend **910B4**，CANN **9.1.0**。此前记录的板卡整体 Health=Alarm、chip Health=OK 仍应作为该实例测量的背景；没有本轮 910B3 测量。
- 使用上轮同一 V7.8 的两次真实 500-case profiling：每形状每轮 15 次调用，去掉前 5 次，以下各字段分别取剩余 20 个样本的中位数。
- 本轮新增三次 **Ascend910B4 模型**的 `msprof op simulator`：5D INT64、512×512 FP32、7×20×64 FP32。指令计数仅指 `core0.veccore0`，不是全芯片合计。仿真耗时分别约 3.76 / 9.31 / 25.66 μs，不能替代真实板卡的 6.47 / 8.29 / 107.51 μs。
- 当前 CANN `llvm-objdump -d -l -C` 输出为 `<not available>`；指定 CPU / AI Core 模式也未得到可读 mnemonic，原因未查明。因此 `*-executed.asm` 是仿真器对**已执行 PC**的解码与操作数记录，不是完整静态控制流反汇编。未执行分支不在文件内。原始 `.o` 没有 DWARF 行号，未声称获得逐源码行热点。
- [真实编译产物](v78-fp32.o)、[ELF 比较](elfstats.json)、[11 种 dtype 比较](all-dtype-comparison.json)、[硬件流水](pipelines.json)、[执行指令统计](instructions.json) 和 [原始诊断包](diagnostics-v78.zip) 均已落盘。原始远端目录为 `/workspace/ctd_v78_hw/disasm78/`。

流水比率可能重叠，不能直接相加为总耗时；这里使用各 CSV 字段本身的中位数。[CANN 流水指标说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/devaids/Profiling/atlasprofiling_16_0011.html)

## 真实板卡上的瓶颈分类

| 形状 / dtype | 总耗时 μs | Scalar | Vector | MTE2 | MTE3 | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [7,20,64] → [7,64,20], FP32 | 107.513 | 2.45% | 约 0% | 50.15% | 66.50% | 碎片 DMA，非标量计算主导 |
| [257,131] 转置，FP32 | 29.180 | 11.80% | 2.20% | 54.50% | 62.35% | 奇数矩阵搬运 |
| 256×256 FP16，GM bias 32 B | 28.091 | 11.80% | 3.15% | 25.55% | 76.90% | 未对齐回退的输出搬运 |
| [2,3,4,5,7], perm [4,2,0,3,1], INT64 | 6.470 | 24.30% | 7.35% | 5.95% | 67.05% | 行尾补齐后的短段写回 |
| 512×512 FP32 | 8.290 | 51.35% | 17.40% | 34.60% | 4.70% | 选块、地址与初始化标量开销 |
| 32×32 FP32 | 3.000 | 57.20% | 12.80% | 13.95% | 6.20% | 固定初始化成本值得处理 |

这些是已知测试形状；CANNJudge Test 2 / Test 4 的私有输入仍然未知，不能将上述形状直接认作这两个测试点。

## 1. 最慢的 7×20×64：先改变搬运方式

源码 `SelectGrid` 的 span 从 8 开始倍增。此形状 run=4 B、最内层输出宽 20，step=80 B，没有合法的 `span*run` 满足整除及对齐条件；`ConfigureRect` 又要求 rows≥32，所以落入 `CopyRange/Pack`。

仿真 core0 执行 49 次数据 MTE2 指令、2 次数据 MTE3 指令，**零 VGATHER**；另有一次参数初始化搬运。实际板卡 Scalar 只有约 2.40 μs，单改除法无法解释或消除 107.51 μs 的总耗时。

```text
PC 0x11312b1c  MOV_SRC_TO_DST_ALIGN  MTE2  call_count=40
  Src:OUT,Dst:UB,... XM=0x40380, XT=0x1300000000, Dtype:B8
PC 0x11312b98  MOV_SRC_TO_DST_ALIGN  MTE2  call_count=9
PC 0x11312654  MOV_SRC_TO_DST_ALIGN  MTE3  call_count=2
```

以上 PC 是仿真运行时地址；重复 PC 的操作数快照不代表每次迭代的参数都相同。[完整执行路径](v78-batch20-executed.asm)，[每 PC 动态计数](v78-batch20-instr_exe.csv)。

下一步优先实验：让 rows<32 的此类形状使用受完整 UB 预算约束的 Gather tile，而非逐 run 打包。单核整张方案的预算为 input 35,840 B + output 43,008 B + LUT 43,008 B = **121,856 B**，低于 188 KiB；当前被 16 KiB 阈值挡住。仅预算成立不等于已经证明更快；须单独 A/B，并显式保持单核输出所有权、4,095 DMA 上限和低 UB 回退。更大形状再考虑按所有权区间分块。

## 2. 5D INT64：行紧凑仍有 280 个短输出段

此形状 total=6,720 B，run=8 B，最内层输出 extent=3。因此 rowBytes=24 B、rowPitch=32 B、outerCount=280。现有代码只发起一次输出 DataCopyPad API，但该描述符仍包含 **280 个 24 B 数据段**，不能等同于一条连续大 burst。

实际 MTE3 时间中位数约 **3.984 μs**，Scalar 约 1.455 μs，Vector 约 0.440 μs。

```text
0x112f915c: 0x802300ca VGATHER  XD:X17=0x1a40, XN:X16=0x3d40,
                               XT:X1=0x2300000800000000, Dtype:B32
0x112f97c4: 0x6bf6110c MOV_SRC_TO_DST_ALIGN  Src:UB,Dst:OUT,
                               XN:X1=0x1a40, XM:X2=0x181180, XT:X3=0
```

对应 [完整执行路径](v78-flat5d-executed.asm) 和 [指令 CSV](v78-flat5d-instr_exe.csv)。可读操作数来自 trace，描述符段长/段数由同一已核对源码的 rowBytes/outerCount 确定。

仿真计数：1 次 VGATHER、9 次 VADDS、21 次 BAR、8 次 U64 DIV。DIV 合计 160 模型周期，不支持把主要优化预算花在这 8 次除法上。末尾 `BAR PIPE:ALL` 的等待也不能直接算成纯屏障开销；其间可能在等待先前的输出完成。

下一步优先实验：将最终结果进一步压成连续 UB 输出后整段写回；候选包括多轴合并的紧凑 LUT，或仅在短行场景增加一次向量压紧。需要比较额外索引/第二次 Gather 的成本，不能直接删掉行尾 padding：`RepeatOffsets` 的向量起址仍必须对齐。

## 3. 512×512：主要除法发生在搬运之前

仿真 core0 共执行 **99 DIV、35 REM**，DIV 合计 1,980 模型周期。对 `instr_popped_log.dump` 的发射顺序再核对：99 DIV、35 REM 均位于首次数据 `MOV_SRC_TO_DST_ALIGN MTE2` 之前；之后为 0/0。该 core 只观察到一次数据读、一次 Gather、一次数据写。

```text
0x114fbb3c: 0x00658805 DIV dtype:U64, XD:X18=0x10,
                          XN:X24=0x200, XM:X16=0x20
0x114fbbe0: 0x004e7505 DIV dtype:U64, XD:X7=0x800,
                          XN:X7=0x100000, XM:X10=0x200
0x114fccbc: ... MOV_SRC_TO_DST_ALIGN Src:OUT,Dst:UB
```

对应 [执行路径](v78-grid512-executed.asm) 和 [指令 CSV](v78-grid512-instr_exe.csv)。这支持优先将 `SelectGrid` 搜索/代价模型及相关参数准备移到 Host；把“内层 part 取模”作为这一个形状的主要瓶颈并不准确。Host 预选后仍须保留设备端 GM 指针对齐/512 B 所有权检查与原回退。独立 Grid tiling/key 可作为下一轮改动，CTDCompact 的 64 B ABI 继续保留。

## 4. 当前没有证据要求扩大队列模板深度

对全部 **11 种 dtype** 的原生 ELF 函数段做比较：V7.8 的 key **0、2、3** 与 V7.6 对应机器码逐字节相同。只有 key=1 因新 Gather 路径改变。FP32 代表对象的函数尺寸如下：

| key | V7.6 bytes | V7.7 bytes | V7.8 bytes |
| --- | ---: | ---: | ---: |
| 0 | 9,972 | 12,960 | 9,972 |
| 1 | 21,948 | 24,868 | 24,864 |
| 2 | 21,760 | 24,524 | 21,760 |
| 3 | 6,468 | 9,344 | 6,468 |

因此，不能把 V7.8 key=2/3 相对 V7.6 的测量差异解释为“本轮新增代码导致新 spill”。这不等于排除了原路径里已有的 spill。四个版本的 `.ascend.stack.size.record` 均记录每核 32 KiB，单凭该固定记录或 LDP/STP 数量不能判断实际寄存器溢出；tiling 结构复制、TPipe 状态等也产生标量访存。

同理，一个观测 core 只有一次数据读写时，没有两轮稳定迭代可用于判断乒乓交替；事件编号相同也不能单独证明双缓冲失效。本轮保留 TQue/TQueBind 模板容量 1，不引入 WordTile 或 uint16/uint32 TransDataTo5HD。

## 推荐执行顺序

1. 先消除短行/奇数维回退的碎片 DMA，重点是 7×20×64 和 5D INT64；分别做小范围 A/B，再跑完整回归。
2. 将规则 Grid 的选块计算移到 Host，保持运行时未对齐 GM 回退；用 512×512 检验标量时间是否下降。
3. 再优化小张量初始化与确实处于热点的除法、屏障。队列模板深度调整没有得到本次证据支持。

本轮只写诊断文件和优化日志；没有生成新提交版本。`2323/code/` 仍为 38 个 LF 文件，V7.8 提交包仍为 49,549 B，SHA-256 `722fb2069d758e5fdd43781a2275df3498a76087294bf34072008cfd6bc84faf`。诊断原始包为 123,767 B，SHA-256 `8b8c3304baade1c3cf91a87c014c4a8d2dd562ae235107cfd38100faebd497ec`。见 [完整性记录](integrity.json)。
