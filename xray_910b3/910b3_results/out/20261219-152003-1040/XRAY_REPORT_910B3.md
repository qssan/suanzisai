# 910B3 阶段 1 · 三题硬件体检

20261219-152003-1040

时间单位 µs。设备列取同 kernel 和 key 最后最多 15 次的中位数，多个符号按样本数、时长选择主项，全部分组见 JSON。Host 包含准备、发射与同步。官方列仅列成功的同输入调用。探针只做 DMA 与标量置零。未观测填 —。

流水线为比例，可重叠。最大占比 ≥30% 才标主瓶颈，SYNC 需要显式计数。与同形状探针相差 ≤15% 或更快时标发射下限附近。Gap 用设备时间除以读写总量对应的带宽时间，默认用 16 MiB D2D 实测读写率，可设置 HBM_GBPS。

- 2323_V736/run.error compile.log
- 2323_V767/run.error compile.log
- 2326_V57A/run.error compile.log
- 2326_V61A/run.error compile.log
- 2327_probe/run.error compile.log
- 2327_v57_01/run.error compile.log
- 2327_v58_01/run.error compile.log

## 分桶结果
仅统计校验通过且有硬件时间的用例，各桶单列。
| 版本 | 桶 | 例数 | 设备中位数 |
| --- | --- | --- | --- |

## 逐例观测

| 版本 | 用例 | 桶 | 校验 | 设备 | host | 官方 | D2D | sync | 64B发射代理 | roof | Gap | block | key | scalar | vec | mte2 | mte3 | I$miss | UB读GB/s | UB写GB/s | 推断 | kernel | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## ELF 与显式栈分配
栈列为反汇编可见分配量之和。分支可能重复计入，不能证明 GM 溢出。无符号大小时列地址跨度估算。完整文件与符号见 JSON。
