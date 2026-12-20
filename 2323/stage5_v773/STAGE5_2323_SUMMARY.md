# 2323 Stage 5
复读 PBroutes.csv，1976 个合成组合。GRID 798（792 个多核在 off32 触发 CompactFallback），NLAST 586，STRIDED 408，COMPACT 70，SEED 54，FLAT 42，BYTE 14，ROW 4。没有 Batch，不能推算线上频率。例：256×257 u8 为 COMPACT，半精度为 GRID。

A 从 S3A 构建，Host 预计算不超过 128 元素的小转置字节索引，key14 两次读 DMA 加裸 Gather，u8 经 half 无损往返。key15 提前规划高 rank 网格，长连续段由 StreamRuns 分段搬运。静态 noinline 隔离重路径。A 限定二维 2B、512B 步长的偏移带，B 扩至步长为 512 倍数且不超过 65535、32B 对齐、多分片整除、完整平面、run≤4 的紧凑网格。

S2B 内核第 22、230、1185 行同时放开 STRIDED、5HD、GRID，272–274 行重算 active/back，315 行裁剪写回。没有 ID 2069432 的输入或异常栈，不能锁定具体 RE。新版本保留原始读取与 5HD 对齐条件。L=ceil((bias+total)/512)，内部切点 512 floor(iL/P)−bias，首尾 0 和 total。L≥P 且 total≥512P，内部切点严格递增且物理对齐。每个原始输出块只写与所属半开区间的交集，首尾单独裁剪，中间完整行批写。因此各核物理行互斥且输出无缺漏。

build.py --publish、verify.py。两包各 24848 例、1708989736 字节，模拟 UB 峰值 192512 B，包含 2–6 维全排列、两种顺序、四种类型、专项全部 256 个偶数偏移。A/B 偏移带分别命中 45/450 例，B 四个经典矩阵 off32 均 48 核。38 文件 LF、唯一注册、CRC、static noinline、CCE 预检通过。真机须验证 tiling DMA、同步与时延。
