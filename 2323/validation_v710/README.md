# 2323 V7.10 验证与优化记录

日期：2026-12-11，Asia/Shanghai。基线为 V7.9（用户报告 CANNJudge 50/50 PASS、53.78 分）。本轮只处理 2323。

## 分析来源与取舍

参考用户提供的 [Gemini 分析](https://share.gemini.google/8VF1xlK1q6ra)，并重新核对本地 V7.9 源码和 hardware-summary.json。分享页记录 A1 通过但得分为 52.39，因此不合入其扩大 2 KiB 分核 / NLast 门槛的修改，也不合入曾伴随 RE 的 DataCopy 切换。

实际选择两个方向：

1. 补足 1 B / 奇数 run 的向量重排路径，解决现有 61–309 μs 的碎片搬运慢例。
2. 在独立实验中处理 Rect 留下的少量整行，以及每核首尾残行的短段写回。

Gemini 的预计分数和预计耗时没有当作实测。Test 4 的私有输入仍然未知；A/A1 对照不能定位到五处 DataCopy 中的具体故障指令。

## 实现

### 字节 Cast + Gather，独立 key=10

- 仅接管 128 B–16 KiB、coalesced rank 2–16、奇数且小于 32 B 的 run；保留原有便宜的小 DMA 及已测快的字节矩形路径。
- 将原始 payload 按 uint8 解释，`Cast` 为 0–255 的精确 half 整数；以 16-bit Gather 搬运这些 half 的位模式，再 `Cast` 回原字节。INT8 的负数位模式同样完整保留。
- 对对齐的小整数种子使用偏移扩展；其他布局使用已有范围内的精确向量商索引，LUT 源偏移按 widened half 的字节单位乘 2。
- 每次 Gather 不超过 8,192 个元素。整张量单核读写，运行时偏移无需跨核共享写入。
- 完整计算 input/output 字节缓冲、两份 half 缓冲、LUT 和可选索引 scratch 的 UB；预算不满足时走 V7.9 回退。
- 复用 CTDFlat 的 296 B 布局；CTDCompact 仍为 64 B。模板位宽仍为 4，增加到 11 路 Key，队列模板容量仍为 1。

所用转换类型和模式按 [CANN Cast API 的 A2 产品类型表](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0073.html)核对，并经过本轮真实 CANN 9.1.0 编译及 INT8/UINT8 板上检查。

### Rect：单独验证整行与尾部压实

- Rect 的 32 B tile 候选允许至少 1 个完整输出行，RectRange 的尾部整行不再因不足 4 行落回 Pack。
- 对 2/4/8 B 且切片边界落在完整 run 上的首尾残行，复用 Rect 已预留的 in/out/LUT，把 stride-32 的 UB 数据 Gather 成连续输出，分块写回。
- 块长受已有 Rect 输入容量约束，没有新增 UB；不完整 run 和字节尾部继续原回退。
- 同一 LUT 会在 Band 和尾部路径之间切换；使用 V→S / S→V 同步保护标量改表，尾部表只生成一次并复用多个 chunk。

没有 WordTile、uint16/uint32 TransDataTo5HD、队列模板扩容或 512 B 写入所有权放宽。

## 已完成的分阶段验证

### 本地

`g++ -O3 -std=c++17`：字节、Rect 整行、Rect 尾部三个候选分别通过 **13,988 / 13,988** 用例；包含 V7.9 的 11,560 例及新增 2,428 个字节例，新 key 命中 2,458 例。

保留 1,310,720 次索引商检查；新增 INT8/UINT8、逐字节 0–255 ramp、奇数特征宽度、高维、Gather/大小阈值、0/1/32/511 B 偏移和 32 KiB UB。观测最大 UB 192,512 B、DMA blockCount 4,095。

[local-results.txt](local-results.txt) 中 host_us / sim910b_us 是软件时间或估算，不是板上性能。可复用程序与严格模拟头见 [regression-suite.zip](regression-suite.zip)。

### 真机：字节方案

实例实际为 Ascend 910B4 / CANN 9.1.0。原生构建通过；V7.9 和字节候选各两轮 500 形状均零失败。额外 **328 个 INT8/UINT8** 用例使用全部字节值 ramp，覆盖 511 B 偏移、奇数 run、高维与 Gather 边界，全部通过。

两版本按 A/B/A/B 顺序执行。每轮每形状 15 次去掉前 5 次，两轮剩余 20 个样本取中位数；500 形状几何平均加速 **1.150252×**。

| 形状，UINT8 且无偏移 | 本轮 V7.9 μs | 字节候选 μs |
| --- | ---: | ---: |
| 13×65 | 61.1715 | 2.9500 |
| [3,17,19]，末两轴交换 | 70.8610 | 3.3800 |
| NHWC C12，p3 | 107.9225 | 4.0500 |
| NHWC C24，p3 | 199.5040 | 6.2000 |
| 5×819 | 309.3565 | 6.4400 |
| 5×820 | 222.3445 | 6.4105 |

存在少数小幅变慢记录，包括未改路径的波动；没有宣称所有形状都提速。完整逐形状数据在硬件汇总中保留。

### 真机：只放开 Rect 整行

相对字节候选，另做 A/B/A/B，各两轮 500 形状零失败，几何平均加速 **1.036851×**。

| 形状 | 字节候选 μs | 加 Rect 整行 μs |
| --- | ---: | ---: |
| 512×512 FP32，偏移 32 B | 138.843 | 87.661 |
| 512×512 INT64，偏移 32 B | 112.502 | 70.032 |
| 257×131 INT64，偏移 32 B | 60.451 | 29.721 |

## 最终验证与交付

最终合并字节路径、Rect 整行及尾部压实的版本，原生构建通过；与 V7.9 再做 A/B/A/B，各两轮 500 形状均零失败，几何平均加速 **1.311768×**。

| 最终形状 | 本轮 V7.9 μs | V7.10 μs |
| --- | ---: | ---: |
| 13×65 UINT8 | 61.2215 | 3.1200 |
| 5×819 UINT8 | 309.3760 | 6.5505 |
| NHWC C24 p3 UINT8 | 199.5240 | 6.2200 |
| 512×512 FP32，偏移 32 B | 138.4325 | 14.4100 |
| 512×512 INT64，偏移 32 B | 112.7020 | 15.6100 |
| 257×131 INT64，偏移 32 B | 62.3110 | 7.6700 |
| 512×512 FP32，无偏移 | 8.6400 | 8.1300 |

最终源码还通过 480 压力、40 偏移、34 Gather 复现边界、60 宽矩阵短行和 328 个新字节例。加上两轮 500 主集，**1,942 次候选用例执行全部通过**，输出字节精确、输入不变、GM guard 完整。此数不包含基线执行，也不混入前两个实验候选的执行次数。

少数小形状有回退，例如 `run_17x6x8_dt4_off32`：2.51→2.92 μs；`nhwc_c80_p2_dt4_off0`：4.46→4.82 μs。完整 500 行对比、阶段结果及源码逐文件 SHA 见 [hardware-summary.json](hardware-summary.json)。原始每轮样本、补充用例、驱动和构建日志封存在 [hardware-evidence.zip](hardware-evidence.zip)，139,927 B，SHA-256 `771339b7032b92f3d8147f9aefe9514b300a6919dc1258026ed6b550f0a61df4`。

**提交包**：[ConfusionTransposeD_2323_v7.10.zip](../ConfusionTransposeD_2323_v7.10.zip)，**54,147 B**，严格 38 个 baseline 常规文件、纯 LF、末尾 LF、CRC 通过。

```text
SHA-256: 92bd40029beed4d5ad2ecbd2ff5bff8e30626fbf6c8619cd9766e820e909e865
```

修改 6 个 baseline 文件：Host tiling、kernel.cpp、kernel.h、tiling_key.h、Host UT 和 kernel UT；没有更改 tiling data ABI、构建脚本或 CMake。当前本地源码、ZIP 与最终真机源码逐文件一致。[package.json](package.json)记录清单指纹及其计算格式。

V7.10 的 **CANNJudge 状态为 Pending**，未提交网站；没有将板上通过或 1.312× 基准提升当作 Judge 全过或分数预测。

## 下一步

1. 提交这个精确 ZIP 并观察 Test 1–5 和隐藏点结果；保留 V7.9 的 53.78 分基线包。
2. 调查小形状约 0.2–0.4 μs 的回退，对未改执行路径先做交错重复和原生 ELF 比较，不直接归因于寄存器压力。
3. C80 p2 的实际 run 为 80 B，与 `t.run == 1` 的 16–31 行排除条件不同；应比较 V7.8 行紧凑 Gather 与 V7.9 小 DMA 的真实分派，避免照搬错误归因。
4. 如继续扩大字节路径到更大张量，应独立验证按所有权分块及完整 UB，不直接把当前 16 KiB 门槛改成 128 KiB。

复用本地回归：解开 regression-suite.zip，在同目录放入当前 code/，运行 `g++ -O3 -std=c++17 -I. -Imock_inc -Icode -Icode/op_kernel regression.cpp -o regression.exe`。Windows 使用 `C:/msys64/ucrt64/bin/g++.exe`，并把其目录加入 PATH。临时文件不要放入提交用 code/。

原始板上目录：`/workspace/ctd_v710_hw/`。构建、字节、Rect 整行和尾部实验分别保留独立目录及日志；SSH 连接信息不写入归档。
