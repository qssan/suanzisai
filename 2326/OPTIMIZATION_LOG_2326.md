# 2326 LayerNormV3 优化日志（Atlas A2 / Ascend 910B）

> 赛道：第十一届华为 ICT 大赛｜昇腾 AI 算子开发赛道（决赛）｜题目 `2326 LayerNormV3`
> 硬件平台：Atlas A2 / Ascend 910B（48 AIV，物理 UB 192 KB，CANN 9.1.0 `aarch64-linux`）
> 参赛队伍：`南科启明`（`swqj860674`）｜截止时间：`2026/12/28 23:59:00`

---

## 一、CANNJudge 实机提交成绩演进

- **TBest 参考（测试点 1–5）**：`3.57 us / 3.58 us / 4.28 us / 3.56 us / 4.11 us`

| 版本 | 状态 | 总分（50点） | 排名 | T1 (FP32) | T2 (FP16) | T3 (BF16) | T4 (FP32 scalar) | T5 (BF16 scalar) | 核心改动与实机结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `V46B_FASTTILING_BF16X2_48C` | 50/50 PASS | 55.35 | 131 | 4.12 us | 4.22 us | 10.68 us | 4.14 us | 12.89 us | 48 核直写 + FastTiling + BF16 向量转置 |
| `V47_64BTILING_TINYMC_BF16_48C` | 50/50 PASS | 55.64 | 130 | 4.23 us | 4.27 us | 9.36 us | 4.49 us | 11.24 us | 新增 `Tiny` / `TinyBf16` 轻量核，T3/T5 显著提速（+0.29 分） |
| `V48_ULTRAFAST_SLIM_48C` | 50/50 PASS | 54.71 | 139 | 4.13 us | 4.42 us | 9.39 us | 4.32 us | 11.69 us | 独立 `LayerNormV3Fast<T>` 单核 `Tiny` 反而拖慢隐藏点（-0.93 分） |
| `V49_TURBO_174KB_SR2K_TINY256` | Hidden WA | — | — | 4.21 us | 4.19 us | 9.40 us | 4.19 us | 11.05 us | T1–T5 全 0.00% PASS 且快 0.55 us，但隐藏点因 BF16 UB 溢出与 `SplitReductionD` WAR 冒险 WA |
| **`V50_TURBO_SAFE172KB_SR2K_TINY256`** | **50/50 PASS** | **56.81 (BEST)** | **128** | **4.24 us** | **4.14 us** | **9.53 us** | **4.24 us** | **10.75 us** | **修复 BF16 `maxBatchRows=64`（<=161.8 KB）与 `SplitReductionD` `PIPE_V` 屏障，刷新最高分（+1.17 分）** |
| `V51_TURBO_SRPREF_TINYBF16_128` | Hidden WA | — | — | 4.21 us | 4.20 us | 9.41 us | 4.17 us | 11.01 us | 尝试 `SplitReductionD` Phase-1 预取 + `TinyBf16` 扩到 `width<=128`，触发隐藏点 WA |
| `V52_TURBO_SRPREF_ONLY` | 50/50 PASS | 54.78 | 145 | 4.39 us | 4.38 us | 9.67 us | 4.32 us | 11.01 us | 二分定位：回退 `TinyBf16` 到 `width<=64` 后 50/50 PASS，证实 Phase-1 预取拖慢 `SyncAll`（-2.03 分） |

> **V50 得分解构**：T1–T5 得分率 `84.2% / 86.5% / 44.9% / 84.0% / 38.2%`（均值 `67.6%`）；隐藏点 T6–T50 均分 `55.6%`。

---

## 二、待提交队列（基于 V50 56.81 分构建，已完成全量离线验证）

### 1. `V53_TURBO_64BTILING_TINY512_CAP20K`（下一轮优先提交 #1）
- **改动**：
  1. Host 对 `SCH_MODE_5/6/7` 将 `raw->SetDataSize(64)` 缩至单条 64B Cacheline，匹配 Kernel `LoadFastTiling64`。
  2. `LayerNormV3Tiny<T>` 覆盖范围从 `width<=256` 扩至 **`width<=512`**（FP32 `tinyElemCap=12288`、FP16 `8192`，数学证明最坏 UB `<= 109.0 KB`）。
  3. `Batches` 单批上限提升：FP32 `20224`（最坏 UB `178.0 KB`）、纯 FP16 `15360`（最坏 UB `176.9 KB`；混合精度保持 `14848`）。
- **离线验证**：BiSheng CCE PASS｜O2 84/84 PASS｜ASan 84/84 PASS｜ASan 新路径 88/88 PASS（`maxUB=169.2 KB`）｜Fuzz 120/120 PASS（`maxUB=172.8 KB`）。

### 2. `V54_TURBO_BF16_WT_H18`（下一轮优先提交 #2，构建于 V53 之上）
- **改动（仅改 2 个文件：`op_host/layer_norm_v3_tiling.cpp`、`op_kernel/layer_norm_v3.h`）**：
  1. **T5 与标量参数零 HBM 停顿**：`LayerNormV3TinyBf16` 与 `Batches` 对标量 `gamma/beta` 改为 `MTE2 Load1D(..., 1U)` 进 UB，与 `input` 加载和 `idxI32` 构造并行，消除 `PIPE_S` 直接读 `__gm__` `GetValue(0)` 的 ~1.2 us 往返停顿（预计 T5 从 `10.75 us -> ~9.45 us`）。
  2. **Host 中等非 512B 对齐形去 `SyncAll`**：`dirGroupsFb >= 16` 免 `SyncAll` 直写阈值从 `256 KB` 放宽至 **`1 MB`**，`H18_128x700_fp32_tail` 从 `29.39 us -> 8.89 us`（**3.3× 提速**，UB `165.0 -> 53.9 KB`）。
  3. **`WideTiled` FP32/FP16/BF16 全面提速**：
     - Pass-1 `shift` 改为 `MTE2_S` 与 `CastToFp32` 重叠读取；`meanD/avg/var/sqrt/inv` 融合到 `PIPE_V`，单行跨流水同步 `VS` 从 **4 次降至 1 次**。
     - 未缓存 FP32 `wtTile` `8192 -> 10240`（最坏 UB `164.25 KB`，`WT2` 瓦片数 `5 -> 4`，`51.87 -> 49.89 us`），扩展 `VecRowSum` 支持 `128 < full <= 255` 无重叠折叠。
     - BF16 `maxCacheW` `24576 -> 32768`（最坏 UB `156.25 KB`，`WT7_48x32768_bf16` HBM 读盘 `3x -> 1x`，`2153.60 -> 2139.40 us`，`0.0e+00`）；未缓存超宽 BF16 改用 `Load1DAl`。
- **离线验证**：BiSheng CCE PASS｜O2 84/84 PASS（`Hidden13_sum` `-37.31 us`）｜ASan 84/84 PASS｜ASan 88/88 PASS｜Fuzz 120/120 PASS（`maxUB=172.8 KB`）。

---

## 三、核心架构速览（V53/V54）

| TilingKey (`SCH_MODE`) | 路由路径 | 适用场景 | 关键特性 |
| :--- | :--- | :--- | :--- |
| `SCH_MODE_5` | `LayerNormV3Tiny<float>` | 简单 FP32，`width<=512`，单批可装下 | 64B Tiling、单 Slab、零 `SyncAll`、全 `PIPE_V` |
| `SCH_MODE_6` | `LayerNormV3Tiny<half>` | 简单 FP16，`width<=512`，单批可装下 | 64B Tiling、输出复用 `x32` UB、零 `SyncAll` |
| `SCH_MODE_7` | `LayerNormV3TinyBf16` | 简单 BF16，`width<=64`，`rows<=64` | 64B Tiling、`Gather` 列转置逐列 BF16 舍入、`MTE2` 标量加载 |
| `SCH_MODE_1/2/3` | `Batches<T>` | 中大批量 FP32/FP16/BF16（`width<=2048` 或 `wideRow`） | 48 核 512B/32B 对齐直写、单批最高 20K/15K/10K |
| `SCH_MODE_4/0` | `SplitReductionD` / `WideTiled` / `RowVaryingVec` / 通用回退 | 少行超宽（`SplitReductionD`）、超宽多行（`WideTiled`）、行变参数（`RowVaryingVec`） | 跨核 D 维切分、Shifted One-Pass、BF16 32K UB 缓存 |

---

## 四、已证伪死胡同（切勿重试）

1. **多 `REGISTER_TILING_DEFAULT(...)`**：触发 `EB0500` 编译失败。
2. **`PINGPONG` 双缓冲**：实机 V44 掉分 `-1.38 pts`（UB 减半导致批次数翻倍，收益不如单缓冲大 batch）。
3. **`Reciprocal` / `Rsqrt` 替代 `Sqrt + Div`**：任意精度均会 WA（BF16 `11.46%` WA，FP32 `87.5%` WA）。
4. **非顺序 BF16 规约**：纯 FP32 `WholeReduceSum` 在 T3 实机 `61.46%` WA；`TREE_BF16` 树形舍入在 `4x48` 偏差 `6–36%`、`4x512` 偏差 `83–88%`。
5. **`PIPE_S` 标量 `GetValue()` 循环算 BF16**：V43 实机 T3 耗时 `20.13 us`，远慢于 `PIPE_V Gather` 的 `9.53 us`。
6. **`TinyBf16` 扩到 `width <= 128`**：V51 实机隐藏点 WA（V52 二分证实）。
7. **`SplitReductionD` Phase-1 在 `SyncAll<true>()` 前预取 `gamma/beta`**：V52 实机拖慢慢核到达栅栏，掉分 `-2.03 pts`。
8. **单核 `Tiny` / 独立 `LayerNormV3Fast<T>`**：V48 实机掉分 `-0.93 pts`。
9. **BF16 `Batches` 不限 `maxBatchRows = 64`**：在 `w=48..256` 触发 `254 KB > 192 KB` 物理 UB 溢出导致隐藏点 WA（V49 实机复盘）。
