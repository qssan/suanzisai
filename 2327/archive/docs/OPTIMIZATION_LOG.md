# 2327 MultilabelMarginLoss 优化日志（更新至 v42.0 离线合包）

> **目标平台**：Atlas A2 / Ascend 910B / CANN 9.1.0（第十一届华为 ICT 大赛昇腾 AI 算子开发赛道决赛）  
> **队伍**：南科启明 | **当前目标**：冲刺 80+ 分（Top 1 = 93 分，`TBest` Tests 1–5 = `3.58 / 3.49 / 3.56 / 3.56 / 3.56 us`）  
> **同步说明**：本次仅更新 `2327/docs/OPTIMIZATION_LOG.md`，不改动 `2327/code/`。

---

## 一、线上 CANNJudge 实测进展（50/50 PASS）

| 版本 | 线上状态 | 分数 | 排名 | Test 1 | Test 2 | Test 3 | Test 4 | Test 5 | 备注 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **TBest (Top 1)** | PASS | 93.00 | 1 | 3.58 us | 3.49 us | 3.56 us | 3.56 us | 3.56 us | 榜单参考基准 |
| `v31.0` | 50/50 PASS | 32.06 | 300 | 5.49 us | 5.24 us | 6.32 us | 5.76 us | 6.80 us | 早期稳态基线 |
| `v34.0` | 50/50 PASS | 31.91 | 306 | 5.56 us | 5.29 us | 6.19 us | 5.77 us | 6.83 us | 小幅波动 |
| `v35.0` | 50/50 PASS | 32.43 | 293 | 5.41 us | 5.33 us | 6.11 us | 5.78 us | 6.85 us | 正收益突破 |
| **`v36.0` (当前线上 PB)** | **50/50 PASS** | **32.61** | **291** | **5.43 us** | **5.09 us** | **6.16 us** | **5.68 us** | **6.75 us** | **当前回退基线 (`V36_C1`)** |

---

## 二、离线仿真总览（`v36.0` → `v42.0`）

所有离线候选版本均遵循**「单变量 A/B 验真 → 正交合包 → 双门禁 + 5x ASan 验收」**流程，峰值 UB 稳定锁定 **`127.56 KB`**（安全红线 `<= 140 KB`）。

| 版本 | 候选标识 | `GEOMEAN_SIM_US` | 相对上版 | 相对 `v36` | 峰值 UB | 状态 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `v36.0` | `V36_C1_SPLIT_ROWFAST_ZEROSTALL` | `16.3554` | — | — | `127.56 KB` | 线上 PB / 回退基线 |
| `v37.0` | `V37_C1` | `16.3420` | `-0.0134` | `-0.0134` | `127.56 KB` | 已废弃（`otherReg[64]` 潜在栈溢出） |
| `v38.0` | `V38_C1_ST18_EXACT256_OPT` | `16.3172` | `-0.0248` | `-0.0382` | `127.56 KB` | 双门禁 + 5x ASan PASS |
| `v39.0` | `V39_C1_ZEROSTALL_ODDC_SVOPT` | `16.2338` | `-0.0834` | `-0.1216` | `127.56 KB` | 双门禁 + 5x ASan PASS |
| `v40.0` | `V40_C1_PAR2TILE_ZEROSTALL` | `16.1754` | `-0.0584` | `-0.1800` | `127.56 KB` | 双门禁 + 5x ASan PASS |
| `v41.0` | `V41_C1_FUSED_SCAN_DIRECT_ACC` | `16.0554` | `-0.1200` | `-0.3000` | `127.56 KB` | 双门禁 + 5x ASan PASS |
| **`v42.0`** | **`V42_C1_MULTITILE_VECSUM_BATCH_OPT`** | **`16.0118`** | **`-0.0436`** | **`-0.3436`** | **`127.56 KB`** | **最新离线纪录（PASS）** |

---

## 三、逐版本单变量 A/B 与正交合包明细（`v38.0` – `v42.0`）

### 1. `v38.0` (`V38_C1_ST18_EXACT256_OPT`) — `16.3554 → 16.3172 us`
- **安全修复**：修复 `SmallTinyLoss::ExactRange` 中 `otherReg[64]` 潜在栈溢出，扩容为 `otherReg[256]`（彻底消除 `C=128/256` 场景风险）。
- **单变量正收益**：`RowFast` `sortThresh` 调整为 `18U`，`L1` 耗时 `132.17 → 125.33 us`。

### 2. `v39.0` (`V39_C1_ZEROSTALL_ODDC_SVOPT`) — `16.3172 → 16.2338 us`
合入 5 项正交优化（17 个 shape 提速，0 回退）：
- **`B1`**：odd-C 路径采用向量 `Duplicate` + 延迟 `V_S` 同步，消除标量停顿。
- **`D2`**：`EvalSortedRowVecCore` odd-C 利用 `1.0 - 1.0 = 0.0` 零额外屏障处理尾部元素。
- **`H1`**：条件跳过冗余 `S_V` 事件同步。
- **`H2`**：`size <= 256` 场景使用向量 mask 清零替代标量循环。
- **`H3`**：引入 `cntDirtyScalar` 标记，按需触发标量写回与同步。
- **关键收益**：`T2: 9.63→9.46`、`T3: 9.33→9.19`、`T5: 9.94→9.86`、`L1: 125.33→124.37`、`R3: 48.67→47.29`、`R4: 66.42→65.85 us`。

### 3. `v40.0` (`V40_C1_PAR2TILE_ZEROSTALL`) — `16.2338 → 16.1754 us`
合入 3 项正交优化：
- **`J1`**（单变量 `16.2291 us`）：`RunParHistIntraRow2Tile` 跳过 `h == 0` 的冗余 `rdA` 读取。
- **`J3`**（单变量 `16.2324 us`）：`EvalSortedRowVecCore` `!isTop` 分支改为标量取反 `-VecSum1D(...)`。
- **`J2`**：2-tile `TOP/BOT` 跨核并行归约，并保留无条件 Barrier 3 `SyncAll<true>()` 确保异构行宽零死锁。
- **关键收益**：`R6_8x8192: 52.14 → 45.95 us`（`R6 core: 39.94 → 30.55 us`），`4x16384: 225.03 → 224.09 us`。

### 4. `v41.0` (`V41_C1_FUSED_SCAN_DIRECT_ACC`) — `16.1754 → 16.0554 us`（`-0.1200 us`，23 shapes 提速，0 回退）
合入 3 项正交优化（仅修改 `code/op_kernel/multilabel_margin_loss.h`，`raw=5145`，`inlined Run()=13087`）：
- **`K1`**（单变量 `16.1093 us`）：融合锁步 `B`-block + `1U, B` 块级 `PrefixSum64Dual`，每条排序行节省 8–10 次 `PipeBarrier<PIPE_V>()`（`R1 BARR: 5280→4128`，`T5: 9.86→9.77`，`M5: 13.90→13.57`，`R3: 47.29→46.64`，`4x16384: 224.09→221.49 us`）。
- **`K2`**（单变量 `16.1369 us`）：`RowFast` `listComplete` 路径直接初始化 `acc/acc1` + `dualAcc >= 4U` + 奇数尾/mask 流水重叠（`T2: 9.46→9.35`，`W2: 15.81→15.51`，`H1: 10.45→10.24`，`L1: 124.37→122.28 us`）。
- **`K3b`**（单变量 `16.1597 us`）：`ProcessBatchChunk` `(base & 7) == 0` 向量 pad + `Brcb dt == 0` 直接初始化 + `allW1` `Brcb` 流水重叠 + `maxNumT >= 3U`（`T4: 10.87→10.79`，`M3: 20.71→20.49`，`M4: 18.66→18.46 us`）。
- **合包叠加**：`L1: 124.37 → 121.63 us`。

### 5. `v42.0` (`V42_C1_MULTITILE_VECSUM_BATCH_OPT`) — `16.0554 → 16.0118 us`（`-0.0436 us`）
合入 3 项正交优化（相对 `v41.0` 仅修改 `code/op_kernel/multilabel_margin_loss.h`，相对 `v36.0` 共涉及 `op_host/multilabel_margin_loss_tiling.cpp` 及 3 个 `op_kernel/` 文件）：
- **`L1c`**（单变量 `16.0268 us`）：`RowFastMultiTile` 4x `lbuf64` + Pass 2 逆序 tile 复用 `cnt`/`x`（严格保序 `S_V`）+ 2x 循环展开 + `acc` 直接初始化 + `Sub(1 - min)`。
  - `U1_2x6144`: `15.03 → 14.11 us`，`BARR: 640 → 512`，`SV_VS: 344 → 291`，`SCAL_UB: 4985 → 3695`。
- **`L2b`**（单变量 `16.0495 us`）：`ProcessBatchChunk` 非 `Brcb` 路径 `canUnroll2` 直接初始化 `accAll/accAll1` + 奇数尾合并流水重叠。
  - `H2_64x300`: `13.61 → 13.44 us`，`BARR: 1088 → 1009`；`M4 BARR: 1655 → 1567`。
- **`L3`**（单变量 `16.0467 us`）：`VecSum1D` 32B 对齐 odd-C 并行尾归约（省 2 次 barrier + 1 次 `Add`）+ `EvalSortedRowVecCore useExt` 单次 `V_S` 融合双统计量。
  - `H1: 10.24→10.19`、`H3: 10.23→10.18`、`H4: 14.52→14.47`、`R3: 46.64→46.47`、`R4: 65.53→65.44`、`R6: 45.79→45.69`、`4x16384: 221.49→220.32 us`。

---

## 四、已验证死胡同 / 负收益清单（严禁重复尝试）

1. **`SmallTinyLoss` 单核扩张至 `N*C <= 2048`**：`17.9860 us`，`T2..T5` 劣化 2x–3x。
2. **`FastBatch` 2-rows/core 上限**：`16.5782 us`，明显负收益。
3. **关闭 `sortScalarKey` / 抬高 `sortThresh=24U` / `RowFast` `C=4096` 复用 `x32` 做 `useDualAcc`**：`L1` 分别劣化至 `132.59 / 130.99 / 126.64 us`。
4. **`D1` odd-C 额外 `Adds` + barrier 方案**：`16.3189 us`（已被零额外屏障的 `D2` 替代）。
5. **`ProcessBatchChunk` `sortThresh` 双向扫参**：`G1` 调低 `16.7161 us`、`G2` 调高 `16.3305 us`，均劣于当前阈值。
6. **`HardEvent::MTE3_V`**：当前工具链/代码基不支持，必须使用 `MTE3_S` + `S_V`。
7. **`RunParHistIntraRow` `histW = 12 / 16`**：`16.1754 us`，相对 `histW = 8` 零收益。
8. **`RowFast` `useDualAccPre` 阈值下探至 `myCount >= 3U`**：`16.1369 us` 零收益，且 `W1` 的 `SV_VS` 反增 `167 → 200`。
9. **`K1` 之后下调 `RowFast` `sortThresh`**：`14/14 (16.0745)`、`16/12 (16.0766)`、`16/14 (16.0576)`、`18/12 (16.0744)` 均不如 `18U / 16U*subWorkers`（`16.0554`）。
10. **`ProcessBatchChunk` `!vecMask` `useBrcb` 2x 展开**：`16.0554 us` 零收益（`H2_64x300` 实际走非 `Brcb` `else` 分支，已在 `L2b` 解决）。

---

## 五、双门禁 + 5x ASan 验收状态（`v42.0`）

- **Pass 1（Anti-CE）**：PASS — 38 文件纯 LF + 尾随换行；0 device lambda、0 `std::`、0 裸 `DataCopy`（全量 GM↔UB 走 `DataCopyPad`）、0 `f`-后缀 C-math、0 `AscendC::CumSum`、0 无符号转浮点；`kPath=0..3` + `SmallTinyLoss<float/half/uint16_t>` + `op_host` 均通过 `-std=c++17 -Wall -Wextra -Werror` 零警告；`raw = 5306`，`inlined Run() = 12828 <= 15000`。
- **Pass 2（Anti-RE + 5x ASan）**：PASS — 峰值 UB `127.56 KB <= 140 KB`；标准正确性 `300/300 PASS`；对抗压力测试 `5,670/5,670 PASS`；5 组 ASan（`-O1 -g -fsanitize=address`）全部 `RC = 0`（Primary `V42_C1`、Fallback `V36_C1`、3/4-tile `220.32 us`、异构 2-tile `4x8191` 零死锁、`SmallTinyLoss C=128/256 NaN`）。

---

## 六、明日 CANNJudge 16 次额度漏斗式提交队列

坚持把 CANNJudge 仅当**终审尺**（不当调试器），优先用前 5 枪按阶梯验真并锁死新基线，保留充足机动额度：

1. **第 1 枪**：`v38.0`（验真 `otherReg[256]` + `sortThresh=18U`，确认 50/50 PASS）
2. **第 2 枪**：`v39.0`（验真 `B1/D2/H1/H2/H3` 零停顿 + odd-C）
3. **第 3 枪**：`v40.0`（验真 `J1/J3/J2` 2-tile 跨核并行）
4. **第 4 枪**：`v41.0`（验真 `K1/K2/K3b` 融合前缀和 + 直接累加）
5. **第 5 枪**：`v42.0`（验真 `L1c/L2b/L3` MultiTile 逆序复用 + VecSum1D 并行尾，目标刷出离线全部红利）
- **回退保护**：任一版本若遇异常波动，随时回退至线上已验证 PB **`v36.0` (`32.61 pts`, Rank `291`)**。
