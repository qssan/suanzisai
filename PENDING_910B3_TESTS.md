# 910B3 待实测优化总任务清单（2323 / 2326 / 2327 统一看板）

> **统一实测规范（Atlas A2 / Ascend 910B3, CANN 9.1.0）**
> - **精度与防崩溃门禁**：全量精度 100% PASS + `--cce-enable-sanitizer` 4 模式（`memcheck` / `synccheck` / `racecheck` / `initcheck`）0 ERR。
> - **耗时口径**：正反向配对 `msprof` 真实设备耗时（`Task Duration(us)`，每轮 5 warmup + 10 samples，正反双轮取 20 次中位数），与当前线上 PB 同机同轮对比。
> - **状态标记**：`[ ]` 待实测 · `[~]` 实测中 · `[x]` 已通过待合包/待提交 · `[-]` 已淘汰（写明原因）。
> - **合包约定**：剩余两题（`2326`、`2327`）的新待测包按本表字段直接追加至对应章节即可。

## 一、2323 `ConfusionTransposeD`

- **当前线上 PB**：`V736_V731_NLAST_GRAIN2048`（50/50 PASS，**`59.53` 分**，Rank `252`，Tests 1–5 = `4.78 / 3.95 / 3.95 / 4.26 / 4.21 µs`）
- **实测包位置**：`2323/wave4_v736_pending/`（12 份基于 `V736` 的单变量补丁 `V753`–`V764`）
- **一键在 910B3 生成全部 12 个独立 `.zip`**：
  ```bash
  git pull && bash 2323/wave4_v736_pending/build_all_zips.sh
  # 输出路径：2323/wave4_v736_pending/zips/ConfusionTransposeD_2323_*.zip
  ```

### P0 — 最高优先（架构级核心瓶颈突破，预计单点收益最大）

| 状态 | 优先级 | 包名 / 补丁 | 目标 Key / 瓶颈 | 核心改动 | 相对 `V736` 修改文件 | 910B3 实测结果 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `[x]` | **P0-1** | `V756_V736_RAW_NLAST` | Key 7 (`CTD_NLAST`) | 去除 `TPipe`/`TQue`，4-slot `EVENT_ID0..3` ping-pong `RawNonLast` | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`nhwc 1.13×`，0 例慢 >10%（已合入 `V765/V766`） |
| `[-]` | **P0-2** | `V760_V736_RAW_GRID_PIPE3` | Key 6 (`CTD_GRID`) | 零 `TPipe` `RawGridTranspose` 真三段跨 tile 软流水 | `code/op_kernel/confusion_transpose_d.cpp` | **淘汰**：`grid608` 25 例退化 >10% (`>5%=46`)，`all500 0.9941×` |
| `[x]` | **P0-3** | `V757_V736_RAW_GRID_BP` | Key 6 (`CTD_GRID`) | 零 `TPipe` `RawGridTranspose` + 安全 `+32B` bank-pad | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`512×2048 fp32 2.46×`（已合入备选 `V766`，综合略逊 `V765`） |
| `[x]` | **P0-4** | `V759_V736_GRID_5HD_FP16` | Key 6 (`fp16`/`bf16`) | `run==2 && span%16==0 && width%16==0` 走硬件 `TransDataTo5HD<uint16_t>` | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`1024×2048 fp16 2.74×`，`grid608 1.0222×`（已合入 `V765/V766`） |
| `[-]` | **P0-5** | `V763_V736_COMPACT_BAND_BP` | Key 2 (`CTD_COMPACT` / `off32`) | `Band` 路径 UB 输入行宽 `+32B` bank-pad | `code/op_kernel/confusion_transpose_d.h` | **淘汰**：`all500 0.9906×`、`off32 0.9905×`，0 例 >10% 加速 |

### P1 — 高优先（剩余架构级候选 + CANNJudge `V749A` RE 2×2 定位）

| 状态 | 优先级 | 包名 / 补丁 | 目标 Key / 目的 | 核心改动 | 相对 `V736` 修改文件 | 910B3 实测结果 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `[-]` | **P1-1** | `V761_V736_RAW_BATCH_PP` | Key 11/12 (`RawBatch`) | 2-slot `EVENT_ID0/1` ping-pong 双缓冲 | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`all500 0.9960×` 收益微弱，暂不合入 |
| `[-]` | **P1-2** | `V762_V736_RAW_SPANS_K0` | Key 0 (`CTD_SPANS`) | 4-slot `EVENT_ID0..3` `RawSpans` | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`all500 0.9987×` 收益微弱，暂不合入 |
| `[x]` | **P1-3** | `V753_V736_BANKPAD_SAFE` | `V749A` RE 消融 A | 仅安全 `+32B` bank-pad（`<= min(GridBudget(p), 172KB)`），保持 `TQue<1>` | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`1024×1024 fp32 2.43×`，`grid608 1.0116×`（已合入 `V765`） |
| `[-]` | **P1-4** | `V754_V736_TQUE2_ONLY` | `V749A` RE 消融 B | 仅 `GridTransposeImpl<1/2>`（无 bank-pad） | `code/op_kernel/confusion_transpose_d.cpp` | **淘汰**：`all500 0.9961×` (0 例 >10% 加速)，确认收益完全来自 bank-pad |

### P2 — 中优先（Host Tiling 组合 + Key 10 隔离 + 终极合包）

| 状态 | 优先级 | 包名 / 补丁 | 目标 / 定位 | 核心改动 | 相对 `V736` 修改文件 | 910B3 实测结果 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `[-]` | **P2-1** | `V764_V736_W128_SAFE_BP` | Host `W=128` 均衡版 | `SelectGridHost` `W=128` + `V753` 安全 bank-pad | Host + Kernel | PASS，`all500 0.9976×`（优先零 Host 改动的 `V765`） |
| `[-]` | **P2-2** | `V755_V736_SMART_W256_BP` | Host Smart `W=128/256` | `W=256` 放行 + `V753` 安全 bank-pad | Host + Kernel | PASS，`all500 0.9974×`（优先零 Host 改动的 `V765`） |
| `[x]` | **P2-3** | `V758_V736_K10B_ISOLATED` | Key 10 洁净隔离 | 独立 `RawReorderByte`，不触碰共享 `RawReorder` | `code/op_kernel/confusion_transpose_d.cpp` | **PASS (500+608)**，`all500 1.0132×` / `public1..8 1.0358×`（已合入 `V765/V766`） |
| `[x]` | **P2-4** | `V742_V736_EXTERNAL_TPIPE` | 外部 `TPipe*` 备选 | 已实测 `+0.76%` (`all500`) / `+1.66%` (`v742`)，4 工具 0 ERR | 见 `2323/历史压缩包/` | 保底备选 |
| `[x]` | **🏆 COMBO #1** | **`V765_V736_COMBO_SAFE`** | **2323 终极安全合包首选** | `V753` + `V759` + `V756` + `V758`（**0 Host 改动**） | `2323/历史压缩包/ConfusionTransposeD_2323_V765_V736_COMBO_SAFE.zip` | **`all500 1.0298× (+2.98%)` / `grid608 1.0172× (+1.72%)`，4/4 `-sanitizer` 全 0 ERR！立即可交** |
| `[x]` | **🥈 COMBO #2** | **`V766_V736_COMBO_RAWGRID`** | **2323 终极备选合包** | `V757` + `V759(RawHalfGrid)` + `V756` + `V758` | `2323/历史压缩包/ConfusionTransposeD_2323_V766_V736_COMBO_RAWGRID.zip` | **`all500 1.0239× (+2.39%)` / `grid608 1.0072× (+0.72%)`，4/4 `-sanitizer` 全 0 ERR** |

## 二、2326 `LayerNormV3`

- **当前线上 PB**：`V58A_SAFE_SUBMIT`（50/50 PASS，**`51.54` 分**，Rank `135`，Tests 1–5 = `4.28 / 4.46 / 9.45 / 4.40 / 11.17 µs`）
- **Wave 4 全部 14 单变量实测数据**：`2326/wave4_v60_910b/SUMMARY_2326_WAVE4_910B3.json`、`2326/910B3_REAL_BENCH_AND_NEXT_STEPS_2326.md`（14/14 编译 & 31/31 精度全 PASS）

| 状态 | 优先级 | 包名 / 补丁 | 目标路径 / 核心改动 | 产物路径 | 910B3 实测结果 |
| :---: | :---: | :--- | :--- | :--- | :--- |
| `[x]` | **P0-1** | `05_V60B_W768_ALIGN_ONLY` | 修复 `V57F` `ACL_507035` 32B UB 对齐（`stepR = (rawStep / 8U) * 8U`） | 已合入备选 `V61B` | **31/31 PASS 根治 `507035`**，`M5 1.20× / M7 1.12×` |
| `[x]` | **P0-2** | `06_V60C_BF16_MC2K_ONLY` | BF16 2KB 多核阈值优化（严守左到右 BF16 累加） | 已合入 `V61A/V61B` | **`GM 1.0148× (+1.48%, 0 慢)`**，`U4 1.47×` |
| `[x]` | **P0-3** | `04_V58C_DIRGROUPS4_ONLY` + `11_V53D_H18_1MB_ONLY` + `03_V58B_BRS192_ONLY` | `A2/A4` 去 `SyncAll` + `H18` 1MB 去 `SyncAll` + `BRS 192` | 已合入 `V61A/V61B` | 单点分别 **`+3.94%`** (`A2 1.89× / A4 1.36×`)、**`+3.86%`** (`H18 2.55×`)、**`+0.72%`**，均 0 慢 |
| `[x]` | **P1-1 (探针)** | `09_V60G_WT_BF16_VEC_PROBE` | 宽行 BF16 向量化探针 | 仅探针（不合入安全版） | **`GM 1.1209×`，`W3_4x4096_bf16 37.79×` (`225.60→5.97 µs`)**；本地 84 门 3 极端 BF16 点未过，暂不合入 |
| `[x]` | **🏆 COMBO #1** | **`V61A_SAFE_4PATCH`** | **`04_V58C` + `11_V53D` + `06_V60C` + `03_V58B`（0 BF16 WA 风险）** | `2326/历史压缩包/LayerNormV3_2326_V61A_SAFE_4PATCH.zip` | **`GM 1.0782× (+7.82%, 0 慢)`**，`A2 1.88× / A4 1.37× / H18 2.49× / U4 1.46×`，`mem/sync/race 0 ERR`！**立即可交** |
| `[x]` | **🥈 COMBO #2** | **`V61B_SAFE_5PATCH_W768`** | `V61A` + `05_V60B_W768_ALIGN` | `2326/历史压缩包/LayerNormV3_2326_V61B_SAFE_5PATCH_W768.zip` | **`GM 1.0580× (+5.80%)`**，`M5 1.19× / M7 1.12×`，`mem/sync/race 0 ERR` |

## 三、2327 `MultilabelMarginLoss`

- **当前线上最高 PB**：`v47.0`（50/50 PASS，**`33.67` 分**，Rank `278`，Tests 1–5 = `5.18 / 4.91 / 6.04 / 5.60 / 6.51 µs`）
- **晚间同窗线上最优（本批对照基线）**：`v51.1_V47_PRUNE_SORT_LOW`（`33.07` 分，Rank `290`，即 `v54_00_BASE_V51_1`）
- **Wave 5 全 19 包 + 合包实测数据**：`2327/wave5_v54_v55_pending/SUMMARY_2327_WAVE5_910B3.json`、`2327/910B3_REAL_BENCH_AND_NEXT_STEPS_2327.md`（19/19 + 3/3 全部 33/33 精度 PASS，`itDiff=0`）

### 基线 + P0 + 终极合包（实机结果汇总）

| 状态 | 优先级 | 包名 & 产物路径 | 目标路径 / 核心改动 | 910B3 实测结果（vs `v54_00_BASE_V51_1`） |
| :---: | :---: | :--- | :--- | :--- |
| `[x]` | **BASE** | `v54_00_BASE_V51_1` | 晚间实证最优 `v51.1` 基准 | `1.0000×` (33/33 PASS) |
| `[x]` | **🏆 COMBO #1** | **`v56_01_NO_INTRAROW_B12_SBUF`**<br>`2327/历史压缩包/MultilabelMarginLoss_2327_v56_01_NO_INTRAROW_B12_SBUF.zip` | `v55_01` + `v54_06` + 去 `v55_05` 版 `SmallTiny单InitBuffer` | **`GM 1.1798× (+17.98%!)`（正 `1.1806` / 反 `1.1806` 零漂移）**，`T 1.029 / B 1.031 / R 1.716 / M 1.215` 四桶全胜！**立即可交** |
| `[x]` | **🥈 COMBO #2** | **`v56_03_NO_INTRAROW_B12_OVERLAP`**<br>`2327/历史压缩包/MultilabelMarginLoss_2327_v56_03_NO_INTRAROW_B12_OVERLAP.zip` | `v55_01` + `v54_06` + `v54_02` 轻量重叠 | **`GM 1.1749× (+17.49%)`**（正 `1.1765` / 反 `1.1771`），`T 1.010 / B 1.042 / R 1.694 / M 1.222` |
| `[x]` | **🥉 P0-1** | **`v55_01_NO_INTRAROW_C4096`**<br>`2327/历史压缩包/MultilabelMarginLoss_2327_v55_01_NO_INTRAROW_C4096.zip` | 仅改 1 行 Host（`uc > 4096ULL` 禁 intra-row，0 Kernel 改动） | **`GM 1.1524×` (W5) / `1.1633×` (clean, `+16.33%`, 仅 1 例慢 >5%)**，`R1/R2 2.43–2.47×`, `M1/M2 1.61–1.96×` |
| `[-]` | **P0-2** | `v55_02_NO_INTRAROW_ALL_MT_SORT` | `uc > 16384` + `MT gateRaw 24/24` | `1.1199×`，但 `M6 (C=16384)` 退化至 `0.32×`，劣于 `v55_01` |
| `[-]` | **P0-3** | `v55_05_NO_FALLBACK_TPIPE` | `PipeHolder<ExtPipe>` 消除栈上 `fallbackPipe` | **淘汰**：`0.9891×`（`M 0.887×` 退化，`>5%=10`） |
| `[x]` | **P0-4** | `v55_06_SMALLTINY_SINGLE_INITBUF` | `v55_05` + `SmallTiny` 合并单次 `InitBuffer` | **`1.0264×` (`T 1.051×, B 1.085×`)**；去 `v55_05` 后合入 `v56_01` 彻底根治 `M` 退化 |
| `[-]` | **P0-5** | `v55_03_SMALLTINY_2X_UNROLL` | `SmallTiny` 宽 `Brcb` + 2x 目标展开 | **淘汰**：`0.9792×`（`T 0.952×, >5%=14`） |
| `[-]` | **P0-6** | `v54_08_ROWFAST_UNCAP_8_12` | `RowFastSingleTile` 解封 `8/12` | **淘汰**：`0.9824×`（`B 0.942×`） |

### P1 / P2 — 单变量消融与对照组（全部 12 包实机定论）

| 状态 | 优先级 | 包名 | 910B3 实测 GM (`T / B / R / M`) | 结论 |
| :---: | :---: | :--- | :--- | :--- |
| `[x]` | **P1-1** | `v54_02_SMALLTINY_OVERLAP_ONLY` | `0.9942×` (**`T 1.038`** / `0.966` / `0.992` / `0.985`) | 已合入稳健备选 `v56_03` |
| `[-]` | **P1-2** | `v54_01_SMALLTINY_OVERLAP_WBRCB` | `0.9984×` (`T 0.970` / `1.067` / `0.975` / `0.949`) | 淘汰：宽 `Brcb` 对 `T` 负收益 |
| `[-]` | **P1-3** | `v54_03_SMALL_MULTICORE_HOST` | `0.9686×` (`T 0.914` / `1.021` / `0.977` / `0.976`) | 淘汰：小矩阵多核拖慢 `T` |
| `[x]` | **P1-4** | `v54_06_BATCH_SORT_MID_12_8` | **`1.0118×`** (`1.002` / **`B 1.049`** / `0.994` / `0.989`) | **已合入 `v56_01 / v56_03`** |
| `[-]` | **P1-5** | `v54_05_BATCH_SORT_ULTRA_6_4` | `0.9954×` (`1.021` / `0.989` / `0.986` / `0.968`) | 淘汰：阈值过低 |
| `[-]` | **P1-6** | `v54_09_ROWFAST_UNCAP_ULTRA_4` | `1.0276×` (`0.990` / `1.025` / `1.094` / `1.024`) | 合入 `v56_02` 降至 `1.1544×`（拖慢 `T/B`），不合入 |
| `[-]` | **P1-7** | `v54_10_MULTITILE_SORT_32_24` | `0.9536×` (`0.992` / `1.026` / `1.000` / **`M 0.742`**) | 淘汰：`M` 严重退化，是 `v54_12/v55_04` 掉速根因 |
| `[-]` | **P1-8** | `v54_11_EVALSORT_BLOCKRED_ONLY` | `0.9994×` (`0.991` / `1.045` / `0.984` / `0.963`) | 淘汰：无净胜 |
| `[-]` | **P2-1** | `v55_04_ARCH_COMBO_ALL` | `1.0647×` (`T 0.933`, `M 0.849`) | 淘汰（被 `v54_10 + v55_03` 拖累，被 `v56_01 1.1798×` 碾压） |
| `[-]` | **P2-2** | `v54_12_MEGA_COMBO` | `0.9100×` (`M 0.654`) | 淘汰（被 `v54_10` 拖垮） |
| `[x]` | **P2-3** | `v54_04_V51_0_ORIG_SORTTHRESH` | `0.9698×` | 对照实证 `v49.5 SortLow` 在 `v47.0` 底座上真实净胜 **`+3.1%`** |
| `[x]` | **P2-4** | `v54_07_NO_VECMAX_PRUNE_CTRL` | `1.0407×` | 对照留档（线上 `v50.0` 曾掉 `-0.97` 分，保持 `VecMax1D` 剪枝） |

## 四、三题已证伪禁区（严禁重复实测）

- **2323**：`K10A`（`-3.66%`）、`K4A/K4B` 与 `V734 G12A`（二次 Gather 紧缩慢于直写）、无 bank-pad 的 `W=256`（`V745`）、全局 `TQue<2>`（`V746`）、硬编码 `180KB` `usePad`（`V749A` 线上 RE）、`V732`/`V737`/`V739`(`grain=1024`)/`V740`(`Key2 post-Grid grain=2048`)/`dualCopy_`。
- **2326**：`V55A`（FP32 `WholeReduceSum` 61.46% WA）、`V59B`（Pairwise BF16 树形归约 61.46% WA）、`V59A`（`PIPE_S` 标量循环 T3 退化至 `21.09 µs`）。
- **2327**：`v49.1_SORT_HIGH`（`-3.99%`）、`v49.4_NO_SORT`（`-1.54%`）、`v49.3_HOST_PARALLEL`（`-1.00%`）、`v49.7_HOST_ULTRA_CORES`（`-1.70%`）、去掉 `RowFastMultiTile` `VecMax1D`（`M1` 退化 `-14%`）、`v50.0` 去掉 `RowFastSingleTile` 3 处 `VecMax1D` 剪枝并在 `SmallTinyLoss` 加 `BlockReduceSum`/`Axpy`（线上降 `-0.97` 分）。
