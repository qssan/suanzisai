# 2327 `MultilabelMarginLoss` — Wave 5 910B3 待实测优化包（19 份全量正交 + 架构 + 积压合集）

## 背景与基线
- **当前线上最高 PB**：`v47.0`（`33.67` 分，Rank `278`，Tests 1–5 = `5.18 / 4.91 / 6.04 / 5.60 / 6.51 µs`）
- **晚间窗口线上最优**：`v51.1_V47_PRUNE_SORT_LOW`（`33.07` 分，Rank `290`，即本批次对照基线 `v54_00_BASE_V51_1`）
  - 已在晚间同窗口实证：`v47.0 VecMax1D` 剪枝 + `Batch BlockReduceSum` + `v49.5 SortLow` + `RowFastMultiTile fp16/bf16 x32Reuse` UB 修复**正向叠加**。
- **全部 19 份包均已通过本地双门禁 + 4× ASan**：
  - Pass 1 Anti-CE：精确 38 文件、纯 LF、0 lambda / 0 `std::` / 0 raw `DataCopy` / 0 `f`-math / 0 `CumSum` / 0 unsigned→float、`-std=c++17 -Wall -Wextra -Werror` 全模板 0 警告、`inlined Run() <= 14,344 < 15,000`。
  - Pass 2 Anti-RE：`5,670/5,670` 对抗用例 PASS、`300/300` 标准用例 PASS、4 套 ASan（`bench_300`、`bench_34tile`、`parhist_hetero`、`smalltiny_256`）全 `RC=0`，Peak UB `127.56 KB`。

## 一键在 910B3 生成全部 19 个 `.zip`
```bash
git pull && bash 2327/wave5_v54_v55_pending/build_all_zips.sh
# 生成目录：2327/wave5_v54_v55_pending/zips/MultilabelMarginLoss_2327_*.zip
```

## 19 份待实测包优先级与定位
- **对照基线（必测）**：`v54_00_BASE_V51_1`
- **P0 — 架构级 & 高收益突破（6 份）**：
  1. `v55_01_NO_INTRAROW_C4096`：大 `C>=4096` 禁掉 intra-row `subWorkers`（免 workspace 原子归约 + 同步开销，直接走单核多 tile + `Sort32`）。
  2. `v55_02_NO_INTRAROW_ALL_MT_SORT`：`v55_01` + 全 `MultiTile` 禁 intra-row 并下探 `gateRaw`（`24/24`）。
  3. `v55_05_NO_FALLBACK_TPIPE`：用 `PipeHolder<ExtPipe>` 模板彻底消除 `MultilabelMarginLoss::Run` 与 `SmallTinyLoss::Run` 栈上死 `TPipe fallbackPipe` 构造成本（全 50 点尤其 Tests 1–5 减固定开销）。
  4. `v55_06_SMALLTINY_SINGLE_INITBUF`：`v55_05` + `SmallTinyLoss` overlap + Branch A (4→1) & Branch B (6–7→1) 合并为单次 `InitBuffer` 偏移切分（大幅降低 Tests 1–5 标量建管开销）。
  5. `v55_03_SMALLTINY_2X_UNROLL`：`SmallTinyLoss`（Tests 1–5 入口）overlap + 宽 `Brcb` + `2x` 目标循环展开双缓冲。
  6. `v54_08_ROWFAST_UNCAP_8_12`：解封 `RowFastSingleTile` `sortThresh`（不再乘 `subWorkers`，`size>=512` 固定 `8U/12U`，直击 `R1/R2/R4/R5` 错失 `Sort32` 的 2× 机会）。
- **P1 — 高价值单变量消融与参数拐点（8 份）**：
  - `v54_01_SMALLTINY_OVERLAP_WBRCB`、`v54_02_SMALLTINY_OVERLAP_ONLY`、`v54_03_SMALL_MULTICORE_HOST`、`v54_05_BATCH_SORT_ULTRA_6_4`、`v54_06_BATCH_SORT_MID_12_8`、`v54_09_ROWFAST_UNCAP_ULTRA_4`、`v54_10_MULTITILE_SORT_32_24`、`v54_11_EVALSORT_BLOCKRED_ONLY`
- **P2 — 综合合包 & 对照组（4 份）**：
  - `v55_04_ARCH_COMBO_ALL`（架构级合包）、`v54_12_MEGA_COMBO`（全微调合包）、`v54_04_V51_0_ORIG_SORTTHRESH`（回退 `sortThresh` 对照）、`v54_07_NO_VECMAX_PRUNE_CTRL`（去 `VecMax1D` 剪枝对照）
