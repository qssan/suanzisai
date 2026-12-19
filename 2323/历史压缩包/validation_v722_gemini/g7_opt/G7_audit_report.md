# G7 离线单变量优化审计报告（基线：`V718_CODEX_G4`）

## 1. 瓶颈定位：Key 2 (`CTD_COMPACT`) 非 2 次幂行数触发双带分裂

排除已在 `H2` / `G4` / `G5B` / `G6A` 解决的用例后，对 `roofline500.csv` 中当前仍停留在原 Key 的真实最慢 Top 30 用例排序，**最集中的活体瓶颈全部位于 Key 2 (`CTD_COMPACT`) 的 `ConfigureRect` / `Band` 路径**：

- **`mat_257x131_dt4_off0/32`**：910B3 实测 **19.55 / 17.73 us**（全场剩余第一慢，仅 33 KB，只因 `rows = 257 = 256 + 1` 被迫多跑一轮 `h = 1` 残余带！）
- **`mat_257x131_dt9 / dt1 / dt27 / dt0`**（8 例）：910B3 实测 **6.29–7.66 us**
- **`nhwc_c48 / c80 / c96 / c100_p3_dt0 / dt9`**（14 例）：910B3 实测 **5.03–5.26 us**（`rows = 77 = 64 + 13`，被迫拆成 2 带，读/写调用和写段数翻倍）

**根因**：`ConfigureRect` 只枚举 2 的幂次高度 `h ∈ {256, 128, 64, 32}` 且硬性拒绝 `h > rows`。这导致 `rows = 77` 只能选 `h = 64`（剩余 13 行再跑一轮 Band），`rows = 257` 只能选 `h = 256`（剩余 1 行再跑一轮 Band 并写出 131 段 1B/2B/4B/8B 碎片），造成 DMA 读/写调用数、写段数与 5HD/Gather 次数凭空增加 35%–95%。

## 2. 单变量补丁设计：`G7A_KEY2_RECT_FIT_ROWS.patch`（仅 35 行）

- **改动范围**：仅 `op_kernel/confusion_transpose_d.h`（35 行 unified diff，仅改 `ConfigureRect` 与 `BuildIndex`；零 Host 改动、零 `.cpp` 改动、零 Key 6/7/11 改动、零 lambda）。
- **核心改动**：
  1. 在 `ConfigureRect` 中引入自适应单带候选高度 `fitH = Align(rows, hStep)`（`run == 1` 时 `hStep = 32`，`run ∈ {2, 4, 8}` 时 `hStep = 16`，上限 `rows <= 512`），在 `{fitH, 256, 128, 64, 32}` 中优先尝试 `fitH`；若 UB 预算足够（严格满足 `budget >= 4 * size + indexBytes + slots_ * 1024`），直接单带包圆整个 `rows`，否则平滑回落原 2 次幂候选。
  2. 在 `BuildIndex`（供 `run == 8`）的倍增循环中补充 `more = Minimum(n, perCol - n)`，使非 2 次幂 `perCol = rectRows_ * 2` 同样严格越界安全且 32B 对齐。
- **RE 双检结论**：
  - `ByteTile`（`reps = h/32 <= 16`）、`HalfTile`/`WordTile`（`reps = h/16 <= 32`）均无 `rectRows_` 为 2 次幂的硬件要求，仅需 32B/16 行对齐（`dstList` 步长均严格 32B/64B 对齐）；
  - `Band` 中 `hh <= 512 <= 4095`，UB 总占用严格受原 `budget` 约束（`MAX_UB = 192,512 B` 零增长）。

## 3. 离线收益与全量门禁结果

`training500` 中 **26/26 个目标 Key 2 用例全部显著收敛（0 回退、UB 零增长）**：

| 用例族 (`training500`) | `V718_G4B` rd/wrCall | `G7A` rd/wrCall | `V718_G4B` -> `G7A` wrSeg | 写段降幅 |
| :--- | :---: | :---: | :---: | :---: |
| `mat_257x131_dt4_off0/32` | 18 | **13 (-27.8%)** | 262 -> **135** | **-48.5%** |
| `mat_257x131_dt1/27_off0/32` | 34 | **25 (-26.5%)** | 262 -> **139** | **-46.9%** |
| `mat_257x131_dt0_off0/32` | 66 | **49 (-25.8%)** | 262 -> **147** | **-43.9%** |
| `mat_257x131_dt9_off0/32` | 130 | **97 (-25.4%)** | 262 -> **163** | **-37.8%** |
| `nhwc_c80_p3_dt0_off0/32` | 40 | **26 (-35.0%)** | 320 -> **166** | **-48.1%** |
| `nhwc_c96_p3_dt0_off0/32` | 40 | **27 (-32.5%)** | 384 -> **199** | **-48.2%** |
| `nhwc_c100_p3_dt0_off0/32` | 34 | **24 (-29.4%)** | 400 -> **207** | **-48.2%** |
| `nhwc_c48/80/96/100_p3_dt9` | 44–78 | **29–54 (-28.8%~-34.1%)** | 192–400 -> **103–215** | **-46.2%~-46.4%** |
| `descriptor_33x127_dt9_off0/32` | 18 | **13 (-27.8%)** | 254 -> **131** | **-48.4%** |
| `rect_200x100_fp32_bias64` (reg) | 61 | **37 (-39.3%)** | 5HD 61 -> **37** | **-39.3%** |

- **全量回归门禁（100% PASS）**：
  - BiSheng CCE 静态审计：PASS（0 lambda、0 `std::`、0 裸 `DataCopy`）
  - `regression`：18,632/18,632 PASS（`KEY_CASES 2:1953`，`MAX_UB=192512, MAX_DMA_BLOCKS=4095`）
  - `replay500`：500/500 PASS（26 例 Key 2 显著改善，0 回退）
  - `extended`：10,080/10,080 PASS（`MAX_UB=192512`）
  - `stratified`：528/528 PASS（`MAX_UB=192512`）
  - `dtype_specialized`：全 11 dtype 11/11 PASS（`MAX_UB=192512`）

## 4. 四份单变量补丁全景（完全正交、零冲突）

| 补丁 | 目标 Key | 改动文件与行数 | 核心收益 |
| :--- | :---: | :--- | :--- |
| `G5A_KEY6_UNDER16K_FAST_O0` | Key 6 (`CTD_GRID`) | `.cpp` L196–450 (301 行) | 热路径压至 4,720 B（<H2），目标 910B3 Key 6 <= 16 KB 且消除 `off0` 回退 |
| `G5B_KEY7_NLAST_OFF32_FUSE` | Key 7 (`CTD_NLAST`) | `.h` L268–395 (117 行) | 17/22 例写段 -49%~-66%，消除 `off32` 乒乓断流 |
| `G6A_KEY11_12_BATCH_SHIFT_OFF32` | Key 11/12 (`CTD_BATCH`) | `.cpp` L880–1030 (126 行) | `off32` 从单核恢复 7 核并行，UB -83%~-86% |
| `G7A_KEY2_RECT_FIT_ROWS` | Key 2 (`CTD_COMPACT`) | `.h` L352–395 (35 行) | 26 例非 2 次幂行数单带化，DMA 调用 -25%~-39%、写段 -38%~-49% |
