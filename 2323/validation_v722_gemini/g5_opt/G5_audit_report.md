# G5 离线单变量优化审计报告（基线：`V718_CODEX_G4`）

## 1. 上板基线 `V718_CODEX_G4` 实测诊断与 G5 立项依据

基于 `2323/validation_v722_gemini/g4_clean_off32/V718_CODEX_G4_910B3_summary.json` 的真实 Ascend 910B3 实测与 `msprof` 结果，`V718_CODEX_G4`（即 `G4B`）已达成全量正确性与 Sanitizer 零异常（`main 500/500`、`hold 400/400`、`edge 39/39`、`sweep 160/160`、`extra 51/51`、`large_fp32 14/14` 至 4.30 GB、`memcheck/synccheck/racecheck/initcheck 12/12` 全清零），并在 2D 错位大矩阵上取得 1.61x–2.00x 实测加速。

但在 `V718_CODEX_G4_910B3_summary.json` 及 `roofline500.csv` 中暴露出两个明确、可拆解为独立单变量的优化空间：

1. **Key 6 (`CTD_GRID`) 体积超限与 `off0` 轻度回退（对应 `G5A`）**：
   - 910B3 BiSheng CCE 实测 `G4B` 的 FP32 Key 6 函数体为 **17,384 B**（比 16,384 B 目标超出 **1,000 B**；FP16 为 18,932 B，INT8 为 25,096 B）。
   - 同时 `G4B` 的 500 例几何平均加速为 `1.0066x`（低于 `G4C` 的 `1.0137x`），且在 `mat_512x512_dt1_off0`（6.08 -> 6.38 us）和 `mat_1024x1024_fp32_o0`（10.57 -> 10.88 us）出现轻度 `off0` 回退。
   - **根因**：`G4B` 虽将 `IssueGridShiftRead`/`WriteSplitGridTile` 提取为 `noinline`，但仍把 14 参 `shiftBias` 路径的 `GridTile`（6 字段）、分支判断与 `WriteSplitGridTile`/`CopyShiftedTail`/`CopyShiftedEnd` 留在 `IssueGridRead`/`FinishGridTile` 与 `GridTranspose` 热循环体内，导致 `off0` 路径承受了额外寄存器压力与代码膨胀。

2. **Key 7 (`CTD_NLAST`) `off32` 与非整行切分写段分裂（对应 `G5B`）**：
   - `roofline500.csv` 910B3 实测显示，Key 7 高权重 4D 转置在 `off32` 下比 `off0` 慢 **16%–45%**：
     - `perm_8x16x64x64_dt9`（4 MB）：`off0 = 5.73 us` vs `off32 = 8.32 us`（+45%）
     - `perm_8x16x64x64_dt0`（2 MB）：`off0 = 5.40 us` vs `off32 = 7.18 us`（+33%）
     - `perm_8x16x64x64_dt1 / dt27`（1 MB）：`off0 = 5.12 / 5.10 us` vs `off32 = 6.39 / 6.37 us`（+25%）
     - `perm_8x16x64x64_dt4`（512 KB）：`off0 = 5.11 us` vs `off32 = 5.92 us`（+16%）
   - **根因**：原 `CopyRange` 遇到 `inside != 0`（核起点被 512B 对齐切在 run 中间）或尾部不足整 run 时，会强制排空 `dualCopy_` 乒乓流水线并回退到逐段 `CopySpan`，造成单核额外产生 2 次碎片 MTE3 写和乒乓断流。

## 2. 两份独立单变量补丁设计

严守单一变量原则，两份补丁均直接基于 `V718_CODEX_G4`（`ConfusionTransposeD_2323_V718_CODEX_G4.zip`）生成，互不混包、零 `G3A` 逻辑、零 Host Tiling 改动（完整保留 `163840 B` UB 硬上限与 H2 原评分公式）：

### 补丁 A：`G5A_KEY6_UNDER16K_FAST_O0.patch`
- **改动范围**：仅 `op_kernel/confusion_transpose_d.cpp`（301 行 unified diff，零 Host / Header 改动）。
- **核心改动**：
  1. 将 `GridTile` 恢复为 H2 纯净 2 字段 `{dstAt, active}`，把 `IssueGridRead` 与 `FinishGridTile` 彻底还原为无 `shiftBias`/`split`/`wrap` 分支的 H2 零开销热路径。
  2. 将 `CanShiftGrid` 与完整的 `shiftBias != 0` 主循环封装为两个独立冷函数 `static __aicore__ __attribute__((noinline)) CanShiftGrid` 和 `RunGridShifted`（8 参数，仅传引用，不新增 `TPipe`）。
  3. 保持 `CTD_GRID` 分支仅 1 个 `GridTranspose` 调用点与 1 个 `TPipe`。
- **体积代理对比（x86-64 `g++ -O2 -DCTD_SOFT_MOCK` FP32）**：
  - `H2`：`GridTranspose<CTDCompact>` 3,667 B + `FinishGridTile` 2,358 B = **6,025 B**
  - `V718_G4B`：`GridTranspose` 2,814 B + `FinishGridTile` 2,448 B + `IssueGridRead` 724 B = **5,986 B**（外加 `qDepth>=2` 热循环内 14 参调度与 `WriteSplitGridTile`）
  - `G5A`：`GridTranspose<CTDCompact>` 4,402 B + `FinishGridTile` 318 B = **4,720 B**（热路径比 H2 更小），冷函数 `CanShiftGrid`（247 B）与 `RunGridShifted`（4,831 B）完全剥离在入口函数与 `o0` 热循环之外，目标将 910B3 BiSheng CCE FP32 Key 6 压回 `<= 16,384 B` 并消除 `o0` 轻度回退。

### 补丁 B：`G5B_KEY7_NLAST_OFF32_FUSE.patch`
- **改动范围**：仅 `op_kernel/confusion_transpose_d.h`（117 行 unified diff，零 Host / `.cpp` 改动）。
- **核心改动**：
  1. 在 `ConfusionTransposeD` 中新增 `IssueDensePackTo`，并在 `CopyRange` 中增加受严格守卫保护的 `if constexpr (schMode == CTD_NLAST)` 快路径（准入条件：`capacity && pitch == run && (inside & 31ULL) == 0ULL`）。
  2. 将 32B 对齐的首部残余 run、中间整 run（复用 `canBatchCols` 列批读）与尾部残余 run 融合进同一块连续 UB Tile，由 `DrainSpanFrom` 一次性 `DataCopyPad` 写出，彻底消除 `dualCopy_` 乒乓断流与头尾碎片写。
  3. **RE 防御硬守卫**：`IssueDensePackTo` 内 `cols` 与 `n` 均强制加 `Minimum(4095ULL, ...)` 硬上限（防止 `run=32B` 且 `rows>4095` 触发 910B `nBurst <= 4095` 硬件 RE）；所有 UB 写入偏移均经数学保证为 32B 对齐；100% 纯 `DataCopyPad`；零新增 UB 占用。

## 3. 离线指标与全量回归汇总

### `G5B` 在 `training500` Key 7 的写段收敛（17/22 用例显著改善，UB 零增长）

| 用例 | `V718_G4B` wrCall / wrSeg | `G5B` wrCall / wrSeg | 写段降幅 | UB (B) |
| :--- | :---: | :---: | :---: | :---: |
| `perm_8x16x64x64_dt0/1/27/4_off32` | 118 / 118 | **40 / 40** | **-66.1%** | 65,536 (持平) |
| `perm_8x16x64x64_dt9_off32` | 158 / 158 | **80 / 80** | **-49.4%** | 131,072 (持平) |
| `nhwc_c100_p2_dt9_off0` / `c96_p2_dt9_off32` | 22 / 22 | **8 / 8** | **-63.6%** | 65,536 (持平) |
| `nhwc_c80_p2_dt9_off0/32` | 19 / 19 | **7 / 7** | **-63.2%** | 65,536 (持平) |
| `nhwc_c48/80/96_p2_dt0/9_off32` | 10 / 10 | **4 / 4** | **-60.0%** | 49,280–59,136 (持平) |
| `nhwc_c100/96_p2_dt9_off32/0` | 18 / 18 | **8 / 8** | **-55.6%** | 65,536 (持平) |

### 全量门禁通过状态（`G5A` 与 `G5B` 均 100% PASS）

| 门禁项 | `G5A` 结果 | `G5B` 结果 | 关键安全指标 |
| :--- | :---: | :---: | :--- |
| BiSheng CCE 静态预检 | PASS | PASS | 0 lambda、0 `std::`、0 裸 `DataCopy`、`TPipe=1`、UB160 保留 |
| `regression`（18,632 例） | PASS | PASS | `MAX_UB=192512`、`MAX_DMA_BLOCKS=4095` |
| `replay500`（500 例） | PASS | PASS | `G5A` 0 指标回退；`G5B` 17/22 Key 7 写段 -49%~-66% |
| `extended`（10,080 例） | PASS | PASS | `MAX_UB=192512` |
| `stratified`（528 例） | PASS | PASS | `MAX_UB=192512` |
| `dtype_specialized`（全 11 dtype） | PASS (11/11) | PASS (11/11) | `MAX_UB=192512` |
| `ub160_audit` + `g4_new_boundaries` | PASS | PASS | `mat_1024x1024_int64` peakUB=163,840；reshape=117、empty=192、large=105、dtype_core_bias=440 |
| `G5B` Key 7 专项对抗压力测试 | N/A | PASS (2,140 例) | 1,476 次 Key 7 命中，含 `rows=5000, run=32B` 反 4095 越界验证 |

## 4. 建议上板验证顺序（交 Codex 定音）

1. 先单独在 910B3 验证 **`G5A`**，检查 BiSheng CCE FP32 Key 6 是否成功回落至 `<= 16,384 B`，并确认 `off0` 轻度回退消除、`geomean500` 追平或反超 `G4C`。
2. 再单独在 910B3 验证 **`G5B`**，重点观察 `perm_8x16x64x64_*_off32` 与 `nhwc_c*_p2_*` 的 `msprof` 实测加速，以及 `memcheck/synccheck/racecheck/initcheck` 零异常。
3. 若两者单变量均正收益且 Sanitizer 全清零，可安全正交叠加（`G5A` 仅改 `.cpp`，`G5B` 仅改 `.h`，零冲突）。
