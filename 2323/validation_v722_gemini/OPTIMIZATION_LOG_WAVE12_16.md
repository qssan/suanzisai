# ConfusionTransposeD (2323) 优化路径与实测日志 — Wave 12–16

> **基准平台**：Atlas A2（Ascend 910B / `dav_c220`，CANN 9.1.0，40 AIV 核，192 KB UB）  
> **评测平台**：CANNJudge（队伍：南科启明，50 测试点）  
> **当前最高通过基准**：`V716_H2_ULTRA_BATCH` — **50/50 PASS，57.57 分**（Rank 270）  
> **配套汇总**：完整 CE/RE 边界与硬件红线见同目录 [`CE_RE_BOUNDARIES_SUMMARY.md`](./CE_RE_BOUNDARIES_SUMMARY.md)

---

## 1. 全量 CANNJudge 实测流水（Wave 11 收官 → Wave 16）

| 波次 | 提交版本 | 提交 ID | 提交时间 | 状态 | 总分 | Tests 1–5 实测 (µs) | 核心变更与结论 |
|---|---|---|---|---|---:|---|---|
| *TBest* | *全场最优参考* | — | — | — | *100.00* | `3.54 / 3.28 / 3.29-3.30 / 3.32 / 3.24` | 公开 5 点基准线 |
| Wave 11 | `V716_K_RAWBAND` | — | 2026/12/16 05:57:09 | **RE** | 0.00 | `4.89 / 3.66 / 4.02 / 4.30 / 4.15` | 堆叠了 `RawGrid5HD` + `RawNLast` + `RawBand`，隐藏点 RE |
| Wave 11 | `V716_J_RAWNLAST` | — | 2026/12/16 06:05:14 | **RE** | 0.00 | `5.03 / 3.92 / 4.21 / 4.43 / 4.25` | 堆叠了 `RawGrid5HD` + `RawNLast`，隐藏点 RE |
| Wave 11 | `V716_I_RAWGRID` | `1982781` | 2026/12/16 06:10:46 | **RE** | 0.00 | `4.98 / 3.98 / 4.29 / 4.38 / 4.11` | 仅加 `RawGrid5HD`（含 S1/S2/S3 三重风险），隐藏点 RE |
| **Wave 11** | **`V716_H2_ULTRA_BATCH`** | — | **2026/12/16 06:14:37** | **PASS (50/50)** | **57.57** | `4.97 / 3.88 / 4.20 / 4.43 / 4.27` | **新稳定最高分基准**（较 `50.62` 提升 +6.95 分，Rank 270；Tests 1–5 均分 `77.03`，反推隐藏点 6–50 均分 `55.41`） |
| Wave 12 | `V716_L1_GRAIN_DENSE` | — | 2026/12/16 14:40:05 | **RE** | 0.00 | `5.28 / 4.05 / 4.48 / 4.64 / 4.33` | 仅改 Host：`BytePlan 18432`（`TPipe` UB 180 KB 过线）+ `RawSeedGeneral`（Tests 1–5 反慢）+ `grain 2048` |
| Wave 16A | `V716_M1_PURE_GRAIN` | `1989142` | 2026/12/16 15:06:26 | **RE** | 0.00 | `4.86 / 3.91 / 3.96 / 4.24 / 4.05` | 相对 `H2` Kernel 0 差异；回退 `BytePlan` 与 `RawSeedGeneral`，仅留 `grain 2048` + `BatchGatherPlan` 扩展 → Tests 1–5 变快但隐藏点仍 RE |
| Wave 16B | `V716_N1_H2_OFF32_GRID` | `1990321` | 2026/12/16 16:10:40 | **RE** | 0.00 | `4.89 / 3.80 / 4.10 / 4.45 / 4.38` | 相对 `H2` Host 0 差异；仅改 `CTD_GRID` 20 行（`GridTranspose` 同分支两次内联 + `shiftBias` 512B 移位）→ 隐藏点 RE |
| Wave 16C | `V716_N2_H2_RAWNLAST` | `1990589` | 2026/12/16 16:25:28 | **RE** | 0.00 | `4.90 / 4.04 / 4.28 / 4.45 / 4.34` | 相对 `H2` Host 与 `CTD_GRID` 均 0 差异；仅将 `CTD_NLAST`/`CTD_SPANS` 换为零 `TPipe` 的 `RawNLast`（`dstGap==0`、`<=160.25 KB` UB、`capacity<=4095`）→ 隐藏点仍 RE |
| Wave 17 | `V717_CODEX_G3` (`H2+G3A+G3B`) | — | 2026/12/16 20:07:47 | **RE** | 0.00 | `4.79 / 3.90 / 4.39 / 4.56 / 4.41` | 910B3 实机 1,099/1,099 PASS（500 主+400 留出+39 G2+160 偏移）且 500 例 1.021×、大矩阵 1.183×，但 CANNJudge 隐藏点 6–50 仍 RE（Rank 793） |

---

## 2. 关键二分排查结论（Wave 12 → Wave 16）

1. **`H2` 是唯一经 50/50 实测认证的高分基线（57.57 分）**
   - `H2` 中全部已通过的 Raw 内核（`RawRead`、`RawWrite`、`RawBatch`、`RawFlat`）均局限于小/平直搬运路径，且单次 `lenBurst <= 64 KB`、无 `PIPE_MTE2 <-> PIPE_MTE3` 直接乒乓、无 `uGap > 0`。
2. **`L1` → `M1` 二分排障**
   - `L1` RE 后，在 `M1` 中完全移除了 `BytePlan 18432`（`TPipe` 180 KB 超限）与 `RawSeedGeneral`（Tests 1–5 倒退），Kernel 与 `H2` 逐字节一致，但 `M1` 仍 RE。
   - 结论：**即使不改 Kernel，降低 `MakePlan` `grain`（导致 `CTD_GRID` 中 `g.depth` 从 1 切到 2 触碰 `176 KB` `TPipe` 临界）或放宽 `BatchGatherPlan`（`runBytes==16` / 奇数行 `33..63`）本身就会触发隐藏点 RE。**
3. **`N1` 单点隔离（`CTD_GRID` `off32` 优化）**
   - Host 与 `H2` 逐字节一致，仅在 `CTD_GRID` 中做了 `shiftBias` 512B 移位（并在同一分支内联两次 `GridTranspose`），隐藏点 RE。
   - 指向：`GridTranspose` 含重型 `TPipe` 对象，同分支两次内联易触碰 32 KB AIV 栈帧上限（`ACL 361001`），或 `shiftBias` 切片在隐藏测例边界越界。
4. **`N2` 单点隔离（`RawNLast`）**
   - Host 与 `CTD_GRID` 与 `H2` 均逐字节一致，且 `RawNLast` 已经排除了 `TPipe`、`TransDataTo5HD`、`dstGap != 0`、`> 160.25 KB` UB、`nBurst > 4095` 五大已知雷区，但隐藏点依然 RE。
   - 指向 `RawNLast` 独有的 3 个底层原语用法在 910B 实机隐藏形状上存在未公开硬件约束：
     1. `PIPE_MTE2 <-> PIPE_MTE3` 直接 `set_flag/wait_flag` 双缓冲乒乓（无 `PIPE_V` 间隔）；
     2. `copy_gm_to_ubuf_align_b8` 使用 `uGap > 0`（`dstStride != 0`）或 `lenBurst = 80 KB / 128 KB`（超过 `H2` 已验证的 `64 KB`）；
     3. `copy_ubuf_to_gm_align_b8` 在 `dense == false`（`run < pitch`）下以 `nBurst = count > 1` 写出非 32B 对齐 `run`。

---

## 3. Roofline 57.57 → 80.00 定量差距与下一步路线

- **分数与加速比换算**：`50.62 (1.98×)` → `57.57 (1.74×, 1.14×提速)` → `80.00 (1.25×)`，全题仍需 **`1.39×` 整体提速**；因公开 Tests 1–5 已达 `77.03` 分，隐藏测试点 6–50（均分 `55.41`）需 **`1.44×` 提速**。
- **910B3 实测瓶颈（`roofline500.csv`）**：`>= 1 MB` 测例中，Path R 带宽利用率中位数仅 `31.1%`（498 GB/s），Path T（矩阵转置）仅 `16.9%`（270 GB/s，`mat_512x512_dt0_off32` 仅 `9.8%`）。
- **下一步策略（严禁盲试）**：
  1. **暂停无实机报错日志的 Raw 内核手写与 CANNJudge 盲猜**：将 `M1` / `N1` / `N2` 带到 910B 实机（或带 `msprof` / `plog` 的环境），直接抓出 `ACL` 错误码（区分栈溢 `361001`、UB 越界、还是 `copy_*_align_b8` 参数非法），一次性把隐藏点 RE 根因看穿。
  2. **以 `V716_H2_ULTRA_BATCH` (57.57) 为唯一安全主干**：后续任何合入 `H2` 的优化（尤其是冲 80 分必须拿下的大尺寸 Path T 5HD 转置与 Path R 大搬运带宽）必须先在实机 500 形状压测 0 报错 + 确认带宽提升，再执行双遍假设-RE 审查后提交 CANNJudge。
