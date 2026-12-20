# 2326 (`LayerNormV3`) 优化日志、910B3 实机数据与下一步突破路线

- **整理时间**：2026-12-20 12:45 CST
- **真实高分基线（PB）**：`2326/历史压缩包/LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip`（910B3 较 `V56B` 快 `+5.02%`；线上 `V56B=51.28`，`V58A=51.54`）
- **线上 TBest (T1–T5)**：`3.48 / 3.53 / 3.46 / 3.56 / 3.55 µs`
- **最新关键成果**：
  - `2326_S3A`：线上 50/50 PASS `50.90`，**T2/T3/T4/T5 全胜 `V56B`**（T5 `10.90→9.78 µs`，`-10.3%`），910B3 `transformer_bf16_768 -58.0%`（`195→82 µs`），`wide_fp16_8192` 回退彻底修复。
  - `2326_S4` (`stage4_v65/`)：线上 0 CE，**`T2 = 4.24 µs` 刷新个人最快纪录**（`-4.1%` vs `V56B 4.42`），但 T3 在真机报 `100.00% WA`（`ID: 2072511`，尚未跑 910B3 verify 直接交榜所致）。
  - `2326_S4C_SAFE_SHIP`（2026/12/20 12:36:37，Rank 158）：线上 **50/50 PASS `50.58`**（`4.30 / 4.44 / 9.40 / 4.47 / 9.89 µs`）。**实锤排除** Host 阈值回滚 / `SCH_MODE_11` / `ColdTiny` / `EVENT_ID0` 的精度嫌疑（`T3 100% WA` 100% 锁定在 `S4A/S4B` 的 BF16 路径改动）；同时证伪“仅靠 `S4A` `ColdTiny noinline` 即可复现 `T2=4.24 µs`”（`T2`/`T4` 反增 `+0.12/+0.22 µs`，反向印证 `2072511` 的 `T2=4.24 µs` 来自 `S4B` 裸 DMA `TinyRead/TinyWrite`）。

---

## 一、版本演进与线上 / 实机全记录

| 版本 | 路径 | 改动核心 | 910B3 Verify & `mssanitizer` | 910B3 Geomean vs `V57A` | 线上 CANNJudge | 结论 |
|---|---|---|---|---|---|---|
| `V56B / V57A / V58A` | `历史压缩包/` | PB 基线 | `V57A: 38/42` (`hunt_*_row` 507035) | `1.000x` | `V56B=51.28`, `V58A=51.54` | 稳定高分基准 |
| `2326_S2A / S2B / S2C` | `stage2_v63/` | 探索多行 `OrderedStep` / 混精 | `40/42` (修 `507035`) | `0.970–0.984x` | 未交 | 误把单行宽 BF16 送入 `PIPE_V`（`+86%` 暴涨） |
| `2326_S2D` | `stage2_v63/2326_S2D_VEC_MULTIROW_AND_MIXED_CLEAN38.zip` | 修复宽 BF16 回退（`reChk>=rsChk+3`）+ 多行 `AddImpl/CastImpl` + 混精 | `40/42`, **PASS 14/14** | `1.057x` (`768 -58.2%`) | **`50.05` PASS** (`T5=9.84 µs`) | 实锤 T5 为 BF16+FP32 混精；但 `wide_fp16_8192 +62.8%` 且运行时 `if(mixed)` 拖慢非混精 |
| `2326_P_BF16_FP32_DIAGNOSTIC` | `stage3_v64/2326_P_BF16_FP32_DIAGNOSTIC_CLEAN38.zip` | 仅将 `TinyBf16` 规约改为 FP32 `WholeReduceSum` | 静态核查 0 bug | — | **`57.29% WA`** (`2071386`, `T3=4.87 µs`) | **永久定案：CANNJudge 2326 严格要求顺序 BF16 舍入** |
| `2326_S3A` | `stage3_v64/2326_S3A_MIXED_KEYS_CLEAN38.zip` | 恢复 `V57A` 64B 读头 + 独立混精 key 8/9 + `SCH_MODE_10` 修 `wide_fp16_8192` | `40/42`, **PASS 16/16** | `1.092x` | **`50.90` PASS** (`4.37/4.32/9.38/4.25/9.78`) | T2–T5 全赢 V56B；仅因隐藏分布/回退少 0.38 分 |
| `2326_S3B` | `stage3_v64/2326_S3B_ZERO_TPIPE_BF16_TINY_CLEAN38.zip` | `S3A` + 零 `TPipe` 标量 UB `RawFold` (`cores==1, R*W<=512`) | `40/42`, **PASS 16/16** | `0.818x` | **`48.85` PASS** (`T3=32.34, T5=31.48`) | **实锤 T3/T5 均满足 `cores==1, W<=64, R*W<=512`**；彻底枪毙标量 UB 软件 RNE |
| `2326_S4A` | `stage4_v65/2326_S4A_CLEAN_PIPE_BF16_CLEAN38.zip` | 回滚 `S3A` 3 行 Host 阈值 + `wide_fp32_8192` key 11 + `ColdTiny noinline` + `TinyBf16` 去二次 `Gather`/去 `Brcb` + 3 组交错 `static FoldColumns` | CPU 8,762 例 0 字节差（**待 910B3 实测**） | — | `S4` 之一 `ID: 2072511`：**`T2=4.24 µs` 新 PB**，T3 `100% WA` (`9.95 µs`) | 必须先在 910B3 定位 T3 `100% WA`（重点查 `PackColumns` `TransDataTo5HD` / `byRow` / `FoldColumns`） |
| `2326_S4B` | `stage4_v65/2326_S4B_ZERO_TPIPE_TINY_AND_WIDEBF16_CLEAN38.zip` | `S4A` + `TransDataTo5HD<uint16_t>` (`gather=0`) + `TinyRead/TinyWrite` 裸 DMA | CPU 8,762 例 0 字节差（**待 910B3 实测**） | — | 同上（结合 `S4C` 反向印证 `2072511` 极可能是 `S4B`） | `TinyRead/TinyWrite` 裸 DMA 疑似 `T2=4.24 µs` 真因 |
| `2326_S4C_SAFE_SHIP` | `2026/12/20 12:36:37` 提交（Rank 158） | `S4A` Host 3 行回滚 + `SCH_MODE_11` + `LayerNormV3Tiny/MixedTiny` `ColdTiny noinline` & `EVENT_ID0`，BF16 全部回退为 `S3A` 已验证版 | — | — | **`50.58` PASS** (`4.30/4.44/9.40/4.47/9.89`) | **50/50 PASS**：① 100% 锁定 `T3 WA` 在 `S4` BF16 路径；② `T1` 降到 `4.30 µs`，但 `T2/T4` 反增至 `4.44/4.47 µs`，证明单独 `S4A` `ColdTiny noinline` + Host 回滚未能复现 `T2=4.24` 且总分反低 `S3A` `0.32` 分（叠加隐藏点 `TBest` 下压） |
| `2326_S5A` | `stage5_v66/2326_S5A_FP32_BF16_BASELINE_CLEAN38.zip` | 100% 纯 FP32 `WholeReduceSum`（无中间 BF16 截断）+ 恢复 `V57A` 拆核阈值 + `ColdTiny` | CPU 8,800 例 PASS | — | **`61.46% WA`** (`2079559`, `T1=4.38, T2=4.56, T3=4.69`) | T1/T2 均 PASS，T3 仍 `118/192` WA；需查清是 `TinyFast`/`WholeReduceSum` 硬件 Bug 还是 T3 极端数值 |
| `2326_S5C_V2` | `stage5_v67/` | `S3A` 回滚 3 行 Host 阈值 + `ColdTiny` + 保持顺序 BF16 | CPU PASS | — | **`49.93` PASS** (Rank 169, `4.35/4.47/9.49/4.40/9.96`) | **实证 `S3A` 的 3 行 Host 阈值值 `+0.97` 分，严禁回滚！** |
| **`2326_G1A`** | `gemini_g1/2326_G1A_HYBRID_REG_RNE_CLEAN38.zip` | 基于 `S3A`（保留 Host 阈值）+ `TinyBf16` 4 行寄存器无分支 RNE + `WideTiled` 4× `FastFoldTileBf16` + 标量参数预取修复 | CPU 8,762 例 0 字节差 | — | **`50.75` PASS** (Rank 158, `4.42/4.45/15.75/4.34/15.58`) | **重大利好！** 尽管 T3/T5 标量 RNE 拖慢丢了 `~1.15` 分，总分仍达 `50.75`，**实锤 `WideTiled` `FastFoldTileBf16` 在隐藏点净涨 `+1.0~+1.5` 分！** 下步把 `TinyBf16` 换回 `PIPE_V` 即可立破 `52+` |

---

## 二、910B3 实机逐例画像（Stage-3：`stage2-20261219-195124-105503`）

| Case | 桶 | `V57A` (µs) | `S3A` (µs) | 变化 | `S3B` (µs) | 流水线画像 (`S3A`: `blk / scl / vec / m2 / m3 / I$`) | 瓶颈定性 |
|---|---|---|---|---|---|---|---|
| `T1` | public | 5.14 | 4.84 | `-5.8%` | 5.10 | `1 / 0.468 / 0.064 / 0.173 / 0.074 / I$=0.197` | **I$miss 19.7% + SCALAR** |
| `T2` | public | 5.06 | 5.52 | `+9.1%` | 5.42 | `1 / 0.430 / 0.072 / 0.149 / 0.062 / I$=0.195` | **I$miss 19.5% + SCALAR（S4 已在线上压到 4.24 µs!）** |
| `T3` | public | 9.58 | 9.60 | `+0.2%` | 29.90 | `1 / 0.378 / 0.461 / 0.088 / 0.036 / I$=0.063` | **VEC-BOUND（顺序 BF16 串行 PipeBarrier）** |
| `T4` | public | 5.86 | 5.54 | `-5.5%` | 5.46 | `1 / 0.408 / 0.059 / 0.162 / 0.064 / I$=0.201` | **I$miss 20.1% + SCALAR** |
| `T5` | public | 9.76 | 9.66 | `-1.0%` | 25.26 | `1 / 0.426 / 0.456 / 0.066 / 0.025 / I$=0.064` | **VEC-BOUND（混精顺序 BF16）** |
| `hunt_bf16_mixed` | hunter | 11.38 | **9.80** | **`-13.9%`** | 29.32 | `1 / 0.358 / 0.483 / 0.079 / 0.034 / I$=0.070` | VEC-BOUND |
| `hunt_bf16_nostats` | hunter | 9.50 | 9.40 | `-1.1%` | 29.80 | `1 / 0.380 / 0.466 / 0.087 / 0.036 / I$=0.066` | VEC-BOUND |
| `hunt_bf16_partial` | hunter | 17.58 | 17.20 | `-2.2%` | 17.06 | `1 / 0.579 / 0.272 / 0.046 / 0.020 / I$=0.047` | SCALAR-BOUND |
| `hunt_bf16_row` | hunter | FAIL | **49.22** | 修复 | 49.30 | `1 / 0.920 / 0.003 / 0.000 / 0.034 / I$=0.006` | SCALAR-BOUND |
| `hunt_fp16_mixed` | hunter | 7.10 | **5.42** | **`-23.7%`** | 5.20 | `1 / 0.484 / 0.063 / 0.160 / 0.067 / I$=0.226` | **I$miss 22.6% + SCALAR** |
| `transformer_bf16_768` | transformer | 195.14 | **82.02** | **`-58.0%`** | 81.16 | `32 / 0.247 / 0.824 / 0.004 / 0.003 / I$=0` | **VEC-BOUND** |
| `transformer_bf16_4096` | transformer | 429.45 | **430.21** | `+0.2%` | 431.07 | `32 / 0.249 / 0.837 / 0.017 / 0.006 / I$=0.001` | **VEC-BOUND（核心大头：430 µs!）** |
| `wide_bf16_8192` | wide | 448.55 | **448.57** | `+0.0%` | 448.61 | `8 / 0.992 / 0.005 / 0.001 / 0.001 / I$=0` | **SCALAR-BOUND（核心大头：448 µs!）** |
| `wide_bf16_32768` | wide | 1783.38 | **1783.86** | `+0.0%` | 1784.36 | `8 / 0.993 / 0.005 / 0.002 / 0.001 / I$=0` | **SCALAR-BOUND（1784 µs!）** |
| `wide_fp16_8192` | wide | 10.08 | **10.06** | `-0.2%` | 9.72 | `40 / 0.597 / 0.087 / 0.119 / 0.040 / I$=0` | 已修复 S2D `+62.8%` |
| `wide_fp32_8192` | wide | 8.50 | 8.82 | `+3.8%` | 9.40 | `40 / 0.564 / 0.084 / 0.132 / 0.049 / I$=0.002` | S4 已拆出 key 11 修复 |

---

## 三、下一步优化思路（Stage-4.5 / Stage-5，目标：`51.54 → 60+`）

1. **P0 · 在 910B3 上验证 `S4B` 的裸 DMA 收益与 `S4` T3 `100.00% WA` 根因**
   - `S4C_SAFE_SHIP`（`50.58` PASS）已彻底确认：`T3 100% WA` **100% 出在 `S4A/S4B` 的 BF16 路径**（`PackColumns` `TransDataTo5HD<uint16_t>` / `byRow` 原地广播 / `FoldColumns`）；同时单独 `S4A` 的 `ColdTiny noinline` 反而使 `T2`/`T4` 略退（`4.44/4.47 µs`），说明 `2072511` 的 `T2=4.24 µs` 收益来自 `S4B` 的 `TinyRead/TinyWrite` 裸 DMA（及跳过标量参数 DMA）。
   - 下轮直接上 910B3 实测验证 `S4B` 的 `TinyRead/TinyWrite`（不带未修的 BF16 路径），并用单变量对照定位 `PackColumns` / `byRow` / `FoldColumns` 的真机 WA 点。
2. **P1 · 真正突破 `transformer_bf16_4096` (`430 µs`) 与 `wide_bf16_8192` (`448 µs`)**
   - **`FoldColumns` 升级为真正跨 `64`-row chunk 的 3 路软件流水**：当前 `FoldColumns` 对 `rows <= 24` 只是把一条向量拆成 `8+8+8`，仍保留 3 次 `PipeBarrier`；而在 `transformer_bf16_768/4096` 中当每核处理 `>= 3` 个 64 行块时，交错 3 个独立 64 行块可真正把 `PipeBarrier<PIPE_V>()` 次数砍掉 **3×**（完全 0 ULP 位精确）！
   - **`wide_bf16_8192` (`8×8192`) 聚核验证**：当前 `blk=8` 每核 1 行被迫跑 448 µs 标量；在 910B3 上直接 A/B 实测将 `8×8192` 聚成 `1–2` 核（每核 4–8 行）走向量 `OrderedStep` / `FoldColumns`，验证能否从 `448 µs` 直接腰斩！
3. **P2 · 终极思考：为何榜首 `2326` T3/T5 能做到 `3.46 / 3.55 µs`？**
   - 我们已证实 `T3`/`T5` 均满足 `cores==1, W<=64, R*W<=512` 且需严格顺序 BF16。`TinyBf16` 目前 `9.38 µs`（`scl=0.38, vec=0.46`）里有 ~3.5 µs 是 `TPipe` + `Gather`×2 + `Brcb`，其余 ~6 µs 是 `2 × W × 3` 次串行 `PipeBarrier<PIPE_V>()`。
   - 一旦把 `TransDataTo5HD<uint16_t>` 在 910B3 真机调通（零 `Gather`）+ 去掉 `TinyBf16` 的 `TPipe` 初始化 + 合并 `x-mean` / `(x-mean)^2` 在转置布局原地完成，预计可先将 `T3/T5` 从 `9.38–9.78 µs` 砍到 `5.5–6.5 µs`；后续可在 910B3 上探查 CANN 9.1.0 是否支持硬件 `vadd` BF16 一步舍入指令（若硬件支持 1 条指令完成 BF16 加法+舍入，即可省去每列 2 次 `Cast` + 2 次 `PipeBarrier`，直接逼近 `3.5 µs`！）。
