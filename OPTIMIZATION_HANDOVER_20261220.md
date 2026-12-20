# Ascend 910B3 算子赛（2323 / 2326 / 2327）优化总日志、实机数据与交接手册

- **整理时间**：2026-12-20 15:25 CST
- **Gemini 网页版交接入口**：`GEMINI_WEB_HANDOVER_20261220.md`（含最新战绩、榜单反推、RE 定位与三题开局提示词）
- **目标平台**：Ascend 910B3（CANN 9.1.0，BiSheng CCE，48 AIV，192 KiB UB，实测发射下限 ≤ `2.14 µs`）
- **实机原始归档目录**：
  - Stage-2 全量（12 变体）：`xray_910b3/stage2_910b3_results/`（`STAGE2_GATE_REPORT.md`、`XRAY_REPORT_910B3.md`、`XRAY_SUMMARY_910B3.json`）
  - Stage-2.5 (`S2D`) + 首次真 `mssanitizer`（6 变体）：`xray_910b3/stage25_910b3_results/`
  - Stage-3 + 全量真 `mssanitizer` + `elf_audit.json`（8 变体）：`xray_910b3/stage3_910b3_results/`
- **分题详报**：
  - 2323（ConfusionTransposeD）：`2323/OPTIMIZATION_LOG_AND_ROADMAP_2323.md`
  - 2326（LayerNormV3）：`2326/OPTIMIZATION_LOG_AND_ROADMAP_2326.md`
  - 2327（MultilabelMarginLoss）：`2327/OPTIMIZATION_LOG_AND_ROADMAP_2327.md`

---

## 一、三题当前总览与最新成果

| 题号 | 算子 | 历史最高/基准包 | 最新线上最好成绩 | 当前 TBest (T1–T5, µs) | 最新已打包候选（待下轮 910B3 验货） |
|---|---|---|---|---|---|
| **2323** | `ConfusionTransposeD` | `2323/历史压缩包/ConfusionTransposeD_2323_V736_V731_NLAST_GRAIN2048.zip`（12/18 `59.53`，衰减后 `~54.23–54.41`） | `54.23` (`S2A`) / `54.15` (`S3A`, 50/50 PASS) | `3.35 / 3.24 / 3.28 / 3.32 / 3.24` | 待 Codex 8:17 AM 额度重置后产出 `2323/stage4_v772/` (`S4A` + `S4B`) |
| **2326** | `LayerNormV3` | `2326/历史压缩包/LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip`（线上 `V56B=51.28`, `V58A=51.54`） | `51.54` (`V58A`) / `50.90` (`S3A`, T5 `-10.3%`)；`S4` 测出 **`T2=4.24 µs` 新 PB** 但 T3 `100% WA` | `3.48 / 3.53 / 3.46 / 3.56 / 3.55` | `2326/stage4_v65/2326_S4A_CLEAN_PIPE_BF16_CLEAN38.zip` & `2326_S4B_ZERO_TPIPE_TINY_AND_WIDEBF16_CLEAN38.zip`（**先在 910B3 修 T3 `PackColumns` 100% WA 再交榜！**） |
| **2327** | `MultilabelMarginLoss` | `2327/历史压缩包/MultilabelMarginLoss_2327_v47.0_C1_submit.zip`（12/18 `33.67`，衰减后 `v57_01=29.43`） | **`29.33`**（**`S4_V2`**，50/50 PASS，Rank 313，**T1/T3/T4/T5 全部刷新个人最快纪录！**） | `3.11 / 3.15 / 3.11 / 3.06 / 3.18` | `2327/stage4_v61/2327_S4A_ZERO_TPIPE_ALLDTYPE_V2_CLEAN38.zip` & `2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip`（需在 910B3 补跑 `msprof` + 真 `mssanitizer` 并区分 A/B 各自线上分） |

---

## 二、线上 CANNJudge 实测完整台账（2026-12-19 ~ 12-20）

### 2323 (`ConfusionTransposeD`)
| 提交时间 | 版本 | 状态 / ID | 分数 | T1–T5 (µs) | 结论 |
|---|---|---|---|---|---|
| 12/19 18:06 | 历史对照 (RE) | `Runtime Error` (`2060012`) | — | `4.83 / 3.88 / 4.30 / 4.61 / 4.43` | 隐藏点 RE |
| 12/19 18:14 | `V736` 系基准 | **50/50 PASS** | **54.41** | `4.99 / 4.03 / 4.21 / 4.25 / 4.21` | 稳定基线 |
| 12/20 01:59 | `2323_S2B` (`off32` `WriteBand`/`PhysicalCut`) | `Runtime Error` (`2069432`) | — | `4.84 / 3.89 / 4.20 / 4.33 / 4.17` | **反证 CANNJudge 必有 `y % 512 != 0` 隐藏点**，且 `S2B` 存在越界/步长缺陷 |
| 12/20 02:14 | `2323_S2A` (`V736` Host + `V767` Kernel) | **50/50 PASS** | **54.23** | `5.09 / 3.96 / 4.29 / 4.42 / 4.27` | 安全通过，50/50 基准 |
| 12/20 02:34 | `2323_S2D` (放宽 4 行 `useHalf5HD`) | `Runtime Error` (`2070312`) | — | `5.02 / 3.93 / 4.15 / 4.35 / 4.28` | 即使 910B3 `65/65` + `14/14 mssanitizer` 全过，放宽 5HD 仍在隐藏点 RE |
| 12/20 03:53 | `2323_S3A` (`S2A` + 严格 3D batch 5HD) | **50/50 PASS** | **54.15** | `4.90 / 3.87 / 4.26 / 4.44 / 4.40` | 彻底消灭 `S2D` 隐藏 RE，但 `+16` 行改动过保守未能提分 |

### 2326 (`LayerNormV3`)
| 提交时间 | 版本 | 状态 / ID | 分数 | T1–T5 (µs) | 结论 |
|---|---|---|---|---|---|
| 12/20 00:14 | `V56B` 复交 | **50/50 PASS** | **51.28** | `4.36 / 4.42 / 9.62 / 4.29 / 10.90` | 稳定高分基线（`V58A` 曾达 `51.54`） |
| 12/20 02:40 | `2326_S2D` | **50/50 PASS** | **50.05** | `4.32 / 4.37 / 9.97 / 4.45 / 9.84` | **实锤 T5 为 BF16+FP32 混精（`10.90→9.84 µs`, `-10.5%`）**；但 `wide_fp16_8192 +62.8%` 与非混精分支拖低总分 |
| 12/20 03:34 | `2326_P_BF16_FP32_DIAGNOSTIC` | `Wrong Answer` (`2071386`) | — | `T1=4.25, T2=4.31, T3=4.87 (57.29% WA)` | **核心源码无 bug，100% 实锤 CANNJudge 2326 严格要求顺序 BF16 舍入**，禁用纯 FP32 `WholeReduceSum` 替代 BF16 |
| 12/20 03:57 | `2326_S3A` (独立混精 key + `SCH_MODE_10`) | **50/50 PASS** | **50.90** | `4.37 / 4.32 / 9.38 / 4.25 / 9.78` | **T2/T3/T4/T5 全胜 V56B**；总分比 V56B 低 0.38 源于 3 行激进拆核阈值 + `T2`/`wide_fp32_8192` 轻微退化 |
| 12/20 04:23 | `2326_S3B` (`RawFold` 标量 UB) | **50/50 PASS** | **48.85** | `4.43 / 4.37 / 32.34 / 4.35 / 31.48` | **重大破案**：精准命中 T3 & T5（证明二者均满足 `cores==1, W<=64, R*W<=512`），但证实标量 UB 软件 RNE 慢 3.4×，路线枪毙 |
| 12/20 05:40 | `2326_S4` (`S4A` 或 `S4B`) | `Wrong Answer` (`2072511`) | — | `T1=4.38, T2=4.24 (新PB!), T3=9.95 (100% WA)` | **`ColdTiny` `noinline` 将 T2 压至 `4.24 µs` 新纪录！** 但 T3 100% WA 暴露 910B3 上 `PackColumns`/`TransDataTo5HD` 或 `EVENT_ID0` 有真机语义差异（CPU 模拟未覆盖） |

### 2327 (`MultilabelMarginLoss`)
| 提交时间 | 版本 | 状态 | 分数 | T1–T5 (µs) | 结论 |
|---|---|---|---|---|---|
| 12/19 22:32 | `v57_01` 之前对照 | **50/50 PASS** | `28.00` | `5.48 / 4.99 / 6.36 / 5.80 / 7.44` | `v57_01` 当日早些时候 `29.43` |
| 12/20 02:59 | `2327_S2D` | **50/50 PASS** | `28.64` | `5.38 / 5.07 / 6.51 / 5.70 / 7.42` | `StageTiny` 与 `SmallTinyLoss` 共置 key 造成 I-cache 膨胀 |
| 12/20 04:00 | `2327_S3A` | **50/50 PASS** | `28.78` | `5.61 / 5.29 / 6.76 / 6.52 / 7.58` | 隐藏点略涨，但 `StripeTiny` 拖慢线上全部 T1–T5 |
| 12/20 04:49 | `2327_S3B` | **50/50 PASS** | `28.55` | `5.58 / 5.33 / 6.88 / 6.54 / 7.73` | 实机 `M16384 -40.8%` 却掉分，**反证线上以小 shape 与中等 `C=128..512` 为主** |
| 12/20 05:05 | `2327_S4A / S4B` (初版) | **CE** | — | — | `ld.lld: duplicate symbol: StageTinyExactCold`（自由 `noinline` 漏写 `static`） |
| 12/20 05:44 | **`2327_S4_V2`** (`static` 修复版) | **50/50 PASS** | **`29.33`** (Rank 313) | **`5.21 / 5.03 / 6.22 / 5.61 / 6.96`** | **大胜利！T1 (`5.21`)、T3 (`6.22`)、T4 (`5.61`)、T5 (`6.96`) 全部刷新个人历史最快，单次暴涨 `+0.78` 分追平基准！** |

---

## 三、910B3 实机与真 `mssanitizer` 关键汇总

| 轮次 | 变体 | Verify | 真 `mssanitizer` | Geomean vs PB | 核心亮点 | 最大回退 |
|---|---|---|---|---|---|---|
| Stage-2.5 | `2323_S2D` | `65/65` | PASS (14/14, 0 err) | `1.103x` | `grid5HD -63.2%`, `batch5HD_3d -22.4%` | `+2.5% (T3)`（但线上隐藏 RE） |
| Stage-3 | `2323_S3A` | `65/65` | PASS (14/14, 0 err) | `1.093x` | `grid5HD -59.0%`, `batch5HD_3d -25.0%`, `batch5HD_4d -16.2%` | `+11.4% (grid_256x1024_off32)` |
| Stage-2.5 | `2326_S2D` | `40/42` | PASS (14/14, 0 err) | `1.057x` | `transformer_bf16_768 -58.2%`, `hunt_fp16_mixed -25.1%` | `+62.8% (wide_fp16_8192)` |
| Stage-3 | `2326_S3A` | `40/42` | PASS (16/16, 0 err) | `1.092x` | `transformer_bf16_768 -58.0%`, `wide_fp16_8192 -0.2%`（修复）, `hunt_bf16_row` 修复 | `+9.1% (T2)`, `+3.8% (wide_fp32_8192)` |
| Stage-3 | `2326_S3B` | `40/42` | PASS (16/16, 0 err) | `0.818x` | 验证 `RawFold` 真机与线上一致 | `+213.7%` (标量 UB 慢 3×) |
| Stage-2.5 | `2327_S2D` | `33/33` | PASS (16/16, 0 err) | `1.188x` | `R4096_t200 -71.9%`, `R4096_t4 -64.2%`, `B512 -17.4%` | `+9.0% (B256_t150_fp16)` |
| Stage-3 | `2327_S3A` | `33/33` | PASS (16/16, 0 err) | `1.231x` | `R4096_t200 -72.8%`, `B512_t16 -39.4%` | `+13.2% (dup_oob)`, `+11.4% (B512_t2)` |
| Stage-3 | `2327_S3B` | `33/33` | PASS (16/16, 0 err) | **`1.284x`** | `noinline` 令 `M16384_t1 -40.8%` (`I$ 10.7%→0.8%`), `R4096_t200 -73.6%` | `+16.3% (dup_oob)`, `+10.8% (B256_t150)` |

---

## 四、已踩深坑与永久工程红线（严禁重复踩坑！）

### 1. 编译器 / 链接器 / 工具链铁律
- **自由 `noinline` 必须加 `static`**：CANN 为每个 TilingKey 单独编 `.o` 再由 `ld.lld` 合并。头文件中任何**非成员、非模板**函数若写 `__aicore__ __attribute__((noinline))` 而漏写 `static`，**必报 `ld.lld: duplicate symbol` CE**！正确写法：`static __aicore__ __attribute__((noinline))`。
- **上榜前必过 910B3 真机 Verify + `mssanitizer`**：CPU 模拟器无法捕获真机硬件指令语义差异（如 `2326_S4` 的 `TransDataTo5HD` / `EVENT_ID0` 导致线上 T3 `100% WA`，尽管 CPU 模拟 8,762 例 0 字节差！）。
- **CANN 9.1.0 `mssanitizer` 语法**：目标程序前必须加 `--` 分隔符（`mssanitizer --tool=memcheck --log-level=warn --log-file=... -- <bin> --case ...`）。
- **CANN 9.1.0 `msprof` 解析**：`xray_910b3/parse_xray.py` 必须严格优先取 `aiv_*` 列，不能读 `aic_* = 0`。
- **MinGW 路径陷阱**：Windows 含中文路径（`算子赛`）时 `g++` 必须在 `cwd` 下使用相对路径 `-o test.exe`。
- **Windows SSH 管道**：禁止 `Popen(text=True)` 向远端 `bash -s` 灌脚本（会注入 `\r\n`），必须二进制写入纯 LF。
- **包合规底线**：38 文件全在 `code/` 下、0 `\r`、0 `.orig/.rej`、CRC 校验无误、唯一 `REGISTER_TILING_DEFAULT`、禁用 `sqrtf`/`fabsf`/`Rsqrt`/`Reciprocal`/无注解 lambda、通过 `2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py`；严禁修改 `2323/code/`、`2326/code/`、`2327/code/`、`ICT/rotate_turn.py` 及 `*/历史压缩包/*`。

### 2. 已证伪的死路（NEVER RETRY）
- **2323**：把 `T1–T4` 路由进标量 `CTD_SMALL`（`T3 +88.9%`）；`V753` bank-pad（对齐 grid 慢 `+13%`）；无保护直接放宽 4 行 `useHalf5HD`（`S2D` 隐藏 RE）；未经全偏移验证直接上 `S2B` `PhysicalCut`/`WriteBand`（`S2B` 隐藏 RE）。
- **2326**：用纯 FP32 `WholeReduceSum` 算 BF16（线上 `57.29% WA`）；用标量 UB 软件 RNE（`RawFold` 实机/线上 `30–32 µs` 慢 3.4×）；对 `myRows == 1` 的单行宽 BF16 强走 `PIPE_V` `OrderedStep`（`+86%` 慢于标量）。
- **2327**：对 `C >= 32` 通用走标量 `StageTiny`（`T3–T5/B1` 暴涨 `+47%..+224%`）；删 `VecMax1D`/`useTilePrune`（`M16384 +12..16%`）；把 `StageTiny` 和 `SmallTinyLoss` 共置同一个 key（`T5 +0.9 µs`）；对 `C=256` 套 `workDiv=1024`（`B256_t150 +51%`）。

### 3. Antigravity ↔ Codex 协同最佳实践
- **Codex 强项（把 ~85% 重活全交给 Codex）**：大代码重构、逐行源码审计、编写高覆盖本地 CPU 对照/fuzz、按硬规格单落地多文件编码。
- **Codex 短板（必须由 Antigravity 把控）**：开放式提分命题容易极度保守（例如 `2323_S3A` 仅改 16 行、`2326_S3B` 锁死 `elems<=512`）；脱离真机易误判微架构耗时；无法直接跑 910B3 与查真机头文件。
- **高效打法**：每次单题独立派发（`timeoutSec: 540–600`，避免三题合派超时），下达**硬规格军令状**（写死要改的路径、禁止缩门槛、要求 `static noinline`），交包后做 10 秒 diff 反保守终审，统一上 910B3 跑真机编译 + `msprof` + 真 `mssanitizer` 后再交榜。

---

## 五、下轮启动清单（8:17 AM Codex 额度重置后立即可做）

1. **P0 · `2326` Stage-4.5 排雷提分（最快见分！）**
   - 上 910B3 实测 `2326_S4A` 与 `2326_S4B`，10 秒锁定 `T3 100% WA` 是 `PackColumns`（`TransDataTo5HD` `dstRepStride`/布局）还是 `EVENT_ID0` 复用还是 `FoldColumns` 的边界问题；
   - 修通 T3 后保留 **`ColdTiny` `noinline`（已线上实测将 T2 压至 `4.24 µs` 新 PB！）** + 回滚 `S3A` 3 行 Host 阈值 + `wide_fp32_8192` 独立 key 11 + 原地转置 Pass-2 + 3 组交错 `FoldColumns`，目标直接冲破 `51.54 → 55+`。
2. **P0 · `2327` Stage-4 实机验证 + Stage-5 冲 `40+`**
   - 在 910B3 跑通 `2327_S4A_V2` & `2327_S4B_V2`（核验 `msprof` + 真 `mssanitizer 0 err`，确认线上 `29.33` 究竟是 A 还是 B，另一个也交榜对照）；
   - Stage-5 全面瞄准线上主战场——**小 shape（T1–T5 `5.0–7.0 µs → 3.5 µs`）**与**中等 `C=128..512`（`B256/B512`）**：把零 `TPipe` 裸 UB + 向量化（`vadds`/`vmaxs`/无 `TPipe` `LocalTensor`）推进到 `C <= 128` 全 dtype，彻底填平与榜首 `3.06–3.18 µs` 的剩余 `2–3.8 µs` 鸿沟！
3. **P1 · `2323` Stage-4 打破保守（`54.23 → 65+`）**
   - 让 Codex 产出 `2323/stage4_v772/`：`S4A`（消除 `S3A` 回退 + `static noinline` 压平 `T1–T5` `I$=10–16%` + 小 shape 零 `TPipe` 快路径逼近 `3.3 µs`）与 `S4B`（查清 `S2B` 隐藏 RE 根因后的全偏移安全 `off32` 加速 + 安全 4D 5HD）。
   - 同时可从 910B3 抽取 CANN 9.1.0 裸 CCE 向量/UB 头文件签名喂给 Codex，彻底打通三题的极限零 `TPipe` 向量化！
