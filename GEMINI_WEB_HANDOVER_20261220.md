# Ascend 910B3 算子赛（2323 / 2326 / 2327）Gemini 网页版交接总控手册

- **更新日期**：2026-12-20 15:25 CST（距 2026-12-28 23:59 决赛截止剩 8 天）
- **目标平台**：Ascend 910B3（CANN 9.1.0，BiSheng CCE，48 AIV，192 KiB UB，实测发射下限 `≤ 2.14 µs`）
- **工作模式**：当前用户改用 **Gemini 网页版**主导分析与写码；本地已有全套 PB 基线包、CPU 模拟器/全量验证脚本与 BiSheng CCE 预检脚本；用户每日有 **50 次 CANNJudge 提交额度**，可采用「本地严检 → 直接交榜拿真实分数 → 迭代」高速闭环。

---

## 一、三题当前战绩与基准基线（截至 2026-12-20 15:25）

| 题号 | 算子 | 线上最高安全基线（50/50 PASS，**一切改动必须从这里派生**） | 我方当前最高分 / 最新有效分 | 线上榜首 `#1` / `#2` | 线上 TBest (T1–T5, µs) | 我方最好 T1–T5 (µs) | T6–T50 隐藏点估算均分 |
|---|---|---|---|---|---|---|---|
| **2323** | `ConfusionTransposeD` | `2323/stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip`（原 PB：`2323/历史压缩包/ConfusionTransposeD_2323_V736_V731_NLAST_GRAIN2048.zip`） | `54.41` (`V736`) / `54.23` (`S2A`) / `54.15` (`S3A`) | `95.06` / `79.30`（`#2–#17: 72.96–79.30`） | `3.35 / 3.24 / 3.28 / 3.32 / 3.24` | `4.81 / 3.87 / 4.18 / 4.25 / 4.21` | **52.1%**（比 `#1` 慢 ~1.92×，比 `#2` 慢 ~1.48×） |
| **2326** | `LayerNormV3` | `2326/stage3_v64/2326_S3A_MIXED_KEYS_CLEAN38.zip`（原 PB：`2326/历史压缩包/LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip`） | `51.54` (`V58A`) / `51.28` (`V56B`) / `50.90` (`S3A`) / **`50.75` (`G1A`, Rank 158)** | `95.13` / `72.13`（`#2–#17: 64.25–72.13`） | `3.48 / 3.53 / 3.46 / 3.56 / 3.55` | `4.30 / 4.24 / 9.38 / 4.25 / 9.78` | **~48%**（被 BF16 顺序舍入锁死宽行 430–1784 µs！） |
| **2327** | `MultilabelMarginLoss` | `2327/stage4_v61/2327_S4A_ZERO_TPIPE_ALLDTYPE_V2_CLEAN38.zip` 或 `2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip`（原 PB：`2327/历史压缩包/MultilabelMarginLoss_2327_v47.0_C1_submit.zip`） | `29.43` (`v57_01`) / **`29.33` (`S4_V2`, Rank 313)** | `92.29` / `66.18` / `57.74` | `3.11 / 3.15 / 3.11 / 3.06 / 3.18` | `5.21 / 5.01 / 6.18 / 5.29 / 6.75` | **26.5%**（平均比 `TBest` 慢 **3.8×**！） |

> **最重要全局规律（榜单反推）**：
> CANNJudge 50 个测试点等权均值（`T1–T5` 仅占 10 分，**隐藏 `T6–T50` 占 90 分**）。只抠 `T1–T5` 天花板最多 `+2~4` 分；真正能拉开 **+15 ~ +35 分** 断层的一定是 **隐藏大/中 shape 与慢路径漏网之鱼**！

---

## 二、最新一轮（12/20 13:30–15:20）线上 CANNJudge 实测完整台账与深度复盘

### 1. `2326 LayerNormV3` — 重大数据信号！
| 时间 | 版本 | 提交 ID | 结果 | 分数 / 排名 | T1–T5 (µs) | 关键发现 |
|---|---|---|---|---|---|---|
| 12/20 03:57 | `2326_S3A` | — | **50/50 PASS** | `50.90` | `4.37 / 4.32 / 9.38 / 4.25 / 9.78` | T2–T5 全胜 V56B；其 3 行 Host 阈值实证值 `+0.97` 分 |
| 12/20 12:36 | `2326_S4C_SAFE_SHIP` | — | **50/50 PASS** | `50.58` (158) | `4.30 / 4.44 / 9.40 / 4.47 / 9.89` | 证明 `2072511` T3 100% WA 全在 `S4` BF16 路径 |
| 12/20 13:35 | `2326_S5A` (100% 纯 FP32 `WholeReduceSum`) | `2079559` | **Wrong Answer** | — | `T1=4.38, T2=4.56, T3=4.69 (61.46% WA)` | T1/T2 均 `0.00%` PASS；T3 即使完全去掉中间 BF16 截断仍 `118/192` WA！ |
| 12/20 14:00 | `2326_S5C_V2` | — | **50/50 PASS** | `49.93` (169) | `4.35 / 4.47 / 9.49 / 4.40 / 9.96` | 回滚 `S3A` 3 行 Host 阈值 + `ColdTiny` 反而掉了 `-0.97` 分 |
| **12/20 14:37** | **`2326_G1A_HYBRID_REG_RNE`** | — | **50/50 PASS** | **`50.75` (158)** | `4.42 / 4.45 / 15.75 / 4.34 / 15.58` | **含金量极高的正负对冲信号（见下方拆解）！** |

#### 🔍 `2326_G1A` (`50.75`) 暴露的两大超级突破口：
1. **隐藏点 T6–T50 实打实暴涨 `+1.0 ~ +1.5` 分！**
   - 看账：`G1A` 在 T3（`9.38 → 15.75 µs`）和 T5（`9.78 → 15.58 µs`）上白白丢了约 **`-1.15` 分**（因为 AIV `PIPE_S` 标量单发射做 192 次 4-op 位运算 RNE，比 `PIPE_V` 64 路向量更慢）；
   - **但总分竟然还是 `50.75`（仅比 `S3A 50.90` 少 `0.15` 分，还反超了 `S4C 50.58` 和 `S5C 49.93`！）**
   - **唯一功臣**：`G1A` 里把 `WideTiled` 宽 BF16（`W=4096/8192/32768`）从标量 `Cast`/`GetValue` 换成了 **4× 展开裸 `__ubuf__ float*` 无分支 RNE (`FastFoldTileBf16`)** + 修复 `TinyBf16` 标量 `gamma/beta` HBM `GetValue(0)` 停顿！
   - **立刻白捡 `+1.2 ~ +1.8` 分（冲破 `52.0+`）的保底操作**：保留 `G1A` 的 `WideTiled` `FastFoldTileBf16` + 标量参数 DMA 修复，**把 `TinyBf16 / MixedTinyBf16` 的 `rows <= 16` 求和回退回 `S3A` 的 `PIPE_V` 版本**！光这一步就能立刻刷出历史最高分！
2. **2326 从 52 冲 70+ 的终极悬案（务必让 Gemini 网页版重点深挖！）**：
   - **铁的物理事实**：排行榜 `#1` (`95.13`) 的 T3 仅 **`3.46 µs`**，`#2–#17` (`64.25–72.13`) 的 T3 全在 **`4.95–5.67 µs`**！在 910B3 上（发射底噪 `2.1 µs`），**任何 48 次串行依赖 BF16 舍入循环都不可能在 `3.46 µs` 跑完**！
   - **为什么我方 `S5A`（纯 FP32 `WholeReduceSum`）跑了 `4.69 µs` 却 `61.46% WA` (`118/192`)，而 `P_BF16_FP32` 跑了 `4.87 µs` 却 `57.29% WA` (`110/192`)？**
   - **高度可疑的 3 个真因（必须逐一查清！）**：
     - **嫌疑 A（最大！）**：检查 `2326_S5A` 与 `P_BF16_FP32` 共用的 `TinyFast` `WholeReduceSum` 路径，在 **`bf16` + `4×48`** 上是否存在 **910B3 硬件级 Bug**（注意：`S5A` 和 `P_BF16_FP32` 从未在 910B3 真机测过，只在 CPU mock 测过！而 `T1(fp32)`、`T2(fp16)` 都过了 `0.00%`，唯独 `T3(bf16)` 挂了 `60%`！重点查：`bfloat16_t` 走 `Cast(..., CAST_NONE)` / `Cast(..., CAST_RINT)`、`WholeReduceSum` `srcRepStride` 单位、`mean`/`rstd` 输出 dtype 是否为 FP32 却误转了 BF16 或反之、`gamma`/`beta` 长度/偏移、`y` 写回精度！）
     - **嫌疑 B**：`aclnnLayerNormV3` 黄金参考是不是 **两阶段 `ReduceSum` / 分块归约**，或者 `var = E[x^2] - E[x]^2` vs `E[(x-mean)^2]`？不可能差 `61%`——BF16 精度容差至少 `4e-3 ~ 8e-3`，正常高斯分布 `48` 个数纯 FP32 与顺序 BF16 的差根本不可能让 **61.46%** 的输出超差，除非输入均值极大（如 `1000 + noise`）**或者代码本身算错了 `mean/rstd/y`！**
     - **排查 1 秒金钥匙**：做一个极小诊断包——**把 `T3` 只改回纯 FP32 `Add` 循环（不用 `WholeReduceSum`，不用 `TinyFast`，就在 `S3A` 现有已通过的 `TinyBf16` 里把两处 `Cast(bf16)->Cast(fp32)` 删掉，保留原 `AddImpl`！）** 交一次榜！
       - 如果 **PASS (`0.00%`)** → **彻底实锤 CANNJudge 2326 允许纯 FP32 算 BF16，`S5A`/`P_BF16_FP32` 只是 `WholeReduceSum`/`TinyFast` 有 Bug！全线改纯 FP32 直接从 51 暴涨到 68–75+ 分！！**
       - 如果 **仍然 `~60% WA`** → **100% 实锤 T3 数据是极端病态数值，必须研究二叉树/分块 BF16 或硬件 BF16 向量归约！**
     - **这一发诊断提交的 ROI 是全赛最高的（值 +20 分），强烈建议作为 Gemini 网页版第一枪！**

---

### 2. `2327 MultilabelMarginLoss` — 隐藏 RE 范围已锁死到极小 Diff！
| 时间 | 版本 | 提交 ID | 结果 | 分数 / 排名 | T1–T5 (µs) | 关键发现 |
|---|---|---|---|---|---|---|
| 12/20 05:44 | **`2327_S4_V2`** | — | **50/50 PASS** | **`29.33` (313)** | `5.21 / 5.03 / 6.22 / 5.61 / 6.96` | **当前最优 50/50 安全基线**，T1/T3/T4/T5 全破 PB |
| 12/20 14:05 | `2327_S6` (`S6A` 或 `S6B`) | `2080352` | **Hidden RE** | — | `5.32 / 5.01 / 6.40 / 5.29 / 6.75` | **`T2=5.01, T4=5.29, T5=6.75 µs` 全部大破纪录！** |
| **12/20 15:11** | **`2327_G1`**（仅把 `StageTiny` `CastImpl` 换回配对解包） | `2082366` | **Hidden RE** | — | `5.39 / 5.09 / 6.18 / 5.75 / 7.10` | **排除 `CastImpl`！RE 100% 锁定在 `S4_V2 → S6` 其余 3 处改动！** |

#### 🔍 `2327` 隐藏 RE 精准定位与破局方向：
- **为什么 `G1` 依然隐藏 RE？** 对比 50/50 PASS 的 `S4_V2` 和 `G1`，剩余改动仅 3 处：
  1. **头号嫌疑：`StripeTiny`（Key 4/5）里的裸 DMA (`copy_gm_to_ubuf_align_b8` / `copy_ubuf_to_gm_align_b8`)**：
     - 重点检查：UB 地址 `xUb.GetPhyAddr()` 是否满足 32B 对齐、`len` 是否可能为 0 或超过 `uint16_t` 限制、是否缺少 `PIPE_MTE2 → PIPE_V` / `PIPE_MTE3 → PIPE_MTE2` 跨流水同步、或者在多行循环内复用同一 `EVENT_ID0` 产生硬件挂死/越界！
  2. **二号嫌疑：Host `useTinySmallKey` 路由放宽到 `C <= 128`（Key 3 `StageTiny`）**：
     - 检查当 `N*C` 或 `C` 落入新增区间（`17..128`）时，无 `TPipe` 硬编码 UB 偏移 `x` / `t` / `vals` / `cnt` 是否超出 `8704 B` 或彼此踩内存（特别是 `bf16/fp16` `vals` 展开区与 `t` 输入区重叠，或 `N*K` 标签数过大时 `t` DMA 越界）！
  3. **三号嫌疑：`G1B` 的 `3072` chunk / 大批量 DMA 改造**（如果交的是 `G1B`）或 15 处 `noinline` 某处栈/参数错误。
- **2327 冲 50–65+ 分核心战略**：
  - 隐藏 45 题均分只有 **26.5 分**（比榜首慢 **3.8×**），单靠 T1–T5 只能加 ~4 分；
  - 必须先用 A/B 二分 2 发内锁定并清掉 `S6` 隐藏 RE（保住 `T4=5.29 / T5=6.75` 和 15 处 `noinline` 的 ELF 瘦身收益），然后主攻 **中大隐藏 shape（`N=256..4096, C=32..1024`）的 3.8× 代差**：
    - 拆分 Key 0–2 / 6–11 的 `52–76 KB` 巨型 ELF，把 `10–16% I$miss` 打到 `< 2%`；
    - 多核 `mean / sum` 摆脱重型 `SyncAll + workspace`（探索硬件 `SetAtomicAdd<float>` 或单核/少核合理分配）；
    - 把 `StripeTiny` (`C <= 128`) 真正做成 **零 `TPipe` 向量化**（`T1–T5 → 3.5–4.0 µs`）。

---

### 3. `2323 ConfusionTransposeD` — 隐藏 RE 范围锁死到仅剩 3 处！
| 时间 | 版本 | 提交 ID | 结果 | 分数 | T1–T5 (µs) | 关键发现 |
|---|---|---|---|---|---|---|
| 12/20 02:14 | `2323_S2A` | — | **50/50 PASS** | **`54.23`** | `5.09 / 3.96 / 4.29 / 4.42 / 4.27` | 50/50 稳定高分基线 |
| 12/20 03:53 | **`2323_S3A`** | — | **50/50 PASS** | `54.15` | `4.90 / 3.87 / 4.26 / 4.44 / 4.40` | 50/50 稳定基线（910B3 65/65 + 14/14 mssanitizer PASS） |
| 12/20 13:46 | `2323_S5A` | `2079958` | **Hidden RE** | — | `4.95 / 3.94 / 4.17 / 4.38 / 4.34` | 含 `TinyMap` + 4D 5HD + `StreamRuns` + `ExtGrid` |
| **12/20 15:14** | **`2323_G1`**（清掉 `TinyMap`、4D 5HD） | `2082433` | **Hidden RE** | — | **`4.81 / 3.89 / 4.18` / `4.52 / 4.51`** | **`T1=4.81 µs` 提速！但仍隐藏 RE — 范围锁死到仅剩 3 处！** |

#### 🔍 `2323` 隐藏 RE 精准定位与破局方向：
- 对比 50/50 PASS 的 `S3A`，`2323_G1A` 仅多了 3 处改动（如果是交的 `G1B` 则多第 4 处 `ClipBand`）：
  1. **头号嫌疑：`StreamRuns`（`CTD_NLAST` key 7 里的裸 DMA）**：
     - 硬件硬约束：`copy_gm_to_ubuf_align_b8` / `copy_ubuf_to_gm_align_b8` 在 **未初始化 `TPipe` 且硬件地址 `uint64_t(256U)` 处传输 `n = 61440`** 时，若 `n` 超过某些芯片版本 `blockLen`（`uint16_t` 虽可装 `61440`，但 `align_b8` 的 `dstStride/srcStride` 或 **与 `TPipe`/CANN 框架保留区 `0..256B` 冲突**，或 `n` 不对齐时的硬件补齐），或者 **`rawEnd` 越界/高维 `axisCount`** 极易触发 AI Core Exception！
  2. **二号嫌疑：`CTD_EXTGRID`（Key 14）**：
     - 虽然 `TILING_KEY_VAR == 14` 注册了 `CTDExtGrid`，但检查 `ASCENDC_TPL_UINT_DECL(schMode, 4, ...)` 加上第 15 个枚举值后，`CTDExtGrid` 结构体大小（`ConfusionTransposeDTilingData + CTDGridMeta`）在 Host `Store(context, ext)` 与 Kernel `GET_TILING_DATA_WITH_STRUCT(CTDExtGrid, data, tiling)` 之间是否 **超出了 CANN TilingData 16B 对齐/容量或未注册 `REGISTER_TILING_DEFAULT` 兼容布局**，或者 `GridTranspose(x, y, data.plan, data.grid)` 对 5D/6D `plan` 的 `uint32_t` 偏移溢出！
  3. **三号嫌疑（若交的是 `G1B`）：`ClipBand` 的 `DataCopyPad` 偏移或 `GridTranspose(..., true)` `firstPlane/lastPlane` 边界**。
- **2323 冲 75–90+ 分核心战略**：
  - T1–T5 最多值 `+2` 分，**隐藏 T6–T50 差了 38 分（52.1% vs #1 95%）**！
  - **第一优先级**：全量审计 `2323_S3A` 的 `confusion_transpose_d_tiling.cpp` 路由表，排查哪些中大隐藏 shape（如 4D/5D/6D、非 2 的幂列宽、`int8/bf16/fp32`、`transpose_first=true/false`）掉进了慢速 fallback（`CTD_STRIDED`、`CTD_NLAST`、`CTD_BYTE`、`CTD_SEED`、`RunCompactFallback`、`RunBatchFallback`）——把它们拉回 `vnchwconv` + 双缓冲，就是从 54 → 75+ 的核心 20 分！
  - **第二优先级**：拿下安全无 RE 的 **`off32` 512B 突发写合并**（已知 `off32` 单点差距高达 **1.74×–2.32×**，且线上实锤存在 `y % 512 != 0` 隐藏点！）。

---

## 三、所有改动必须死守的 BiSheng CCE 与工程铁律（严禁踩坑！）

把以下红线直接贴进 Gemini 网页版系统提示，能避免 90% 的 CE / RE / WA：

1. **防 `ld.lld: duplicate symbol` CE 铁律**：
   - CANN 会为每个 TilingKey 单独编译 `.o` 再链接。头文件中任何**非类成员、非模板**的 `noinline` 函数，**必须**写 `static __aicore__ __attribute__((noinline))`！（类成员函数和模板函数不受影响，自由函数漏写 `static` 100% CE！）
2. **防无 `TPipe` 硬件 RE 铁律**：
   - 任何不调用 `pipe.InitBuffer(...)` 的零 `TPipe` 路径，**严禁调用任何 AscendC 高级 `PIPE_V` API**（如 `CastImpl`、`RawReorder`、`Adds`、`WholeReduceSum` 等封装，除非使用经过实机验证的纯裸 CCE 内建指令）！
3. **禁用原语清单**：
   - 严禁出现 `sqrtf`、`fabsf`、`Rsqrt`、`Reciprocal`、无 `__aicore__` 注解的 lambda；严禁在 2326 中使用 `TransDataTo5HD`（真机 T3 100% WA）或复用冲突的 `EVENT_ID0`。
4. **提交包格式红线**：
   - 必须是标准 38 文件全在 `code/` 目录下、纯 LF（`0` 个 `\r`）、无 `.orig/.rej`、唯一 `REGISTER_TILING_DEFAULT(...)`、通过本地 `2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py`。
   - **绝对禁止修改** `2323/code/`、`2326/code/`、`2327/code/`、`*/历史压缩包/*`。
5. **已证伪死路（严禁重踩）**：
   - **2323**：T1–T4 走标量 `CTD_SMALL`（慢 +89%）；bank-pad（慢 +13%）；直接放宽 4D `useHalf5HD`（隐藏 RE）；未经实机验证的裸 `StreamRuns`（高度疑似隐藏 RE）。
   - **2326**：标量 UB 软件 RNE 算小 `4×48`（`RawFold 32.3 µs`，`G1A 15.7 µs`，均慢于 `PIPE_V 9.4 µs`）；单行宽 BF16 强走 `PIPE_V`（慢 +86%）；回滚 `S3A` 3 行 Host 阈值（丢 `-0.97` 分）；`TransDataTo5HD`（真机 100% WA）。
   - **2327**：`C >= 32` 通用走标量 `StageTiny`（慢 +47%..+224%）；删 `VecMax1D`/`useTilePrune`（`M16384` 慢 +16%）；把 `StageTiny` 和 `SmallTinyLoss` 共置同一 key；`C=256` 套 `workDiv=1024`。

---

## 四、本地文件速查地图（上传给 Gemini 网页版时直接拿这些文件）

| 题号 | 推荐上传给 Gemini 网页版的源码包（最干净的 50/50 PASS 基线） | 对比参考包（用于排查最新 RE / 提速点） | 本地分题日志（含 910B3 `msprof` 逐例数据） |
|---|---|---|---|
| **2326** | `2326/stage3_v64/2326_S3A_MIXED_KEYS_CLEAN38.zip`（`50.90` PASS） | `2326/gemini_g1/2326_G1A_HYBRID_REG_RNE_CLEAN38.zip`（`50.75` PASS，隐藏涨 +1.2）& `2326/stage5_v66/2326_S5A_FP32_BF16_BASELINE_CLEAN38.zip`（`4.69 µs` T3 61% WA） | `2326/OPTIMIZATION_LOG_AND_ROADMAP_2326.md` |
| **2327** | `2327/stage4_v61/2327_S4A_ZERO_TPIPE_ALLDTYPE_V2_CLEAN38.zip` & `2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip`（`29.33` PASS） | `2327/gemini_g1/2327_G1A_FIXED_S6A_CLEAN38.zip`（T4=5.29/T5=6.75，隐藏 RE） | `2327/OPTIMIZATION_LOG_AND_ROADMAP_2327.md` |
| **2323** | `2323/stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip`（`54.15` PASS） | `2323/gemini_g1/2323_G1A_CLEAN_NOINLINE_STREAM_EXTGRID_CLEAN38.zip` & `2323_G1B_CLEAN_SAFE_OFF32_BAND_CLEAN38.zip`（隐藏 RE） | `2323/OPTIMIZATION_LOG_AND_ROADMAP_2323.md` |

> **本地快速打包 + 静态门禁验证命令**（Gemini 网页版给你代码后，你可以让它输出完整文件内容或 Python 补丁脚本，落盘后跑下面一条命令检查 CCE）：
> ```powershell
> python -X utf8 'c:\Users\LENOVO\Desktop\算子赛\2323\历史压缩包\validation_v722_gemini\check_bisheng_cce.py' '<解压后的code目录>'
> ```
> 现有 CPU 全量验证脚本也可直接复用：
> - `2323`: `2323/gemini_g1/verify_g1.py`（24,848 例 + 全偏移 `0..510B` 512B 多核所有权检查）
> - `2326`: `2326/gemini_g1/verify_g1.py`（8,762 例 0 字节差 + UB 峰值检查）
> - `2327`: `2327/gemini_g1/verify_g1.py`（10,640+ 例全矩阵数值 + 隐藏 proxy 检查）

---

## 五、给 Gemini 网页版的开局提示词（建议开 3 个独立窗口分别跑 3 题！）

### 窗口 1 · 2326 `LayerNormV3`（冲 `51 → 70+` 最快破局！）
> 上传文件：`GEMINI_WEB_HANDOVER_20261220.md` + `2326_S3A` 里的 `layer_norm_v3.cpp` / `layer_norm_v3_tiling.cpp` + `2326_G1A` 里的 `layer_norm_v3.cpp` + `2326_S5A` 里的 `layer_norm_v3.cpp`。
>
> **直接复制以下指令**：
> ```text
> 请先完整阅读附件《GEMINI_WEB_HANDOVER_20261220.md》中关于 2326 (LayerNormV3) 的全部战绩、排行榜数据、硬件红线和复盘。
>
> 我们现在要立刻做两件高 ROI 的事：
> 1. 【保底破纪录包 G2A】：基于 2326_G1A（50/50 PASS 50.75，隐藏点比 S3A 暴涨 +1.2 分，仅因 TinyBf16/MixedTinyBf16 的 rows<=16 用标量 RNE 导致 T3/T5 慢到 15.7 µs），把 TinyBf16/MixedTinyBf16 的 rows<=16 回退回 S3A 的 PIPE_V 顺序规约，但完整保留 G1A 的 WideTiled FastFoldTileBf16 与标量 gamma/beta 预取修复，目标直接突破 52.0+。
> 2. 【终极 +20 分破案诊断包 G2B】：对比 2326_S3A 与 2326_S5A（S5A T1/T2 0.00% PASS，但 T3 4×48 BF16 4.69 µs 却报 61.46% WA，而全榜前 17 名 T3 都在 3.46–5.67 µs！）。请逐行核查 S5A 在 BF16 TinyFast/WholeReduceSum 路径是否存在 910B3 硬件级 Bug（如 Cast RoundMode、WholeReduceSum stride/mask、mean/rstd 输出精度、gamma/beta 加载等）；并给出一个极简诊断版（仅在 S3A 已 50/50 通过的 TinyBf16 里去掉顺序 BF16 截断改为纯 FP32 Add/归约，或改 6 步二叉树 BF16 归约），帮我 1 次提交彻底验证 CANNJudge 2326 T3 到底能不能走纯 FP32 或二叉树 BF16！
>
> 输出格式要求：先给 10 行以内的根因分析，再直接给出完整可落盘的 Python 补丁脚本（基于 2326_S3A zip 生成 38 文件纯 LF 的新 zip，严格遵守 static noinline 和 BiSheng CCE 铁律）。
> ```

### 窗口 2 · 2327 `MultilabelMarginLoss`（排雷 + 冲 `29 → 55+`！）
> 上传文件：`GEMINI_WEB_HANDOVER_20261220.md` + `2327_S4A_V2` 与 `2327_G1A` 的 `multilabel_margin_loss.h` / `multilabel_margin_loss_tiling.cpp`。
>
> **直接复制以下指令**：
> ```text
> 请先完整阅读附件《GEMINI_WEB_HANDOVER_20261220.md》中关于 2327 (MultilabelMarginLoss) 的全部数据、隐藏点 26.5 分（慢 3.8×）的差距拆解和工程红线。
>
> 当前事实：2327_S4_V2 是 50/50 PASS 29.33；2327_S6 将 T4/T5 压到了 5.29/6.75 µs 新纪录但隐藏 RE；2327_G1 去掉了 StageTiny 的 CastImpl 后依然隐藏 RE。
>
> 请你做两件事：
> 1. 逐行对比 S4A_V2 (PASS) 与 G1A (Hidden RE) 的所有差异，精准揪出隐藏 RE 根因（重点审计 StripeTiny 裸 DMA copy_gm_to_ubuf_align_b8/copy_ubuf_to_gm_align_b8 的对齐/长度/同步，以及 Key 3 StageTiny C<=128 放宽后的 UB 布局越界），并先出一版 100% 干净且能保住 15 处 static noinline + 安全提速的修复包 G2A。
> 2. 针对隐藏 45 题（当前均分 26.5，比 TBest 慢 3.8×！）给出大架构重构包 G2B：重点砍掉中大 shape（N=256..4096, C=32..1024）的巨型 ELF I$miss、多核 mean/sum 的 SyncAll/workspace 长尾开销（如 SetAtomicAdd<float> 或更优核数分配）以及 C<=128 全向量零开销路径。
>
> 输出格式要求：直接给清晰根因列表 + 可直接运行生成标准 38 文件纯 LF zip 的 Python 补丁脚本（严守 static noinline、0 禁用原语）。
> ```

### 窗口 3 · 2323 `ConfusionTransposeD`（排雷 + 全量慢路径大清洗，冲 `54 → 78+`！）
> 上传文件：`GEMINI_WEB_HANDOVER_20261220.md` + `2323_S3A` 与 `2323_G1A/G1B` 的 `confusion_transpose_d.cpp` / `confusion_transpose_d_tiling.cpp` / `confusion_transpose_d_tiling_data.h` / `confusion_transpose_d_tiling_key.h`。
>
> **直接复制以下指令**：
> ```text
> 请先完整阅读附件《GEMINI_WEB_HANDOVER_20261220.md》中关于 2323 (ConfusionTransposeD) 的全部数据、榜单反推（隐藏 T6–T50 仅 52.1%，差 #2 25 分、差 #1 41 分！）和工程红线。
>
> 当前事实：2323_S3A 是 50/50 PASS 54.15；2323_G1A 仅加了 (1) 12 处 static noinline (2) StreamRuns 裸 DMA (3) CTD_EXTGRID key 14（G1B 多加了 ClipBand），T1 已降到 4.81 µs 但隐藏点报 RE (ID: 2082433)。
>
> 请你做两件事：
> 1. 立刻审计 G1A/G1B 相对 S3A 的这 3–4 处改动，定位隐藏 RE 根因（重点查 StreamRuns 硬编码 UB 256U + 61440B 裸 DMA、CTD_EXTGRID key 14 TilingData 结构体大小/偏移溢出、ClipBand 边界），并拆出干净安全的排雷验证方案。
> 2. 【冲 75+ 主战场】：全量审计 S3A 的 confusion_transpose_d_tiling.cpp 路由表，系统列出所有没进 vnchwconv 高速网格、而是掉进 CTD_STRIDED / CTD_NLAST / CTD_BYTE / CTD_SEED / RunCompactFallback / RunBatchFallback 的中大隐藏 shape（含 int8/bf16/fp32、4D/5D/6D 维度折叠、非 2 的幂列宽、transpose_first=true/false、以及 y%512!=0 的 off32 场景），按提分收益排序，并给出第一版大动脉优化包 G2（Python 补丁脚本生成标准 38 文件纯 LF zip）。
> ```
