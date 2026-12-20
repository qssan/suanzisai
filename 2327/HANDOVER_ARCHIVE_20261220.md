# Problem 2327 (`MultilabelMarginLoss`) 归档与交接文档（2026-12-20）

* **队伍**：南科启明（`swqj860674`）

* **目标平台**：Ascend 910B3（48 AIV，192 KiB UB，CANN 9.1.0，BiSheng CCE）

* **当前最佳基线（PB）**：**`G3A` — `30.40` PASS（Rank 284）**

  * 代码包：`2327_G3A_SAFE_SORT_LOW_AND_TINY_CLEAN38.zip`

  * SHA256：`ee43fb0dc96612a57991b86de8fa4c40dae06fa37cbb9b016acb377f8a4b8dee`

  * 仓库落地方式：将 `2327_G3A_SAFE_SORT_LOW_AND_TINY_CLEAN38.zip` 存入历史代码包目录，并直接解压覆盖赛题 `2327` 的 `code/` 目录（精确 38 文件，纯 LF）。

* **榜单参考**：`TBest` = `3.11 / 3.15 / 3.11 / 3.06 / 3.18 µs`；`#1 米饭仙人2` = `92.29`（`3.27 / 3.19 / 3.42 / 3.14 / 3.22 µs`）。

## 1. 2026-12-20 实测消融全表（CANNJudge Live）

| 版本 | 代码包 | 状态 | 总分 | 排名 | T1 | T2 | T3 | T4 | T5 | 较 G3A PB | 核心改动与结论 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `S4B_V2` | 上日基线 | PASS | 29.33 | 313 | 5.21µs | 5.03µs | 6.22µs | 5.61µs | 6.96µs | \-1.07 | 起点基线 | 
| `G2A` | `2327_G2A_SAFE_DEBLOAT_AND_TINY_CLEAN38.zip` | PASS | 29.95 | 295 | 5.28µs | 4.95µs | 6.03µs | 5.53µs | 6.65µs | \-0.45 | 修复 Hidden-RE 根因，`+0.62` | 
| `G2B` | `2327_G2B_MID_LARGE_ARCH_REWORK_CLEAN38.zip` | TLE | — | — | 5.21µs | 4.95µs | 5.88µs | 5.61µs | 6.66µs | 失效 | `workDiv` 放宽到 `512/1024/2048` 砍掉 `mode!=0` 多核并行导致隐藏点 TLE | 
| **`G3A` (PB)** | **`2327_G3A_SAFE_SORT_LOW_AND_TINY_CLEAN38.zip`** | **PASS** | **30.40** | **284** | **5.25µs** | **5.01µs** | **6.01µs** | **5.52µs** | **6.49µs** | **0.00** | 回退 `workDiv`，保留 `useTinySmallKey (N<=32, C<=16)` 与 3 档 `sortThresh (48/48, 8/12/24, 56/40)` | 
| `G3B` | `2327_G3B_ULTRA_SORT_AND_EVAL_BLOCKRED_CLEAN38.zip` | PASS | 30.04 | 293 | 5.23µs | 4.94µs | 6.05µs | 5.60µs | 6.70µs | \-0.36 | `sortThresh` 降到 `36/28` + `EvalSortedRowVecCore` 二段 `BlockReduceSum` 多 `PipeBarrier` 变慢 | 
| `G4A` | `2327_G4A_ZERO_TPIPE_SPARSE64_AND_BRCB_FAST_CLEAN38.zip` | PASS | 29.99 | 293 | **4.96µs** | **4.69µs** | **5.84µs** | **5.39µs** | 6.66µs | \-0.41 | T1–T4 全部刷 PB，但 `StripeTiny grouped<=64` / `StageTiny uk<=8` 拖累隐藏点 | 
| `G4B` | `2327_G4B_CLEAN_TINY_AND_STRIPETINY_CLEAN38.zip` | PASS | 29.85 | 295 | 5.18µs | 4.89µs | 5.87µs | 5.65µs | 6.84µs | \-0.55 | 回退 `dt==0 Maxs` 后再降 `0.14` 且 T5 变慢，反向证明 `dt==0 Maxs` 为 `+0.14` 净胜 | 
| `G5A` | `2327_G5A_OVERLAPPED_BATCH_DMA_AND_BRCB_DT0_CLEAN38.zip` | PASS | 30.06 | 291 | 5.10µs | 4.83µs | 5.92µs | 5.72µs | 6.85µs | \-0.34 | `T1–T3` 提速，但 `!anyLabelActive` 前无条件搬 `x` 导致 `T4–T5` 与稀疏隐藏点掉速 | 

### 今日代码包 SHA256 清单

* `2327_G2A_SAFE_DEBLOAT_AND_TINY_CLEAN38.zip`: `68c31327ce1bc187f437815cbc1f77c284fee39586f810bb0ef36b433801a983`

* `2327_G2B_MID_LARGE_ARCH_REWORK_CLEAN38.zip`: `1c7e9d1ed3efc1b2bb32568f02b71dae89f9eadad0b3b47575d6b734b31e138d`

* `2327_G3A_SAFE_SORT_LOW_AND_TINY_CLEAN38.zip` **(PB)**: `ee43fb0dc96612a57991b86de8fa4c40dae06fa37cbb9b016acb377f8a4b8dee`

* `2327_G3B_ULTRA_SORT_AND_EVAL_BLOCKRED_CLEAN38.zip`: `34699e290e21d99f6d4a44b1b2ac83d674466c55b362ae48c14f4a26efeddc55`

* `2327_G4A_ZERO_TPIPE_SPARSE64_AND_BRCB_FAST_CLEAN38.zip`: `e52d9fdf99dbe6f35f5087726be06e9f657483eb5b2b4d63551c8d1b4dc944f3`

* `2327_G4B_CLEAN_TINY_AND_STRIPETINY_CLEAN38.zip`: `d92b8af176ac41fc5f7cec4031b4274df268d1dc760eb5cbcada975ed530b5c0`

* `2327_G5A_OVERLAPPED_BATCH_DMA_AND_BRCB_DT0_CLEAN38.zip`: `6fe6287649b6f41f1a90b877df5fb2a3ae29204c2b0dc4f69c09f190f283c0b0`

## 2. 已确认正收益 vs 死胡同（禁止重复踩坑）

### 已确认正收益（可保留/复用）

1. `useTinySmallKey`（`N <= 32, C <= 16`）+ 3 档 `sortThresh`（`48/48`, `8/12/24`, `56/40`）——构成 **G3A 30.40 PB**。

2. `ProcessBatchChunk useBrcb` 中 `dt == 0 && allW1` 直写 `Maxs` 到 `accAll` / `accAll1`（跳过首步 `Add` + `PipeBarrier`）——2×2 消融实证 **`+0.14` 净收益**（需在不引入 `grouped<=64` / `uk<=8` / 无条件搬 `x` 的前提下独立叠加到 G3A）。

### 已确认死胡同（禁止回潮）

1. 放宽 `mode != 0` 的 `workDiv`（`64 -> 512/1024/2048`）→ 削减多核并行度引发隐藏点 TLE（`G2B`）。

2. `sortThresh` 低于 G3A（如 `36/28`）或在 `EvalSortedRowVecCore` 引入带额外 `PipeBarrier` 的二段 `BlockReduceSum` → `-0.36`（`G3B`）。

3. `StripeTiny` `grouped <= 64`（ragged 行浪费向量算力）与 `StageTiny` `uk <= 8`（`C=17..32, K=5..8` 落标量）→ `-0.55`（`G4A/G4B`）。

4. `ProcessBatchChunk` 在 `!anyLabelActive` 检查前无条件发 `DataCopyPad(vals, x)` → 空/稀疏标签行浪费 HBM 带宽，`-0.34`（`G5A`）。

5. 编译与运行时红线：零 `TPipe` 路径禁止 `CastImpl`；`__ubuf__` 指针禁止 `auto*`；非模板自由 `noinline` 函数必须 `static __aicore__ __attribute__((noinline))`；禁止在 `TPipe` 内混用裸 DMA；禁止 `batchElemCap 2048 -> 3072`。

## 3. 核心瓶颈定量诊断与下一阶段（910B3 实机 Profiling）目标

* **分数结构拆解**：`G3A` 在 `T1–T5` 的平均效率（`TBest / 实测`）约为 **55.6%**，但 50 题总分仅 **30.40**，反推 **45 个隐藏测试点（`T6–T50`）平均效率仅约 27.6%（比 `TBest` 慢 \~3.6×）**。

* **910B3 实机压测重点形状矩阵**：

  1. **极小形状（对标 T1–T5）**：`N=1..32, C=4..64`，检查 launch/TPipe 固定开销与 `5.0µs -> 3.3µs` 差距来源。

  2. **小 N 大 C（多核空转高发区）**：`N=1..16, C=1024..65536`（含稀疏 `K` 与稠密 `K`），检查 48 AIV 利用率与核内排序/切块效率。

  3. **中等 N×C 批量区**：`N=64..1024, C=32..1024`，检查 `ProcessBatchChunk` / `ProcessRowFast` / `Sort` 切换点及 `msprof` 流水气泡。

  4. **数据类型与规约组合**：`FP32 / FP16 / BF16` × `reduction=none / mean / sum` × `isTarget` 写回开销。

## 4. 双门禁标准（每次提交必过）

* **Pass 1（防 CE）**：精确 38 文件，纯 LF + 末尾换行，`0` `.orig/.rej`，唯一 `REGISTER_TILING_DEFAULT`，覆盖全部 12 个 `SCH_MODE_0..11`，`check_bisheng_cce.py` PASS。

* **Pass 2（防 RE + 精度）**：40 核 CPU 仿真 `10,496 / 10,496` PASS，UB 峰值 `<= 184,320 B`（当前 `130,624 B`），`ASan + UBSan` `RC=0`。
