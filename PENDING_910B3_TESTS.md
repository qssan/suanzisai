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

| 状态 | 优先级 | 包名 / 补丁 | 目标 Key / 瓶颈 | 核心改动 | 相对 `V736` 修改文件 | 910B3 必测重点 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `[ ]` | **P0-1** | `V756_V736_RAW_NLAST` | Key 7 (`CTD_NLAST`) | 去除 `TPipe`/`TQue`，4-slot `EVENT_ID0..3` ping-pong `RawNonLast`，主砍 `blk>8` 的 39% scalar 开销 | `code/op_kernel/confusion_transpose_d.cpp` | `blk>8`、`!axisCount` 纯拷贝、`canBatchCols`、`mssanitizer` 4 模式 |
| `[ ]` | **P0-2** | `V760_V736_RAW_GRID_PIPE3` | Key 6 (`CTD_GRID`) | 零 `TPipe` `RawGridTranspose` 真三段跨 tile 软流水 `MTE2(t+1) \|\| V(t) \|\| MTE3(t-1)` + 安全 `+32B` bank-pad | `code/op_kernel/confusion_transpose_d.cpp` | `grid608`、`depth=1/2` 边界、`1024/4096` 大阵、`synccheck`/`racecheck` |
| `[ ]` | **P0-3** | `V757_V736_RAW_GRID_BP` | Key 6 (`CTD_GRID`) | 零 `TPipe` `RawGridTranspose` + 安全 `+32B` bank-pad（无跨 tile 预取，作为 `V760` 消融对照） | `code/op_kernel/confusion_transpose_d.cpp` | 与 `V760` 正反配对，分离去 `TPipe` vs 跨 tile 预取收益 |
| `[ ]` | **P0-4** | `V759_V736_GRID_5HD_FP16` | Key 6 (`fp16`/`bf16`) | `run==2 && span%16==0 && width%16==0` 走硬件 `TransDataTo5HD<uint16_t>` 16×16 零 LUT 转置 | `code/op_kernel/confusion_transpose_d.cpp` | `fp16`/`bf16` 2D/3D 矩阵精度（含非 16 倍数残行）与 `vec_time` |
| `[ ]` | **P0-5** | `V763_V736_COMPACT_BAND_BP` | Key 2 (`CTD_COMPACT` / `off32`) | `Band` 路径 UB 输入行宽 `+32B` bank-pad（`rectInWidth_`），打非 Grid / `off32` 回退路径 | `code/op_kernel/confusion_transpose_d.h` | `off32` 512×512、`int8`/`fp16`/`fp32` 素数维与小矩形回退 |

### P1 — 高优先（剩余架构级候选 + CANNJudge `V749A` RE 2×2 定位）

| 状态 | 优先级 | 包名 / 补丁 | 目标 Key / 目的 | 核心改动 | 相对 `V736` 修改文件 | 910B3 必测重点 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `[ ]` | **P1-1** | `V761_V736_RAW_BATCH_PP` | Key 11/12 (`RawBatch`) | 多 batch 与 `canShift` 双段改为 2-slot `EVENT_ID0/1` ping-pong 双缓冲 | `code/op_kernel/confusion_transpose_d.cpp` | `yBias != 0`、`canShift` 多核与单核多 batch 精度及 `racecheck` |
| `[ ]` | **P1-2** | `V762_V736_RAW_SPANS_K0` | Key 0 (`CTD_SPANS`) | 5D+ / `>4GB` spans 与 `!axisCount` 去除 `TPipe`，4-slot `EVENT_ID0..3` `RawSpans` | `code/op_kernel/confusion_transpose_d.cpp` | 5D/6D 张量、小尺寸纯拷贝、`mssanitizer` 4 模式 |
| `[ ]` | **P1-3** | `V753_V736_BANKPAD_SAFE` | `V749A` RE 消融 A | 仅安全 `+32B` bank-pad（`<= min(GridBudget(p), 172KB)`），保持 `TQue<1>` | `code/op_kernel/confusion_transpose_d.cpp` | 确认 `V749A` RE 是否由 `180KB` 硬编码阈值触发 |
| `[ ]` | **P1-4** | `V754_V736_TQUE2_ONLY` | `V749A` RE 消融 B | 仅 `GridTransposeImpl<1/2>`（无 bank-pad） | `code/op_kernel/confusion_transpose_d.cpp` | 与 `V753` 组成 2×2 消融，排除 `TQue<2>` 隐藏点隐患 |

### P2 — 中优先（Host Tiling 组合 + Key 10 隔离 + 已实测待提交备选）

| 状态 | 优先级 | 包名 / 补丁 | 目标 / 定位 | 核心改动 | 相对 `V736` 修改文件 | 备注 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `[ ]` | **P2-1** | `V764_V736_W128_SAFE_BP` | Host `W=128` 均衡版 | `V749C` 同款 Host `SelectGridHost`（`W=128, 160KB, multiTile, tableRows%lineUnit`）+ `V753` 安全 bank-pad | `code/op_host/confusion_transpose_d_tiling.cpp`, `code/op_kernel/confusion_transpose_d.cpp` | 与 `V753` / `V755` 同轮三方对比，看 `4096×4096` 与 `i3_run*` |
| `[ ]` | **P2-2** | `V755_V736_SMART_W256_BP` | Host Smart `W=128/256` | `width <= maxTableRows` 且不破 `172KB` 时放行 `W=256` + `V753` 安全 bank-pad | `code/op_host/confusion_transpose_d_tiling.cpp`, `code/op_kernel/confusion_transpose_d.cpp` | 兼顾 `V749B` 与 `V749C` 优势 |
| `[ ]` | **P2-3** | `V758_V736_K10B_ISOLATED` | Key 10 洁净隔离 | `V743` `RawByteGather` 使用独立 `RawReorderByte`，不触碰共享 `RawReorder` | `code/op_kernel/confusion_transpose_d.cpp` | 排查 `V743` 相对 `V736` 降分是否来自共享 `RawReorder` 屏障 |
| `[x]` | **P2-4** | `V742_V736_EXTERNAL_TPIPE` | 外部 `TPipe*` 备选 | 已在 910B3 实测 `+0.76%` (`all500`) / `+1.66%` (`v742`)，4 工具 0 ERR | 见 `2323/历史压缩包/ConfusionTransposeD_2323_V742_V736_EXTERNAL_TPIPE.zip` | 尚未提交 CANNJudge，可留作合包或保底提交 |

## 二、2326 `LayerNormV3`

- **当前线上 PB**：`V58A_SAFE_SUBMIT`（50/50 PASS，**`51.54` 分**，Rank `135`，Tests 1–5 = `4.28 / 4.46 / 9.45 / 4.40 / 11.17 µs`）
- **现有实测目录 / 套件**：`2326/hidevlab_910b_kit/`、`2326/910B3_REAL_BENCH_AND_NEXT_STEPS_2326.md`（Wave 3 候选 `V58` 系列待并入统一脚本）

| 状态 | 优先级 | 包名 / 补丁 | 目标路径 / 核心改动 | 相对 `V58A` 修改文件 | 910B3 必测重点 / 备注 |
| :---: | :---: | :--- | :--- | :--- | :--- |
| `[ ]` | **P0-1** | `V58B_W768_32B_ALIGN` | 修复 `V57F` `ACL_507035` 32B UB 对齐问题（`stepR = (rawStep / 8U) * 8U`），扩展 `W=768` | 待 `2326` 合包补充 | 需验证 32B 对齐守卫与 `all` 套件 0-ACL |
| `[ ]` | **P0-2** | `V58C_BF16_MULTICORE2K` | BF16 多核分核阈值优化（2K 区间） | 待 `2326` 合包补充 | 严守左到右顺序 BF16 累加（禁树形/FP32 归约） |
| `[ ]` | **P1-1** | `V58D_WT_BF16_VEC_PROBE` | 宽 tile BF16 向量化探针（定位 T5 `11.17 µs` 瓶颈） | 待 `2326` 合包补充 | 先过 910B3 精度（0.00% WA）再测速 |

## 三、2327 `MultilabelMarginLoss`

- **当前线上 PB**：`v47.0`（50/50 PASS，**`33.67` 分**，Rank `278`，Tests 1–5 = `5.18 / 4.91 / 6.04 / 5.60 / 6.51 µs`）
- **现有实测目录 / 套件**：`2327/910B3_REAL_BENCH_AND_NEXT_STEPS_2327.md`（`v50.0`–`v50.4` 待同步路径并入）

| 状态 | 优先级 | 包名 / 补丁 | 目标路径 / 核心改动 | 相对 `v47.0` 修改文件 | 910B3 必测重点 / 备注 |
| :---: | :---: | :--- | :--- | :--- | :--- |
| `[x]` | **P0-1** | `v50.0_CLEAN_MERGE` | 合并 910B3 实测三项净胜：`v49.5` 低 `sortThresh` (+8.86%) + `v49.2` Batch `BlockReduceSum` (+1.44%) + `v49.6` SmallTiny `BlockReduceSum` (+0.73%) + 修复 MultiTile UB 越界 | 待 `2327` 合包补充 | 明日 CANNJudge 首枪直接提交 |
| `[ ]` | **P0-2** | `v50.1_SORT_SUBWORKER_UNCAP` | 解封 `RowFastSingleTile` `sortThresh`（`size>=512` `8U/12U`，`size<512` 保护 `T6`）+ 收紧 Batch `sortThresh` | 待 `2327` 合包补充 | 910B3 `msprof` 对比 `v50.0` |
| `[ ]` | **P0-3** | `v50.2_SORT_ULTRA_AND_MULTITILE` | 更激进 `RowFastSingleTile` `6U/8U` + `RowFastMultiTile` `gateRaw` `32U/24U` | 待 `2327` 合包补充 | 观察 Pareto 下探拐点 |
| `[ ]` | **P1-1** | `v50.3_EVALSORT_BLOCKRED` | `EvalSortedRowVecCore` 内改用 `BlockReduceSum` | 待 `2327` 合包补充 | 单变量测速对比 `v50.0` |
| `[ ]` | **P1-2** | `v50.4_SMALLTINY_BRCB_WIDE` | `SmallTinyLoss` `cStride<=256` 宽 `Brcb` 优化（主攻 `T4/T5/T6`） | 待 `2327` 合包补充 | 重点看 `T4/T5/T6` 微秒降幅 |

## 四、三题已证伪禁区（严禁重复实测）

- **2323**：`K10A`（`-3.66%`）、`K4A/K4B` 与 `V734 G12A`（二次 Gather 紧缩慢于直写）、无 bank-pad 的 `W=256`（`V745`）、全局 `TQue<2>`（`V746`）、硬编码 `180KB` `usePad`（`V749A` 线上 RE）、`V732`/`V737`/`V739`(`grain=1024`)/`V740`(`Key2 post-Grid grain=2048`)/`dualCopy_`。
- **2326**：`V55A`（FP32 `WholeReduceSum` 61.46% WA）、`V59B`（Pairwise BF16 树形归约 61.46% WA）、`V59A`（`PIPE_S` 标量循环 T3 退化至 `21.09 µs`）。
- **2327**：`v49.1_SORT_HIGH`（`-3.99%`）、`v49.4_NO_SORT`（`-1.54%`）、`v49.3_HOST_PARALLEL`（`-1.00%`）、`v49.7_HOST_ULTRA_CORES`（`-1.70%`）、去掉 `RowFastMultiTile` `VecMax1D`（`M1` 退化 `-14%`）。
