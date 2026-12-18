# 2323 ConfusionTransposeD — Wave 4 未实测候选包（基于 V736 59.53 PB）

本目录包含 **12 个单变量隔离、尚未在 910B3 实机验证的候选优化包**（`V753`–`V764`），全部基于线上最佳基线 **`V736` (`59.53` 分, 50/50 Pass)** 构建，均已通过 `patch -p1 --dry-run` 零模糊校验、纯 LF 换行审计与 38 文件结构检查。

全局三题统一待实测任务看板见仓库根目录 `PENDING_910B3_TESTS.md`。

## 一键在 910B3 生成全部 12 个独立实测 `.zip`

```bash
git pull
bash 2323/wave4_v736_pending/build_all_zips.sh
# 生成的 12 个独立 zip 位于：2323/wave4_v736_pending/zips/
# 也可仅生成单个包，例如：bash 2323/wave4_v736_pending/build_all_zips.sh V759
```

## 候选清单（按推荐实测优先级排序）

### A. 架构级未实测优化（最优先）

| 序号 | 包名 | 目标 Key / 瓶颈 | 核心架构改动 | 相对 V736 修改文件 |
|---|---|---|---|---|
| 1 | `V756_V736_RAW_NLAST` | **Key 7 (`CTD_NLAST`)** | 去除 `TPipe`/`TQue`，4-slot `EVENT_ID0..3` ping-pong `RawNonLast`，主砍 `blk > 8` 的 39% scalar 开销 | `code/op_kernel/confusion_transpose_d.cpp` |
| 2 | `V760_V736_RAW_GRID_PIPE3` | **Key 6 (`CTD_GRID`)** | `RawGridTranspose` 真三段跨 tile 软流水 `MTE2(t+1) \|\| V(t) \|\| MTE3(t-1)` + 安全 `+32B` bank-pad | `code/op_kernel/confusion_transpose_d.cpp` |
| 3 | `V757_V736_RAW_GRID_BP` | **Key 6 (`CTD_GRID`)** | `RawGridTranspose` 零 `TPipe` + 安全 `+32B` bank-pad（无跨 tile 预取，与 `V760` 对照） | `code/op_kernel/confusion_transpose_d.cpp` |
| 4 | `V759_V736_GRID_5HD_FP16` | **Key 6 (`CTD_GRID`, fp16/bf16)** | `run==2 && span%16==0 && width%16==0` 走硬件 `TransDataTo5HD<uint16_t>` 16×16 零 LUT 转置 | `code/op_kernel/confusion_transpose_d.cpp` |
| 5 | `V763_V736_COMPACT_BAND_BP` | **Key 2 (`CTD_COMPACT` / `off32`)** | `Band` 路径 UB 输入行宽 `+32B` bank-pad（`rectInWidth_`），打非 Grid / `off32` 回退路径 | `code/op_kernel/confusion_transpose_d.h` |
| 6 | `V761_V736_RAW_BATCH_PP` | **Key 11/12 (`RawBatch`)** | 多 batch 与 `canShift` 双段改为 2-slot `EVENT_ID0/1` ping-pong 双缓冲 | `code/op_kernel/confusion_transpose_d.cpp` |
| 7 | `V762_V736_RAW_SPANS_K0` | **Key 0 (`CTD_SPANS`)** | 5D+ / `>4GB` spans 去除 `TPipe`，4-slot `EVENT_ID0..3` 裸指令 `RawSpans` | `code/op_kernel/confusion_transpose_d.cpp` |

### B. CANNJudge RE 隔离与 Host Tiling 增量验证包

| 序号 | 包名 | 目的 | 相对 V736 修改文件 |
|---|---|---|---|
| 8 | `V753_V736_BANKPAD_SAFE` | 验证 `V749A` RE 是否由 `180KB` 硬编码阈值引起（改为 `<= min(GridBudget(p), 172KB)` 且保持 `TQue<1>`） | `code/op_kernel/confusion_transpose_d.cpp` |
| 9 | `V754_V736_TQUE2_ONLY` | 纯 `GridTransposeImpl<1/2>`（无 bank-pad），与 `V753` 组成 2×2 消融定位 `V749A` RE | `code/op_kernel/confusion_transpose_d.cpp` |
| 10 | `V764_V736_W128_SAFE_BP` | `V749C` 同款 Host `W=128` + `160KB` + `multiTile` + `tableRows%lineUnit` + `V753` 安全 bank-pad（与 `V753`/`V755` 对比） | `code/op_host/confusion_transpose_d_tiling.cpp`, `code/op_kernel/confusion_transpose_d.cpp` |
| 11 | `V755_V736_SMART_W256_BP` | Host Smart `W=128/256` 门控 + `V753` 安全 bank-pad（`4096×4096 fp32` 提速候选） | `code/op_host/confusion_transpose_d_tiling.cpp`, `code/op_kernel/confusion_transpose_d.cpp` |
| 12 | `V758_V736_K10B_ISOLATED` | `V743` Key 10 `RawByteGather` 独立 `RawReorderByte`（不触碰共享 `RawReorder`） | `code/op_kernel/confusion_transpose_d.cpp` |

## 910B3 实测建议
1. **正确性 + 4-mode sanitizer 门禁**：优先对 `V756`、`V760`、`V759`、`V763`、`V761`、`V762`、`V753`、`V754` 跑全套 UT + `mssanitizer`（memcheck/racecheck/initcheck/synccheck），尤其覆盖非 512B 对齐 `off32`、奇数 shape、fp16/bf16/fp32/int8 与大 batch。
2. **msprof 对比**：统一与 `V736` 同机同轮对比 `aiv_time`、`aiv_scalar_time`、`aiv_vec_time`、`aiv_mte2_time`、`aiv_mte3_time`；只合并实测净胜且 4-mode sanitizer 0 报错的单项。
