# G4 离线审计报告（2323 ConfusionTransposeD：纯 G3B + 160 KB UB 封顶 + noinline 瘦身）

> **基线**：`ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`（50/50 PASS，57.57 分）  
> **隔离工作区**：`2323/validation_v722_gemini/g4_clean_off32/`（未改动 `2323/code/`、`2326/`、`2327/`、根目录 ZIP，未连 SSH 或提交 CANNJudge）

## 1. 交付补丁与红线核查

| 交付补丁 | 行数 / 上限 | Host 改动 | Kernel 改动 | `G3A` 剥离 | CCE 静态检查 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `G4C_H2_GB_UB160.patch` | **158 行** (`< 160`) | 仅 2 行：`safeUb` 封顶 `163840ULL`，`budget = safeUb` | 原版单调用点 `G3B`（`CanShiftGrid` + `GridTranspose(..., yBias)`） | 完全不含 `G3A` (`span <= 512`、原评分公式不变) | PASS（0 lambda / 0 违规） |
| `G4B_H2_SLIM_NOINLINE_GB_UB160.patch` | **177 行** (`< 200`) | 同 `G4C`（2 行 `163840ULL` 封顶） | 在 `G4C` 基础上将冷移位路径拆为 `static __aicore__ __attribute__((noinline))` | 完全不含 `G3A` | PASS（0 lambda / 0 违规） |

## 2. Grid UB 160 KB 封顶确认（消除 `1024×1024 INT64` 超限）

在 `H2` 原版 `SelectGridHost` 中，`budget = max(tileBytes * slots, safeUb)` 会把 `budget` 抬高到 `188,416 B`，导致 `mat_1024x1024_int64_o0` 实际分配 `188,416 B > 163,840 B`；同时所有 `_o32` 场景退回 `RunCompactFallback` 触发 `192,512 B` 峰值。`G4C` 与 `G4B` 锁死 `budget = safeUb <= 163,840 B` 后：

| 算例（40 核，192 KB UB） | `H2` Key / Peak UB | `G4C / G4B` Key / Peak UB | `G4C / G4B` 读放大 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| `mat_512x512_fp32_o0 / o32` | `6` / `57,344 / 192,512 B` | `6` / **`57,344 / 57,344 B`** | `1.0000` | `o32` 摆脱 188 KB 回退 |
| `mat_512x512_fp16_o0 / o32` | `6` / `32,768 / 192,512 B` | `6` / **`32,768 / 32,768 B`** | `1.0000` | `o32` 摆脱 188 KB 回退 |
| `mat_512x512_int64_o0 / o32` | `6` / `139,264 / 192,512 B` | `6` / **`139,264 / 139,264 B`** | `1.0000` | `o32` 摆脱 188 KB 回退 |
| `mat_1024x1024_fp32_o0 / o32` | `6` / `106,496 / 192,512 B` | `6` / **`106,496 / 106,496 B`** | `1.0000` | `o32` 摆脱 188 KB 回退 |
| `mat_1024x1024_int64_o0 / o32` | `6` / `188,416 / 192,512 B` | `6` / **`163,840 / 163,840 B`** | `1.0000` | **压回 `<= 163,840 B`** |

- **`replay500`（500/500 PASS）**：`Key6_MAX_UB = 139,264 B <= 163,840 B`。
- **`G2_repro_edge_cases.json` 39 例全维度扫描（1,800/1,800 PASS）**：`Key6_o0_MAX_UB = 163,840 B`、`Key6_off_MAX_UB = 163,840 B`，`MAX_DMA_BLOCKS = 1,504 <= 4,095`。

## 3. `G4B` `noinline` 拆分方案与代码体积瘦身效果

为将 BiSheng CCE 编译后的 FP32 Key 6 函数体从 `G3B` 的 `23,092 B` 压回 `<= 16 KB`，`G4B` 采取以下严格隔离方案：
1. **4 个冷路径 helper 全部标记 `static __aicore__ __attribute__((noinline))`**：
   - `IssueGridShiftRead`：封装 `shiftBias && colByte < shiftBias` 的 `wrap >= block` 与 `0 < wrap < block` 切分读逻辑；
   - `WriteSplitGridTile`：封装 `FinishGridTile` 中的 `t.split` 跨行双写回逻辑；
   - `CopyShiftedTail` 与 `CopyShiftedEnd`：封装 `cur.prevBytes` 尾块回补与末瓦片 `off < shiftBias` 收尾循环；
   - `TPipe` / `TQue` / `TBuf` / `GlobalTensor` / `LocalTensor` **全部仅按引用传入**，零新增 `TPipe` 实例；`static` 修饰保证 `FATBIN` 多核变体链接无重复符号。
2. **热路径常量折叠**：在 `GridTranspose` 的 `if (qDepth >= 2)` 分支（仅 `shiftBias == 0` 时进入）显式传入 `shiftBias = 0U` 给 `IssueGridRead`，配合 `__builtin_expect(..., 0)` 让编译器将 `shiftBias == 0` 热路径完全折叠为无分支状态。
3. **离线编译符号体积对比（x86-64 `g++ -O2 -DCTD_SOFT_MOCK` 代理指标）**：
   - `GridTranspose<CTDCompact>`：`3,667 B` (`H2`) / `3,908 B` (`G4C`) → **`2,814 B` (`G4B`, -28.0% vs `G4C`)**；
   - `IssueGridRead<CTDCompact>`：`2,217 B` (`G4C`) → **`724 B` (`G4B`, -67.3% vs `G4C`)**；
   - `FinishGridTile`：`2,358 B` (`H2`) / `2,708 B` (`G4C`) → **`2,448 B` (`G4B`)**；
   - 注：BiSheng CCE (`dav_c220`) 实际 FP32 Key 6 `.text` 字节数需在 910B3 上板由 `llvm-objdump` / `readelf` 终验确认 `<= 16 KB`。

## 4. 新增 3 类隐藏边界离线回归结果（`G4C` & `G4B` 均 100% PASS）

1. **非平凡 reshape（`shape != dims`，`117/117 PASS`）**：
   - 覆盖 `transpose_first = false`（`[8,64,64] -> [8,8,8,64]`、`[4,128,128] -> [4,16,8,128]`、`[2,512,512] -> [2,16,32,512]` 多组 `perm`）与 `transpose_first = true`（`[8,8,8,64] -> [8,64,64]` 等），跨 `fp32 / fp16 / int64` 与 `yBias ∈ {0, 32, 480}`；
   - 其中 `yBias = 480` 且 `CanShiftGrid == false` 时均安全回退 `RunCompactFallback`（`<= 192,512 B`），零误判、零越界。
2. **空张量与单元素 / 1D 边界（`192/192 PASS`）**：
   - 覆盖 `[0, 64]`、`[2, 0, 16, 4]`、`[1]`、`[1, 1, 1]`，跨 `transpose_first ∈ {true, false}`、`fp32 / fp16 / int8 / int64`、`yBias ∈ {0, 32, 480}`、`cores ∈ {20, 40}`，空张量与单元素均零崩溃、逐位校验通过。
3. **大步长 / 超大尺寸 + 全 dtype / 核数 / 偏移 / 512B 归属校验（`105 + 440 PASS`）**：
   - 尺寸覆盖 `16 MB`、`64 MB`、`256 MB`（全量逐位仿真）及 `512 MB`、`2.5 GiB`、`3.0 GiB`、`5.0 GiB`（Host 调度、`CanShiftGrid`、`GridSrc`/`dstAt` 上界与 512B 核写归属验证），跨 `cores ∈ {20, 24, 32, 40, 48}`、`yBias ∈ {0, 32, 480}`：0 次 `uint32_t` 截断、0 次 `blockCount > 4095`、0 次 512B 核间写重叠；
   - 全 11 种 dtype × `cores ∈ {20, 24, 32, 40, 48}` × `yBias ∈ {0, 2, 4, 8, 16, 32, 64, 480}`（`440/440 PASS`）：非 32B 对齐及 `yBias >= step` 情况均安全回退，零异常。
