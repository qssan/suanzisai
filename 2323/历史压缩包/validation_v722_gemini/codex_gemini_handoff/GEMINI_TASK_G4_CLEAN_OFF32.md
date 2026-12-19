# Gemini 委派任务书 — 2323 ConfusionTransposeD (G4: 剥离 G3A + 瘦身 noinline G3B + 纯 160 KB UB 上限)

> **分工原则**：Gemini 负责离线写出极简、干净、可审阅的单变量候选补丁与离线回归门禁；Codex 负责终审与 Ascend 910B3 实机验收签发。  
> **唯一安全主干**：`C:\Users\LENOVO\Desktop\算子赛\2323\ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`（**50/50 PASS，57.57 分**）。  
> **隔离工作目录**：仅在 `C:\Users\LENOVO\Desktop\算子赛\2323\validation_v722_gemini\g4_clean_off32\` 内操作，**严禁改动 `2323/code/` 正式目录、严禁碰 `2326`/`2327`、严禁连 SSH、严禁自行覆盖根目录 ZIP**。

---

## 一、为什么立刻转向 G4（910B3 实机 `focus.json` 已定论）
1. **彻底移除 `G3A`**：910B3 实机证明 `G3A`（`span <= 2048` + 新 `writePenalty` 评分）在 500 例上是负收益（`0.99955×`），在大矩阵上反而拖慢 `512×512` 与 `1024×1024`（如 `1024×1024 FP32 o0` 从 `10.64 → 12.84 µs`、`o32` 从 `10.08 → 13.80 µs`）。
2. **保留并瘦身纯 `G3B`**：在 [focus.json](file:///c:/Users/LENOVO/Desktop/算子赛/2323/validation_v722_gemini/g3_grid_work/codex_910B3_Ho1jhs/focus.json)（105 次实测）中，不带 `G3A` 的纯 `G3B` 全线碾压 `H2` 和 `V717`：
   - `512×512 FP32 o0 / o32`：`7.24 / 14.25` → **`6.72 / 6.84 µs`**（`o32` **2.08×**）
   - `512×512 FP16 o0 / o32`：`6.16 / 10.34` → **`5.70 / 5.80 µs`**（`o32` **1.78×**）
   - `512×512 INT64 o0 / o32`：`8.26 / 14.63` → **`7.60 / 7.76 µs`**（`o32` **1.89×**）
   - `1024×1024 FP32 o0 / o32`：`10.64 / 20.12` → **`9.92 / 10.08 µs`**（`o32` **2.00×**）
3. **必须修正纯 `G3B` 的两处已知问题**：
   - **问题 1（UB 封顶）**：独立 `G3B` 沿用 `H2` 的 `180224 B` 预算时，`1024×1024 INT64` Grid UB 达 `188,416 B > 163,840 B`；
   - **问题 2（Key 6 函数体翻倍）**：`G3B` 把 FP32 Key 6 从 `11,588 B` 涨到 `23,092 B`（+99.3%），与同样在 CANNJudge 隐藏点 RE 的 `N1`（`19,236 B`）高度相似。

---

## 二、需要交付的 2 份极简独立补丁（均严格基于 `H2`，绝不含 `G3A`！）

### 补丁 1：`G4C_H2_GB_UB160.patch`（对照基线：最小 2 行 UB 封顶 + 原 `G3B`）
- **Host（`op_host/confusion_transpose_d_tiling.cpp`）**：**只改 2–3 行**——保留 `H2` 原版 `span <= 512` 与全部 `SelectGrid` 评分公式不动，仅把 `SelectGrid` 的 `safeUb` / `budget` 上限锁死在 `163840ULL`（确保 `1024×1024 INT64` 及所有 Grid 形状 `2*depth*width*span*run + lut <= 163840 B`）。
- **Kernel（`op_kernel/confusion_transpose_d.cpp`）**：原版 `G3B_GRID_SINGLE_OFF32.patch`（单调用点 `GridTranspose(..., yBias)`）。

### 补丁 2：`G4B_H2_SLIM_NOINLINE_GB_UB160.patch`（主攻交付：把 Key 6 压回 `<= 16 KB`！）
- **Host**：同 `G4C`（保留 `H2` 原版 `span <= 512` 与原评分，仅 2–3 行 `163840ULL` UB 封顶）。
- **Kernel**：在 `G3B` 基础上，将低频的移位路径（`CopyShiftedTail`、以及 `IssueGridRead` 中 `shiftBias && colByte < shiftBias` 的 wrap/split 分支、`FinishGridTile` 中 `t.split` 分支）提取为 `static __aicore__ __attribute__((noinline))` 辅助函数（保持 `CTD_GRID` 分支内 `GridTranspose` 仍为单调用点、零新增 `TPipe` 实例！）：
  - **目标**：让 `shiftBias == 0` 的热路径代码与寄存器/栈帧开销贴近 `H2` 原版，将 BiSheng 编译后的 FP32 Key 6 函数体从 `23,092 B` 压回 **`<= 16 KB`**；
  - 严禁把 `TPipe` / `TQue` / `TBuf` 作为值传参或重复构造，仅以引用传给 `static __aicore__ __attribute__((noinline))` 辅助函数（注意避免 `FATBIN` 重复符号：必须带 `static`！）。

---

## 三、必须新增的 3 类隐藏边界离线回归（补齐此前 2,384 例盲区）
在既有全量本地回归 + `G2_repro_edge_cases.json`（39 例）基础上，额外补充并在 `regression_g4.log` 中显式报告：
1. **非平凡 reshape（`shape != dims`）**：`transpose_first = true` 与 `false` 均测（如 `dims=[8,64,64], shape=[8,8,8,64], perm=[0,2,1,3]`；`dims=[4,128,128], shape=[4,16,8,128]`；`dims=[2,512,512], shape=[2,16,32,512]`，`yBias ∈ {0, 32, 480}`）；
2. **空张量与单元素 / 1D 边界**：`[0, 64]`、`[2, 0, 16, 4]`、`[1]`、`[1, 1, 1]`；
3. **大步长 / 超大尺寸 Host 调度与模拟校验**：`16 MB`、`64 MB`、`256 MB`、`512 MB`、`> 2 GiB`（验证 `CanShiftGrid` / `GridSrc` / `dstAt` / `SelectGrid` 无 `uint32_t` 截断或 `blockCount > 4095`），以及全部 11 种 dtype + `cores ∈ {20, 24, 32, 40, 48}` + `yBias ∈ {0, 2, 4, 8, 16, 32, 64, 480}` + `512B` 核写归属检查。

---

## 四、强制红线与交付清单（全部放入 `validation_v722_gemini/g4_clean_off32/`）
- ❌ 严禁包含 `G3A` 的 `span <= 2048` 或评分改动；
- ❌ 严禁 `__aicore__` 内 C++11 Lambda（必跑 `tools/check_bisheng_cce.py`）；
- ❌ 严禁非 `static` 的 `noinline` 函数（防 FATBIN 重复符号）；
- ❌ 严禁新增 TilingKey、改动 `CTDCompact` 64B ABI、或引入 `RawNLast`/`DataCopy`。
- **交付物**：
  1. `G4C_H2_GB_UB160.patch`（unified diff `< 160` 行）
  2. `G4B_H2_SLIM_NOINLINE_GB_UB160.patch`（unified diff `< 200` 行）
  3. `G4_audit_report.md`（确认 `1024×1024 INT64` 及全部形状 Grid UB `<= 163,840 B`、说明 `noinline` 拆分方案及 3 类新增隐藏边界回归结果）
  4. `regression_g4.log`（完整离线回归 + `check_bisheng_cce.py` 日志）。
