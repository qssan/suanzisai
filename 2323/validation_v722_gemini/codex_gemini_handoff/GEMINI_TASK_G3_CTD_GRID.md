# Gemini 委派任务书 — 2323 ConfusionTransposeD (G3: Path T `CTD_GRID` P0/P1 原型与离线回归)

> **分工原则**：Codex 负责架构决策、最终补丁审查与 Ascend 910B3 上板验收；Gemini 负责以下**确定性、机械、可离线验证**的原型与回归准备。  
> **唯一安全主干**：`C:\Users\LENOVO\Desktop\算子赛\2323\ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`（**50/50 PASS，57.57 分**）。  
> **隔离工作目录**：仅在 `C:\Users\LENOVO\Desktop\算子赛\2323\validation_v722_gemini\g3_grid_work\` 内展开与产出，**严禁修改 `2323/code/` 正式目录、严禁触碰 `2326`/`2327`、严禁连接 SSH、严禁自行打包覆盖 `2323/` 根目录 ZIP**。

---

## 一、必须读完的实测前置数据（均已就绪）
1. `C:\Users\LENOVO\Desktop\算子赛\2323\validation_v722_gemini\codex_gemini_handoff\G2_CTD_GRID_bottleneck_table.md`
2. `C:\Users\LENOVO\Desktop\算子赛\2323\validation_v722_gemini\codex_gemini_handoff\G1_M1a_M1b_host_diff_report.md`
3. `C:\Users\LENOVO\Desktop\算子赛\2323\validation_v722_gemini\codex_gemini_handoff\G2_repro_edge_cases.json`（39 个定向边界与 `>=1 MB` 压测形状）
4. `C:\Users\LENOVO\Desktop\算子赛\2323\validation_v722_gemini\CE_RE_BOUNDARIES_SUMMARY.md`

### 核心数据事实（为什么必须专攻 Path T `CTD_GRID`）
- 910B3 实测显示 Path R（Key 7）在 4 MB 已达 **91.50%** HBM 利用率，**已放弃重写 `RawNLast`（N2 存在 `coord[16]` 栈越界与硬编码 UB 缺陷）**。
- 隐藏测例 6–50（均分 `55.41`）冲 `80.00` 的真正缺口在 **Path T（Key 6 `CTD_GRID`）**：
  - `mat_512x512_fp32`（1 MB）：`H2` 选 `width=56, span=128, block=512 B < step=2048 B` → 非连续写出 **`2,240` 段**（910B3 仅 `16.0%` 利用率 / `8.17 µs`）；`off32` 跌回 `RunCompactFallback`（`9.78%` / `13.40 µs`）。
  - `mat_512x512_int64`（2 MB）：`width=104, span=64, block=512 B < step=4096 B` → 写出 **`4,160` 段**（`31.9%` / `8.22 µs`）；`off32` 跌至 `14.76 µs`。
  - `mat_1024x1024_fp32`（4 MB）：`width=208, span=64, pack=2, block=256 B < step=4096 B` → 写出高达 **`16,640` 段**！

---

## 二、需要交付的两个独立单变量候选补丁（严禁堆叠混在一个补丁里）

### 候选 1：`G3A_GRID_WIDE_SPAN.patch`（P0：降低 `CTD_GRID` 写段数 4×–16×）
- **目标**：仅修改 `H2` 的 `SelectGrid`（`op_host/confusion_transpose_d_tiling.cpp`）及必要的 `CTD_GRID` 辅助逻辑，让大矩阵（`512×512`、`1024×1024`、`512×1024`、`[4,256,256]`、`[2,512,512]` 的 FP16/BF16/FP32/INT64）优先选择更大的 `span`（尽量使 `block = span * run == step` 触发 `dense=true` 单次连续大突发写，或显著压低 `writeSegs`），同时保持：
  - `40` 核下负载不失衡（`jobs` 充分覆盖多核，不能为了大 `span` 退化成 4 核）；
  - `TPipe` 总 UB 严格 `<= 160 KB`（`2 * depth * width * span * run + lut <= 163840 B`）；
  - **零新增 TilingKey、零改动 `CTDCompact` 64B ABI、严禁引入裸 `TransDataTo5HD` 或去掉 `TPipe`/`DataCopyPad`**。
- **量化验收目标**：
  - `mat_512x512_fp32` 估算写段数从 `2,240` 压至 `<= 256`（理想 `<= 64` 且 `dense=true`）；
  - `mat_1024x1024_fp32` 从 `16,640` 压至 `<= 1,024`；
  - `mat_512x512_int64` 从 `4,160` 压至 `<= 512`；
  - 读放大比 `mock_read_amp == 1.00`（不得为凑写段牺牲读放大）。

### 候选 2：`G3B_GRID_SINGLE_OFF32.patch`（P1：单实例 `off32` 移位，可叠加于 `H2` 或 `G3A`）
- **目标**：解决 `mat_512x512_dt0_off32`（`13.40 µs`）与 `mat_512x512_dt9_off32`（`14.76 µs`）直接退化 `RunCompactFallback` 的问题。
- **硬性架构红线（吸取 `N1` 教训）**：
  1. **`GridTranspose` 在 `CTD_GRID` 分支内只能有 1 处调用点**（传入 `const uint32_t shiftBias = ...;`，严禁像 `N1` 一样写 `if/else` 两次调用导致 BiSheng 双重内联撑爆 Key 6 `.text` +75%）；
  2. 必须真正命中 `mat_512x512_fp32_o32`、`mat_512x512_int64_o32`、`mat_1024x1024_fp32_o32`（需在报告中打印命中标记 `canShift=1`）；
  3. 仅在读放大 `<= 1.15×` 时启用（禁止在 `128×129` 等每核仅 1 tile 的小矩阵上把读流量翻倍）；
  4. 严格检查 `b[trimHead]` 32B 对齐、512B 核写所有权无重叠、以及 `yBias ∈ {32, 64, ..., 480}` 全覆盖。

---

## 三、强制硬件与工程红线（违反任一条直接打回）
1. **单补丁精简**：每个 `.patch` 严格基于 `H2` 生成 unified diff，改动量控制 **`< 200` 行**，便于 Codex 1 分钟内人工精审。
2. **禁止项**：
   - ❌ 禁止任何 `__aicore__` 内 C++11 Lambda（必须跑通 `tools/check_bisheng_cce.py`）；
   - ❌ 禁止手写无 `TPipe` 的 `RawNLast` / `RawGrid5HD` / `DataCopy` 替代 `DataCopyPad`；
   - ❌ 禁止任何硬编码 `coord[16]`（必须用 `CTD_MAX_RANK`）或无视 `p.tileBytes` 写死 UB；
   - ❌ 禁止把 `M1a` / `M1b` / `G3A` / `G3B` 混打包。
3. **离线回归门禁**：
   - 全量现有本地回归 + `G2_repro_edge_cases.json` 全部 39 例（含 `yBias ∈ {0, 32, 64, 480}`、`cores ∈ {20, 24, 32, 40}`、`UB ∈ {32 KB, 160 KB, 192 KB}`）100% 逐字节 PASS；
   - 核对 `MAX_UB <= 163840 B`（Key 6 `TPipe` 路径）且 `MAX_DMA_BLOCKS <= 4095`。

---

## 四、交付物清单（全部放入 `validation_v722_gemini/g3_grid_work/`）
1. `G3A_GRID_WIDE_SPAN.patch` + 对比表 `G3A_metrics.md`（逐例列出 `H2 vs G3A` 的 `width/span/pack/step/jobs/UB/writeSegs/readAmp`）；
2. `G3B_GRID_SINGLE_OFF32.patch` + 对比表 `G3B_metrics.md`（列出 `canShift` 命中率、读放大比与多核 512B 边界写区间无重叠证明）；
3. `regression_g3.log`（完整离线回归与 `check_bisheng_cce.py` 通过日志）。

> **交付后暂停**：不要自行提交 CANNJudge；将上述 3 份产物交由 **Codex** 精审并在健康 910B3 上通过 `mssanitizer` + 500 例实机测速后，再签发下一版正式提交包。
