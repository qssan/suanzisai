# G9 离线优化审计报告（2323 ConfusionTransposeD）

**基线主干**：`ConfusionTransposeD_2323_V718_CODEX_G4.zip`（GitHub commit `85eebba6dc40ed6c4ee3c49366ca5b3236d76135`）  
**工作目录**：`2323/validation_v722_gemini/g9_opt/`  
**补丁**：`G9A_HOST_FLATPLAN_THRESHOLDS.patch`（22 行，仅改 `op_host/confusion_transpose_d_tiling.cpp` L224 & L267，零内核改动，与 G5A/G5B/G6A/G7A/G8A 100% 正交无冲突）

## 1. 优化动机与实测定位

在 910B3 `roofline500.csv` 中筛选“V718 与 v716 仍走同一 Key 且尚未被 G5–G8 覆盖”的剩余最高耗时热点，定位到两处纯 Host `FlatPlan` 阈值切分失配：

1. **`nhwc_c100_p2_dt4_off{0,32}`**（2 例，910B3 实测 **`4.77 / 4.71 us`**，全 500 例中 **Key 3 最慢第 1 名**）：
   - 仅因 `scalarEntries = 360 > 192` 被 `FlatPlan` Key 8（`RawRows`）拒绝，被迫跌入 Key 3（`RawSmall`），导致 **14 次跨步 MTE2 读（154 段）+ 154 次非 32B 对齐 100B MTE3 碎写**（而相邻的 `nhwc_c96_p2_dt4` 仅 `2.44–2.46 us`）。
2. **`mat_64x128_{dt1,dt27}_off{0,32}`**（4 例，910B3 实测 **`4.26–4.32 us`**，全 500 例中 **Key 9 最慢第 1 名**）与 **`mat_64x64_dt0_off{0,32}`**（2 例，`3.02–3.04 us`）：
   - 仅因 `FlatPlan` L224 写成严格不等式 `p.totalBytes > 16384`，恰好把 `totalBytes == 16384` 的 `64×128 FP16/BF16` 和 `64×64 FP32` 留在了单核 Key 9（`RawSeedGeneral` 标量+8192次 `Gather`，峰值 UB `65,536 B`），错过了硬件 `TransDataTo5HD`（Key 6，仅 8 次 `5HD`、峰值 UB 减半至 `32,768 B`；对比 32KB 的 `mat_64x128_dt0` 走 Key 6 仅 `2.95 us`、8KB 的 `mat_64x128_dt4` 走 `5HD` 仅 `2.54 us`）。

## 2. G9A 改动摘要（纯 Host `FlatPlan` 阈值校准）

1. **L224**：将 `p.totalBytes > 16384` 校准为 `(p.totalBytes > 16384 || (p.totalBytes == 16384 && p.runBytes <= 4))`，精准放行 16 KB 且支持硬件 `TransDataTo5HD`（`runBytes ∈ {2, 4}`）的 2D/3D 矩阵进入 Key 6，不误伤无 `5HD` 的 `int64`（`runBytes == 8`）。
2. **L267**：仅当存在 `small` 回退、总写入段数 `>= 64` 且行合并后写段数至少缩减 **4 倍**（`totalBytes / row * 4 <= totalBytes / runBytes`）时，将 `scalarEntries` 上限从 `192` 放宽至 `384`，让 `nhwc_c100_p2_dt4` 进入 Key 8（`RawRows`）。

## 3. 500 例回放精准对比（8 例命中，0 回归）

| 用例组 | 例数 | 原 910B3 用时 | Key 变化 | 关键指标变化 | 峰值 UB 变化 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nhwc_c100_p2_dt4_off{0,32}` | 2 | `4.77 / 4.71 us` | `3 -> 8` | `rdC 14->1 (-92.9%)`, `rdS 154->1 (-99.4%)`, **`wrS 154->22 (-85.7%)`** | `19,712 -> 61,888 B` |
| `mat_64x128_dt1/27_off{0,32}` | 4 | `4.26–4.32 us` | `9 -> 6` | 8192 次 `Gather` -> **8 次硬件 `TransDataTo5HD`** | `65,536 -> 32,768 B (-50.0%)` |
| `mat_64x64_dt0_off{0,32}` | 2 | `3.02 / 3.04 us` | `9 -> 6` | 4096 次 `Gather` -> **8 次硬件 `TransDataTo5HD`** | `49,152 -> 32,768 B (-33.3%)` |

## 4. RE 风险双遍复查

1. **零内核修改**：仅改动 2 行 Host 路由条件，目标均是 `V718_CODEX_G4` 已在 910B3 上通过 12/12 sanitizer 的既有内核（Key 6 `GridTranspose` 与 Key 8 `RawRows`），零新 Key、零新 `TPipe`、零二进制体积增长。
2. **对齐与边界不变量**：
   - Key 6 路径仅在 `runBytes <= 4` 且 `(extent[last] * runBytes) % 32 == 0` 时进入，硬件 `HalfGrid/WordGrid` 严格 32B 对齐，UB 仅 `32,768 B << 163,840 B`。
   - Key 8 路径已由 `FlatPlan` 既有条件锁死 `input + out + out / word * 4 <= rowBudget`（严格 `<= 184 KB`）及 `totalBytes / row <= 4095`，`scalarEntries <= 384` 仅控制标量 seed 长度，不改变 `RawRepeat` 的 32B 对齐不变量。
3. **正交性**：改动位于 `op_host/confusion_transpose_d_tiling.cpp` L224 & L267，与 `G8A`（同文件 L502–523）相隔 230+ 行，与 `G5A/G5B/G6A/G7A` 不同文件，零合并冲突。

## 5. 全量离线门禁结果

- `check_bisheng_cce.py`: **PASS**
- `regression`: **18,632 / 18,632 PASS**（`MAX_UB=192512`, `MAX_DMA_BLOCKS=4095`）
- `replay500`: **500 / 500 PASS**（8 例精准命中，0 回归）
- `extended`: **10,080 / 10,080 PASS**（`BATCH_SELECTED=960`, `IDLE_GUARDS=5`, `MAX_UB=192512`）
- `stratified`: **528 / 528 PASS**（`MAX_UB=192512`）
- `dtype_specialized`: **11 / 11 PASS**（DT=0,1,2,3,4,6,7,8,9,10,27，`MAX_UB=192512`）
