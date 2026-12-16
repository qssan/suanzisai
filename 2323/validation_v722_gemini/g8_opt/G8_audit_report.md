# G8 离线优化审计报告（2323 ConfusionTransposeD）

**基线主干**：`ConfusionTransposeD_2323_V718_CODEX_G4.zip`（GitHub commit `85eebba6dc40ed6c4ee3c49366ca5b3236d76135`）  
**工作目录**：`2323/validation_v722_gemini/g8_opt/`  
**补丁**：`G8A_HOST_MERGED_ROWS_PROMOTE.patch`（25 行，仅改 `op_host/confusion_transpose_d_tiling.cpp` L502–523，零内核改动，与 G5A/G5B/G6A/G7A 100% 正交无冲突）

## 1. 优化动机与实测定位

在 910B3 `roofline500.csv` 实测中，两类中小尺寸非 32B 对齐行转置长期处于长尾高时延区间：

1. **`descriptor_33x127_{dt0,dt1,dt27}_off{0,32}`**（6 例，910B3 实测 `4.36–5.57 us`）：原走 Key 8（`CTD_ROW` / `RawRows`），因 `extent[0]=127 < 128` 恰好错过 Key 13（`CTD_MERGED_ROWS` / `RawMergedRows`）晋升门槛，被迫发出 **127 次非 32B 对齐短 MTE3 写（66B/132B）**。
2. **`descriptor_5x820_{dt0,dt1,dt27}_off{0,32}`**（6 例，910B3 实测 `4.10–4.19 us`）：原走 Key 5（`CTD_FLAT`），因 `flat.kind == 0` 且 `seed = 40/80` 未进入 Key 13 晋升分支，被迫在向量单元执行**浮点除法/floor 索引计算 + 2 次分段 MTE3 写**。

## 2. G8A 改动摘要（纯 Host 晋升）

将 `ConfusionTransposeDTilingFunc` 中 Key 13（`CTD_MERGED_ROWS`）的晋升条件从：
- `flat.kind == 1 && flat.rank == 2 && flat.extent[0] >= 128 && seed <= 288 && seed <= 2U * flat.extent[0]`

安全放宽为：
- `(flat.kind == 1 || flat.kind == 0) && flat.rank == 2 && flat.extent[0] >= 120`
- 显式增加设备侧与软模拟双 UB 预算护栏与边界锁：
  - `flat.extent[0] >= group && flat.extent[0] <= 4095`
  - `2 * denseIn + denseIdx <= budget`（保证真实 910B `RawMergedRows` 稠密 UB `<= 184 KB`）
  - `denseIn + padOut + padOut / flat.wordBytes * 4 <= budget`（保证软模拟回退 `FlatRowGather` UB 不超限）
  - `seed <= 576 && (seed <= 288 || flat.extent[0] >= 120)`

## 3. 500 例回放与设备侧预期收益

`replay500` 中共 **12 例**受影响（0 例回归，其余 488 例比特级不变）：

| 用例组 | 例数 | Key 变化 | 原 910B3 用时 | 设备侧执行变化（`RawMergedRows`） | 设备侧稠密 UB |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `descriptor_33x127_dt0_off{0,32}` | 2 | `8 -> 13` | `4.36–5.57 us` | 127 次 132B 碎写 -> **1 次 16,764B 连续 `RawWrite`** | `50,560 B`（49.4 KB） |
| `descriptor_33x127_dt1/27_off{0,32}` | 4 | `8 -> 13` | `4.65–4.74 us` | 127 次 66B 碎写 -> **1 次 8,382B 连续 `RawWrite`** | `33,856 B`（33.1 KB） |
| `descriptor_5x820_dt0_off{0,32}` | 2 | `5 -> 13` | `4.17–4.19 us` | 浮点 div/floor + 2 次写 -> **零浮点 + 1 次 16,400B 连续 `RawWrite`** | `49,472 B`（48.3 KB） |
| `descriptor_5x820_dt1/27_off{0,32}` | 4 | `5 -> 13` | `4.10–4.13 us` | 浮点 div/floor + 2 次写 -> **零浮点 + 1 次 8,200B 连续 `RawWrite`** | `33,088 B`（32.3 KB） |

注：`CTD_SOFT_MOCK` 模式下 Key 13 回退至 `FlatRowGather`，故 `replay500` 统计中的 `wrSeg=127/820` 仅反映软模拟；真实 910B 设备走 `RawMergedRows`（`op_kernel/confusion_transpose_d.cpp` L777–808），全程仅 1 次 `RawRead` + 1 次连续 `RawWrite(y, out, 1, total)`。

## 4. RE 风险双遍复查

1. **零内核代码修改**：`RawMergedRows` 为 `V718_CODEX_G4` 已在 910B3 上通过 12/12 sanitizer 的既有内核，无新 Key、无新 `TPipe`、无代码膨胀。
2. **字宽与对齐不变量**：`FlatPlan` 保证 `p.runBytes >= 2 && p.runBytes % 2 == 0`，`wordBytes` 与设备端 `kPayloadBytes >= 4 ? 4U : 2U` 完全一致；`group = 32 / (row & -row) ∈ {2,4,8,16}` 保证 `group * row % 32 == 0`，故 `unit = seed` 必为 8（4B）或 16（2B）的倍数，`RawRepeat` 与 `AddsImpl` 所有 `index + n * unit` 偏移严格 32B 对齐。
3. **无越界与无溢出**：显式守卫 `extent[0] >= group` 确保 `copies >= 1`、`tail < unit`；`FlatPlan` 已守卫 `words * maxStride + totalBytes <= INT32_MAX`，故 `copies * delta` 永不触发 `int32_t` 溢出。
4. **UB 与 DMA 边界**：`256 + 2 * denseIn + denseIdx <= 188,416 B`（184 KB < 192 KB），`totalBytes <= 131,072 B`，`RawRead`/`RawWrite` 均为单段 `nBurst=1`。
5. **设备侧精确模拟审计**：新增 `g8a_merged_audit` 对 616 组边界 shape × 8 种 dtype 逐位模拟 `RawMergedRows`（含 `RawRepeat`、`AddsImpl` 尾部与 `RawReorderWord`），命中 137 例 Key 13，**137/137 比特精确通过**，`max_dense_ub = 163,456 B`。

## 5. 全量离线门禁结果

- `check_bisheng_cce.py`: **PASS**
- `regression`: **18,632 / 18,632 PASS**（`KEY_CASES 5:2311, 8:2385, 13:217`, `MAX_UB=192512`, `MAX_DMA_BLOCKS=4095`）
- `replay500`: **500 / 500 PASS**（12 例晋升 Key 13，0 回归）
- `extended`: **10,080 / 10,080 PASS**（`BATCH_SELECTED=960`, `IDLE_GUARDS=5`, `MAX_UB=192512`）
- `stratified`: **528 / 528 PASS**（`MAX_UB=192512`）
- `dtype_specialized`: **11 / 11 PASS**（DT=0,1,2,3,4,6,7,8,9,10,27，`MAX_UB=192512`）
- `g8a_merged_audit`: **616 tested, 137/137 Key 13 device-exact PASS**, `max_dense_ub=163456`
