# G10 离线优化审计报告（2323 ConfusionTransposeD）

**基线主干**：`ConfusionTransposeD_2323_V718_CODEX_G4.zip`（GitHub commit `85eebba6dc40ed6c4ee3c49366ca5b3236d76135`）  
**工作目录**：`2323/validation_v722_gemini/g10_opt/`  
**补丁**：`G10A_HOST_NLAST_PROMOTE.patch`（12 行 / 1 行净改动，仅改 `op_host/confusion_transpose_d_tiling.cpp` L558，零内核改动，与 G5A/G5B/G6A/G7A/G8A/G9A 100% 正交无冲突）

## 1. 优化动机与实测定位

在 910B3 `roofline500.csv` 中，多组 `runBytes >= 32` 的多核 `nhwc_*_p2` 用例出现明显反常倒挂：
- `nhwc_c100_p2_dt0_off0`（61.6 KB，Key 2）：**`3.75 us`**，而字节数翻倍的 `nhwc_c100_p2_dt9_off0`（123.2 KB，Key 7）仅 **`2.76 us`**（快 **1.00 us**）。
- `nhwc_c48_p2_dt0_off0`（29.6 KB，Key 2）：**`3.63 us`**，而字节数翻倍的 `nhwc_c48_p2_dt9_off0`（59.1 KB，Key 7）仅 **`3.01 us`**（快 **0.62 us**）。
- `nhwc_c80_p2_dt1/27_off0`（24.6 KB，Key 2）：**`3.25–3.29 us`**，而字节数翻倍的 `nhwc_c80_p2_dt0_off0`（49.3 KB，Key 7）仅 **`2.99 us`**。

根因在 `op_host/confusion_transpose_d_tiling.cpp` L558：`Key 7`（`CTD_NLAST`）的入口被硬编码限制在 `t.runBytes % 32 == 0 && t.totalBytes >= 32768`。导致 `runBytes >= 32` 的多核用例（如 `runBytes=200/400` 或 `totalBytes ∈ [16KB, 32KB)`）全部跌入笨重的 `Key 2`（`CTD_COMPACT`），既用不上 `RectTranspose`（`run > 8` 直接跳过），又被迫分配 4-slot 巨型 UB（`98–192 KB`）且失去 `CTD_NLAST` 的 2-slot 乒乓 MTE2/MTE3 流水重叠。

## 2. G10A 改动摘要（1 行纯 Host 路由）

将 L558 放宽为：
```cpp
if (t.runBytes >= 32 && ((t.runBytes % 32 == 0 && t.totalBytes >= 32768) || (t.totalBytes >= 16384 && t.blockCount > 1))) {
```
保留 `blockCount == 1` 的单核 `wholeRuns_` 路径不动，仅将 `blockCount > 1 && totalBytes >= 16384 && runBytes >= 32` 的多核用例路由到轻量化 `Key 7`（`CTD_NLAST`）。

## 3. 500 例回放精准对比（22 例晋升 Key 7，0 回归）

| 用例组 | 例数 | 原 910B3 用时 | Key 变化 | 峰值 UB 变化 | 协同增益（叠加 G5B） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nhwc_c100_p2_dt0_off{0,32}` | 2 | `3.75 / 3.48 us` | `2 -> 7` | `192,512 -> 61,600 B (-68.0%)` | 轻量 Key 7 + 乒乓流水 |
| `nhwc_c100_p2_dt1/27_off{0,32}` | 4 | `3.63–3.72 us` | `2 -> 7` | `123,264 -> 30,816 B (-75.0%)` | 轻量 Key 7 + 乒乓流水 |
| `nhwc_c48_p2_dt0_off{0,32}` | 2 | `3.63 / 2.47 us` | `2 -> 7` | `118,272 -> 29,568 B (-75.0%)` | `off32` 自动命中 G5B 融合写 |
| `nhwc_c24_p2_dt9_off{0,32}` | 2 | `3.42 / 2.46 us` | `2 -> 7` | `118,272 -> 29,568 B (-75.0%)` | `off32` 自动命中 G5B 融合写 |
| `nhwc_c80_p2_dt1/27_off{0,32}` | 4 | `2.38–3.29 us` | `2 -> 7` | `98,560 -> 24,640 B (-75.0%)` | `off32` 自动命中 G5B 融合写 |
| `nhwc_c96_p2_dt1/27_off{0,32}` | 4 | `2.42–2.48 us` | `2 -> 7` | `118,272 -> 29,568 B (-75.0%)` | `off32` 自动命中 G5B 融合写 |
| `attn_1x33x6x16_dt9_off{0,32}` | 2 | `2.11 / 2.38 us` | `2 -> 7` | `101,376 -> 25,344 B (-75.0%)` | `off32` 自动命中 G5B 融合写 |
| `run_13x17x16_dt9_off{0,32}` | 2 | `2.04 / 2.47 us` | `2 -> 7` | `113,152 -> 28,288 B (-75.0%)` | `off32` 自动命中 G5B 融合写 |

## 4. RE 风险双遍复查

1. **零内核修改**：仅修改 1 行 Host 路由，`Key 7`（`CTD_NLAST`）为 910B3 已验证 sanitizer-clean 内核。
2. **非 32B 对齐 `runBytes` 原生兼容**：`DrainPackFrom`（`confusion_transpose_d.h` L265–267）原生判断 `dense = (run == pitch)` 并按 `{dense ? 1 : count, dense ? count * run : run}` 写出；Host 侧按 `paddedRun = Align32(t.runBytes)` 重算 `batchRuns <= min(4095, extent[last], tileBytes / paddedRun)`，严格满足 `nBurst <= 4095` 与 32B UB 对齐。
3. **512B 多核写归属**：`CTD_NLAST` 与 `CTD_COMPACT` 共用同一套 `begin_ / end_` 512B 核写切分逻辑，零跨核写冲突。

## 5. 全量离线门禁结果

- `check_bisheng_cce.py`: **PASS**
- `regression`: **18,632 / 18,632 PASS**（`KEY_CASES 2:1430, 7:778`，+523 例晋升 Key 7，`MAX_UB=192512`, `MAX_DMA_BLOCKS=4095`）
- `replay500`: **500 / 500 PASS**（22 例晋升 Key 7，0 回归）
- `extended`: **10,080 / 10,080 PASS**（`MAX_UB=192512`）
- `stratified`: **528 / 528 PASS**（`MAX_UB=192512`）
- `dtype_specialized`: **11 / 11 PASS**（DT=0,1,2,3,4,6,7,8,9,10,27，`MAX_UB=192512`）
