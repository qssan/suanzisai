# G_COMBO_7 联合回归审计报告（2323 ConfusionTransposeD）

**基线主干**：`ConfusionTransposeD_2323_V718_CODEX_G4.zip`（GitHub commit `85eebba6dc40ed6c4ee3c49366ca5b3236d76135`）  
**工作目录**：`2323/validation_v722_gemini/g_combo_7/`  
**联合补丁**：`G_COMBO_7_V718_ALL.patch`（627 行 unified diff，严格等价于 `G5A + G5B + G6A + G7A + G8A + G9A + G10A`，`patch -p1 --fuzz=0` **7/7 零冲突**）

## 1. 7 份正交单变量补丁清单

| 补丁 | 修改文件与范围 | 命中热点 | 核心收益 |
| :--- | :--- | :--- | :--- |
| **`G5A`** | `confusion_transpose_d.cpp` L196–450 | Key 6 `CTD_GRID` 全部 36 例 | 恢复 `off0` 零开销热路径 + `noinline` 隔离 `off32`，目标将 FP32 Key 6 压回 `<= 16 KB` |
| **`G5B`** | `confusion_transpose_d.h` L268–395 | Key 7 `CTD_NLAST` `off32` 17 例 | 融合打包快路径，`wrCall/wrSeg` **-49.4% ~ -66.1%**，含 `Minimum(4095)` 护栏 |
| **`G6A`** | `confusion_transpose_d.cpp` L880–1030 | Key 11/12 `perm_7x20x64_*_off32` 4 例 | 从 1 核串行升级 **7 核并行**，峰值 UB **-83.3% ~ -85.7%**（`184 KB -> 30 KB`） |
| **`G7A`** | `confusion_transpose_d.h` L352–395 | Key 2 `mat_257x131` / `nhwc_c*_p3` 26 例 | 自适应行高 `fitH`，`rd/wrCall` **-25.4% ~ -35.0%**，`wrSeg` **-37.8% ~ -48.5%** |
| **`G8A`** | `tiling.cpp` L502–523 | `descriptor_33x127` / `5x820` 12 例 | 零内核改动晋升 Key 13，碎写/浮点路径合为单次连续 `RawWrite` |
| **`G9A`** | `tiling.cpp` L224 & L267 | `nhwc_c100_p2_dt4` / `mat_64x128` 8 例 | Key 3->8 写段 **-85.7%**；16KB 矩阵 Key 9->6 切硬件 `5HD`，UB **-50%** |
| **`G10A`** | `tiling.cpp` L558 | 多核 `run>=32` `nhwc_*_p2` 等 22 例 | 零内核改动从 Key 2 晋升轻量 Key 7，峰值 UB **-68.0% ~ -75.0%** |

## 2. 联合叠加协同效应（`G10A + G5B`）

在 `replay500` 中，联合版本共改善 **89 / 500 例**（外加 36 例 Key 6 设备代码生成优化），**0 回归**。其中 **12 例**触发了 **`G10A + G5B` 叠加协同**：
- `nhwc_c24_p2_dt9_off{0,32}`、`nhwc_c48_p2_dt0_off{0,32}`、`nhwc_c96_p2_{dt1,dt27}_off{0,32}`、`nhwc_c80_p2_{dt1,dt27}_off32`、`attn_1x33x6x16_dt9_off32`、`run_13x17x16_dt9_off32`
- 同时获得：**`Key 2 -> Key 7`** + **`wrCall/wrSeg 4 -> 2 (-50.0%)`** + **峰值 UB `-75.0%`**（`98–118 KB -> 24–29 KB`）！

## 3. 全量离线门禁与 RE 边界验证（100% PASS）

- **`patch -p1 --fuzz=0`**：7 / 7 补丁零冲突合入
- **`check_bisheng_cce.py`**：**PASS**（0 lambdas、0 `std::`、0 裸 `DataCopy(`、0 未验证内建指令、单 `TPipe`、单 `GridTranspose` 调用点）
- **`regression`**：**18,632 / 18,632 PASS**（`MAX_UB=192512`, `MAX_DMA_BLOCKS=4095`，`rect_200x100_fp32_bias64` `dmaR/dmaW/5hd 61 -> 37`）
- **`replay500`**：**500 / 500 PASS**（89 例可测指标改善 + 36 例 Key 6 代码体积/热路径优化，0 回归）
- **`extended`**：**10,080 / 10,080 PASS**（`BATCH_SELECTED=960`, `IDLE_GUARDS=5`, `MAX_UB=192512`）
- **`stratified`**：**528 / 528 PASS**（`MAX_UB=192512`）
- **`dtype_specialized`**：**11 / 11 PASS**（DT=0,1,2,3,4,6,7,8,9,10,27，`MAX_UB=192512`）
- **`combo_merged_audit`**：**616 tested, 137/137 Key 13 device-exact PASS**（`max_dense_ub=163456`）

## 4. 建议 Codex 上 910B3 验证顺序

1. 先按单变量补丁逐个或分组（推荐先测 `G5A` 确认 FP32 Key 6 二进制 `<= 16 KB`，再测 `G5B+G10A`、`G6A`、`G7A`、`G8A+G9A`）跑 910B3 实测与 sanitizer。
2. 如需一步到位验证全量收益，可直接应用本报告附带的 **`G_COMBO_7_V718_ALL.patch`** 上 910B3 做全量 `focus500` + sanitizer 定音。
