# Problem 2326 (`LayerNormV3`) 归档与交接文档（2026-12-20）

- **队伍**：南科启明（`swqj860674`）
- **目标平台**：Ascend 910B3（48 AIV，192 KiB UB，CANN 9.1.0，BiSheng CCE）
- **当前最佳基线（PB）**：**`G3B` — `52.21` PASS（Rank 139）**
  - 代码包：`2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip`
  - SHA256：`73cbd8460e9f9b6e2741d54d936d9b2f501cac59ca23198ea7a45b70f5b909ad`
  - 仓库落地方式：将 `2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip` 存入 `2326/历史压缩包/`，并直接解压覆盖 `2326/code/`（精确 38 文件，纯 LF）。
- **明日首包待测**：**`G5B`**（`2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip`，本地 CCE + 30/30 CPU 仿真全通过，建议先在 HiDevLab 实机跑完 35 点后再提交）。
- **榜单参考**：`TBest` = `3.48 / 3.53 / 3.46 / 3.56 / 3.55 µs`；`#1 米饭仙人2` = `95.13`（`3.48 / 3.53 / 3.46 / 3.64 / 3.55 µs`）；`#2 咸粥联盟` = `72.13`（`3.82 / 4.08 / 4.97 / 3.82 / 4.87 µs`）。

## 1. 2026-12-20 实测消融全表（CANNJudge Live）

| 版本 | 代码包 | 状态 | 总分 | 排名 | T1 (`fp32`) | T2 (`fp16`) | T3 (`bf16`) | T4 (`fp32 scalar`) | T5 (`bf16 scalar`) | 较 G3B PB | 核心改动与结论 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `S3A` | 历史基线 | PASS | 50.90 | — | 4.37µs | 4.32µs | 9.38µs | 4.25µs | 9.78µs | -1.31 | 起点基线 |
| `G1A` | `2326_G1A_HYBRID_REG_RNE_CLEAN38.zip` | PASS | 50.75 | — | 4.42µs | 4.45µs | 15.75µs | 4.34µs | 15.58µs | -1.46 | `rows<=16` 标量 RNE 在 T3/T5 严重退化 |
| `G2A` | `2326_G2A_WIDE_FASTFOLD_PIPEV_TINY_CLEAN38.zip` | PASS | 51.78 | 147 | 4.39µs | 4.36µs | 9.30µs | 4.24µs | 9.80µs | -0.43 | 回退标量 RNE + 保留 `FastFoldTileBf16` + `TinyBf16` 预取（`+0.88`） |
| `G2B` | `2326_G2B_TREE_BF16_TINY_DIAG_CLEAN38.zip` | WA | — | — | 4.29µs | 4.36µs | 5.29µs (`61.46% WA`) | — | — | 失效 | 对照实证：6 步二叉树 BF16 必 WA（`118/192`），**严格从左到右顺序 BF16 规约**为刚性要求 |
| `G3A` | `2326_G3A_WIDE64_COLDTINY_SPLITFP32_CLEAN38.zip` | PASS | 51.75 | 148 | 4.35µs | 4.44µs | 9.87µs | 4.56µs | 10.12µs | -0.46 | 隐藏点 `+0.17`（64 行 `WideTiledBf16` + `SCH_MODE_11`），但 `ColdTiny` + `TinyBf16 OrderedStep` 拖累 T1–T5 `-0.20` |
| **`G3B` (PB)** | **`2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip`** | **PASS** | **52.21** | **139** | **4.24µs** | **4.30µs** | **9.35µs** | **4.26µs** | **9.80µs** | **0.00** | 回退 `ColdTiny`/`OrderedStep`，新增 `RunFast` 纯 BF16 `width>=512` 路由至 64 行 `WideTiledBf16`（`+0.43`） |
| `G4A` | `2326_G4A_WIDE128_MIXEDBF16_BAT128_CLEAN38.zip` | PASS | 51.88 | 148 | 4.26µs | 4.51µs | 9.55µs | 4.60µs | 10.03µs | -0.33 | 128 行导致 `tileC 128->64`、`bf16ColCap 32->16`，隐藏点 `-0.08` |
| `G4B` | `2326_G4B_WIDE64_2DDMA_MIXEDBF16_CLEAN38.zip` | PASS | 50.52 | 160 | 4.23µs | 4.32µs | 9.32µs | 4.29µs | 9.83µs | -1.69 | 2D 跨步 `DataCopyPad` 替换对齐 `Load1DAl` 导致隐藏点 `-1.69`，反证 `WideTiledBf16` 隐藏占比极高 |
| `G5A` | `2326_G5A_SWPIPE_BATCHES_WIDEBF16_CLEAN38.zip` | TLE | — | — | 4.19µs | 4.34µs | 9.31µs | 4.36µs | 9.92µs | 失效 | `WideTiledBf16` Pass 1/2/3 每 tile 64 条 `Load1DAl` 跨 tile 流水导致隐藏点超时 |
| `G5B` | `2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip` | 待提交 | — | — | — | — | — | — | — | 待测 | 隔离验证：仅保留 `Batches()` 提前 MTE2 预取（0 额外 UB）+ `Run()` 混合 BF16 分流 |

### 今日代码包 SHA256 清单

- `2326_G2A_WIDE_FASTFOLD_PIPEV_TINY_CLEAN38.zip`: `6164686b1feb768b86a4b4a0bd658932af877e090bc0ba9a35b1af4a16565be7`
- `2326_G2B_TREE_BF16_TINY_DIAG_CLEAN38.zip`: `95b0231ba3254103ea5f769767335152a54e73d1397e45dec3960e191750e9c8`
- `2326_G3A_WIDE64_COLDTINY_SPLITFP32_CLEAN38.zip`: `023c2501dacef4cc95e163ffaa5574338747852fd8514a5a874fa2bc3c89d521`
- `2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip` **(PB)**: `73cbd8460e9f9b6e2741d54d936d9b2f501cac59ca23198ea7a45b70f5b909ad`
- `2326_G4A_WIDE128_MIXEDBF16_BAT128_CLEAN38.zip`: `bb4953ff7ead0330b0c11c63a5033491e5d3f2dd423068182973d9ad6a977af9`
- `2326_G4B_WIDE64_2DDMA_MIXEDBF16_CLEAN38.zip`: `8eabd8b279483f04627498a26d0be5a6d677a04bd775d7105a5dfd683a2fd76a`
- `2326_G5A_SWPIPE_BATCHES_WIDEBF16_CLEAN38.zip`: `c8a66f0279d6fd844d580c122460ea04c237fadcfbb703e84a0d6a1de9d7d0df`
- `2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip` **(明日首包)**: `eae402834c4254994ee507ea49f4b732ea8f1ec543002c1306373a86bc5c360d`

## 2. 已证实的 910B3 硬件与评测红线（禁止重复踩坑）

1. **禁止用 2D 跨步 `DataCopyPad` 替换 32B 对齐 `Load1DAl`/`Write1DAl`（`DataCopy`）**：`G4B` 实测 `-1.69` 分。
2. **禁止在 `WideTiledBf16` 内对 64 行 `Load1DAl` 循环做跨 tile MTE2 流水**：`G5A` 触发隐藏点 TLE。
3. **BF16 规约必须严格从左到右顺序累加**：纯 FP32 `WRS`（`S5A`）与 6 步二叉树（`G2B`）均在 T3 报 `61.46% WA`（`118/192`）。
4. **`WideTiledBf16` 甜点参数锁定 `rowsPerBatch=64, tileC=128`**，`Batches` BF16 锁定 `maxBatchRows=64, bf16ColCap=32`。
5. **禁止 `LayerNormV3Tiny` 加 `ColdTiny`（T4 `+0.32µs`）、禁止 `TinyBf16` 用 `OrderedStep`（T3 `+0.57µs`）、禁止小形状 `4×48` 走标量 UB RNE（T3 `15.75µs`）**。

## 3. 明日实机验证与推进路线

1. **HiDevLab 实机跑 `2326/hidevlab_bench_g5/`（零提交额度）**：
   - 正反向配对对比 `G3B`（PB）vs `G5B` 在全部 35 个代表形状（沿用历史 `910B3_REAL_BENCH` + `bench_2326_xray.cpp` 全量形状：T1–T5、Hunter、A1–A4、H3/H5、M5–M7、W1–W3、Transformer、SR1–SR2、WT1–WT3、U1–U3 非对齐地址）下的精度、0 RE/TLE 与端侧耗时。
   - 顺手用 `W` / `WT` 过滤器定位 `G5A` 的精确 TLE 形状。
2. **攻关 T3/T5（`9.35 / 9.80 µs → ~5 µs`）**：在 HiDevLab 用 `msprof` 拆解 `TinyBf16` 耗时，针对 `4×48` 路径做指令编排优化。
3. **深挖占比 60% 的 FP16/FP32 隐藏点**：结合实机 35 点明细，定位 `A1–A4`、`SR1–SR2`、`WT1–WT3` 与 `Batches` 中剩余冗余同步和 Host Tiling 分核短板。
