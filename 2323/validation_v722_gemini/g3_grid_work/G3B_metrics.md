# G3B (`G3B_GRID_SINGLE_OFF32.patch`) 逐例指标对比表（H2 57.57 基线 vs G3B）

- **补丁位置**：`G3B_GRID_SINGLE_OFF32.patch`（194 行 unified diff，仅修改 `op_kernel/confusion_transpose_d.cpp`）
- **架构红线核验**：`CTD_GRID` 分支内 **`GridTranspose` 调用点 == 1**（杜绝 `N1` 双重内联 `.text` 膨胀）；`qDepth = shiftBias ? 1U : g.depth` 严格保 UB 与 FIFO 顺序；覆盖 `yBias ∈ {32, 64, ..., 480}` 全 32B 对齐偏移。

## 核心 14 个 `CTD_GRID` 矩阵 `canShift` 命中与 `off32` / `off480` 对比（40 核，192 KB UB）

| 测例 | `canShift` (`o32/o64/o480`) | H2 `o32` 状态 (`UB / wSeg`) | G3B `o32` (`UB / wSeg / rAmp`) | G3B `o480` (`UB / wSeg / rAmp`) | 叠加 `G3A+G3B` `o32` `wSeg` (预览) |
|---|---:|---|---|---|---:|
| `mat_512x512_fp32` | **`1/1/1`** | Fallback (`188K / 1038`) | Grid (`56K / 2104 / 1.0000`) | Grid (`56K / 2104 / 1.0000`) | **63** |
| `mat_512x512_fp16` | **`1/1/1`** | Fallback (`188K / 1055`) | Grid (`32K / 1056 / 1.0000`) | Grid (`32K / 1056 / 1.0000`) | **63** |
| `mat_512x512_int64` | **`1/1/1`** | Fallback (`188K / 1024`) | Grid (`136K / 4200 / 1.0000`) | Grid (`136K / 4200 / 1.0000`) | **63** |
| `mat_512x512_uint8` | **`1/1/1`** | Fallback (`188K / 1039`) | Grid (`32K / 79 / 1.0000`) | Grid (`32K / 79 / 1.0000`) | **79** |
| `mat_1024x1024_fp32` | **`1/1/1`** | Fallback (`188K / 4018`) | Grid (`104K / 16592 / 1.0000`) | Grid (`104K / 16592 / 1.0000`) | **95** |
| `mat_1024x1024_fp16` | **`1/1/1`** | Fallback (`188K / 4057`) | Grid (`112K / 4208 / 1.0000`) | Grid (`112K / 4208 / 1.0000`) | **95** |
| `mat_256x1024_fp32` | **`1/1/1`** | Fallback (`188K / 1063`) | Grid (`56K / 2104 / 1.0000`) | Grid (`56K / 2104 / 1.0000`) | **95** |
| `mat_1024x256_fp32` | **`1/1/1`** | Fallback (`188K / 1063`) | Grid (`56K / 2104 / 1.0000`) | Grid (`56K / 2104 / 1.0000`) | **47** |
| `mat_512x1024_fp32` | **`1/1/1`** | Fallback (`188K / 2048`) | Grid (`104K / 4200 / 1.0000`) | Grid (`104K / 4200 / 1.0000`) | **95** |
| `mat_128x129_fp32` | **`1/1/1`** | Fallback (`188K / 137`) | Grid (`16K / 40 / 1.0000`) | Grid (`16K / 40 / 1.0000`) | **40** |
| `bat_4x256x256_fp32` | **`1/1/1`** | Fallback (`188K / 1063`) | Grid (`56K / 2272 / 1.0000`) | Grid (`56K / 2272 / 1.0000`) | **284** |
| `bat_8x128x128_fp32` | **`1/1/1`** | Fallback (`188K / 1063`) | Grid (`32K / 536 / 1.0000`) | Grid (`32K / 536 / 1.0000`) | **536** |
| `bat_2x512x512_fp16` | **`1/1/1`** | Fallback (`188K / 2048`) | Grid (`64K / 2176 / 1.0000`) | Grid (`64K / 2176 / 1.0000`) | **158** |
| `bat_16x256x256_fp16` | **`1/1/1`** | Fallback (`188K / 8192`) | Grid (`96K / 3104 / 1.0000`) | Grid (`96K / 3104 / 1.0000`) | **3104** |

## 多核 512B 边界写区间无重叠证明
设 `yBias = (uint64_t)y & 511`，满足 `yBias ∈ {32, 64, ..., 480}` 且 `yBias % run == 0`、`yBias < g.step`、`g.span == g.inner`、`g.step == extent[last] * run`：
1. **512B 边界条件**：`CanShiftGrid` 强制满足 `((g.pack * block) & 511) == 0 && (g.step & 511) == 0`（非稠密路径，如 `H2` 的 `512×512`/`1024×1024`）或 `g.step == block && g.pack == 1 && ((g.width * g.step) & 511) == 0 && ((g.rows * g.step) & 511) == 0`（稠密路径，如 `G3A` 与 `128×129`）。因此所有原始作业边界 `B_k` 均为 `512` 的整数倍。
2. **移位后物理 GM 地址严格对齐 512B**：每个内部作业边界统一左移 `yBias` 至逻辑偏移 `B'_k = B_k - yBias`。对应的物理 GM 地址为 `y + B'_k = (y - yBias) + B_k`；因 `y - yBias ≡ 0 (mod 512)` 且 `B_k ≡ 0 (mod 512)`，所有相邻核的交界点均落在精确的 512B 物理页边界上，任意两核写入的 512B 扇区集合交集为空。
3. **首尾与跨 batch 完备性**：
   - 张量首部 `[0, block - yBias)` 由 `job = 0, part = 0`（`r == 0, batch == 0`）通过 `b[wrap]`（32B 对齐）写出；
   - 跨 batch 首行前导 `[batch * rows * step - yBias, batch * rows * step)` 由对应 `r == 0, batch > 0` 作业通过 `CopyShiftedTail` 写出（其右端 `y + batch*rows*step - yBias` 与左端均由同一核独占）；
   - 张量尾部 `[totalBytes - yBias, totalBytes)` 仅由末作业 `(j == g.jobs - 1 && part == g.pack - 1)` 按 `chunk <= block` 分块补齐，与上一核以 `y + totalBytes - yBias`（512B 边界）精确隔开。
4. **全量仿真验证**：离线仿真器内置 512B 核写页所有权冲突断言，在 `replay500`（500/500）及 `G2_repro_edge_cases.json` 39 例 × `{yBias=0,32,64,480} × {cores=20,24,32,40} × {UB=32K,160K,192K}`（1,624/1,624）下均 0 冲突、逐字节 100% PASS。
