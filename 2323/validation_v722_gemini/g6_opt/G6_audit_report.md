# G6 离线单变量优化审计报告（基线：`V718_CODEX_G4`）

## 1. 瓶颈定位：Key 11 / Key 12 (`CTD_BATCH` / `CTD_BATCH_LARGE`) `off32` 退化

在 `G4`（Key 6 `off32`）与 `G5B`（Key 7 `off32`）之后，对 `roofline500.csv` 全量 500 例做 `off32` vs `off0` 扫描，**剩余最大单类 `off32` 性能回退**集中在 **Key 11 (`CTD_BATCH`)**（以及同源的 Key 12 `CTD_BATCH_LARGE`）：

| 用例 | `off0` 实测 (910B3) | `off32` 实测 (910B3) | 退化倍数 | 原版 `V718_G4B` 根因 |
| :--- | :---: | :---: | :---: | :--- |
| `perm_7x20x64_dt9` | 2.93 us | **7.92 us** | **2.70x (+4.99 us)** | 退化为单核串行 7 batch，UB 暴涨至 184,320 B |
| `perm_7x20x64_dt0` | 2.57 us | **4.85 us** | **1.89x (+2.28 us)** | 退化为单核串行 7 batch，UB 暴涨至 107,520 B |
| `perm_7x20x64_dt1` | 2.42 us | **3.40 us** | **1.40x (+0.98 us)** | 退化为单核串行 7 batch，UB 暴涨至 71,680 B |
| `perm_7x20x64_dt27` | 2.43 us | **3.41 us** | **1.40x (+0.98 us)** | 退化为单核串行 7 batch，UB 暴涨至 71,680 B |

**根因**：`RawBatch` 原实现只要检测到 `(y & 511U) != 0`，就为防相邻核共享 512B L2 cache line 而直接令 `id > 0` 全部退出（Key 11 单核串行，Key 12 更直接退回慢速 `RunBatchFallback`），白白浪费全部多核并行度。

## 2. 单变量补丁设计：`G6A_KEY11_12_BATCH_SHIFT_OFF32.patch`

- **改动范围**：仅 `op_kernel/confusion_transpose_d.cpp`（126 行 unified diff，仅改动 `RawBatch` 与对应软仿 `BatchGather`；零 Host 改动、零 Key 6 改动、零新增指令、零 lambda）。
- **准入守卫**：`canShift = (!aligned && (yBias & 31U) == 0U && (p.total & 511U) == 0U && yBias < p.total)`。
  - `BatchGatherPlan` 在 Host 侧已保证 `p.total >= 2048`、`p.total % 512 == 0`、`word ∈ {2, 4}`、`batches == blockDim`，因此所有 32B 对齐的 `yBias ∈ {32, 64, ..., 480}` 在 Key 11 与 Key 12 上 100% 命中快路径；非 32B 对齐 `yBias`（如 2/4/8/16）无缝保留原安全回退。
- **512B 核写归属严格隔离（零竞争）**：
  - 将核间输出切分边界整体左移 `yBias` 字节至严格 512B 物理对齐边界 `y + id * p.total - yBias`：
    - 核 `0` 写 `[y + 0, y + p.total - yBias)`（尾端 512B 对齐）；
    - 核 `id`（`1 <= id < batches`）先对 batch `id-1` 的尾部 `yBias` 字节做局部 `RawReorderWord`（使用 32B 对齐的 `index + (p.total - yBias) / word`）写出 `[y + id*p.total - yBias, y + id*p.total)`，再处理自身 batch `id` 写出 `[y + id*p.total, y + (id+1)*p.total - (id+1<batches ? yBias : 0))`。
  - 每核仅分配 **1 个 batch 的 UB**（与 `off0` 完全一致），复用 `RawRead` / `RawReorderWord` / `RawWrite` 已验证的 `V -> MTE3 -> S -> MTE2` 严格同步链。

## 3. 离线收益与全量门禁结果

| 用例 (`training500`) | `V718_G4B` 活跃核 / UB | `G6A` 活跃核 / UB | UB 降幅 |
| :--- | :---: | :---: | :---: |
| `perm_7x20x64_dt9_off32` | 1 核 / 184,320 B | **7 核并行 / 30,720 B** | **-83.3%** |
| `perm_7x20x64_dt0_off32` | 1 核 / 107,520 B | **7 核并行 / 15,360 B** | **-85.7%** |
| `perm_7x20x64_dt1_off32` | 1 核 / 71,680 B | **7 核并行 / 10,240 B** | **-85.7%** |
| `perm_7x20x64_dt27_off32` | 1 核 / 71,680 B | **7 核并行 / 10,240 B** | **-85.7%** |

- **全量回归门禁（100% PASS）**：
  - BiSheng CCE 静态审计：PASS（0 lambda、0 `std::`、0 裸 `DataCopy`）
  - `regression`：18,632/18,632 PASS（`KEY_CASES 11:433 12:108`，`MAX_UB=192512, MAX_DMA_BLOCKS=4095`）
  - `replay500`：500/500 PASS（仅精准命中 4 个 Key 11 `off32` 用例，其余 496 例 0 变动）
  - `extended`：10,080/10,080 PASS（`BATCH_SELECTED=960`，`MAX_UB=192512`）
  - `stratified`：528/528 PASS（`MAX_UB=192512`）
  - `dtype_specialized`：全 11 dtype 11/11 PASS（`MAX_UB=192512`）
  - `g6a_batch_stress`：1,240/1,240 PASS（`key11_hits=482`, `key12_hits=541`, 覆盖 `yBias ∈ {0,2,4,8,16,32,64,96,128,256,480}`、`batches ∈ {2,7,16,21,40}`、`MAX_UB=192512`）

## 4. 与 G5A / G5B 的正交性

`G5A`（Key 6 `.cpp` 第 196–450 行）、`G5B`（Key 7 `.h` 第 268–395 行）、`G6A`（Key 11/12 `.cpp` 第 880–1030 行）三份单变量补丁改动区间**完全正交、零冲突**，均可先在 910B3 独立定音后无损叠加。
