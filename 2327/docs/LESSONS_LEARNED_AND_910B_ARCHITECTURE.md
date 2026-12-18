# 2327 MultilabelMarginLoss 实战经验教训与 910B 架构破局复盘

> **记录时间**：2026-12-18 | **当前线上 PB**：`v36.0`（`32.61` 分，Rank 291，`50/50 PASS`） | **Top 1**：`93.00` 分（`TBest` Tests 1–5 = `3.58 / 3.49 / 3.56 / 3.56 / 3.56 us`）  
> **说明**：本文档沉淀 `v38.0` – `v46.0` 连续 8 次线上 CANNJudge 实测教训、离线仿真失真复盘、昇腾 910B（`NPU_ARCH_2201`）真实硬件指令吞吐真相及后续架构破局路线；不改动 `2327/code/`。

---

## 一、`v36.0` – `v45.0` 线上 CANNJudge 实测全纪录

| 版本 | 线上状态 | 分数 | 排名 | 相对 `v36` PB | Test 1–5 (`us`) | 核心改动与实测定性 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **`v36.0` (PB)** | **50/50 PASS** | **32.61** | **291** | — | `5.43 / 5.09 / 6.16 / 5.68 / 6.75` | 12 TilingKey 当前基线 |
| `v38.0` | 50/50 PASS | 32.27 | 302 | `-0.34` | `5.51 / 5.11 / 6.09 / 5.74 / 6.72` | 负收益：新增 `MODE_12/13/14`（12→15 Key）+ `sortThresh=18U` |
| `v39.0` | 50/50 PASS | 31.99 | 307 | `-0.62` | `5.40 / 5.19 / 6.00 / 5.60 / 6.74` | 公开点变快但隐藏点回退 |
| `v40.0` | 50/50 PASS | 31.72 | 310 | `-0.89` | `5.57 / 5.26 / 6.30 / 6.00 / 6.97` | 明显负收益：`J2` 2-tile 代码膨胀拖慢全点 `0.2–0.4 us` |
| `v41.0` | 50/50 PASS | 32.49 | 297 | `-0.12` | `5.40 / 5.10 / 6.15 / 5.80 / 6.88` | 相对 `v40` 单枪反弹 **`+0.77`**（`K1+K2+K3b`），但被 `v38–v40` 拖累 |
| `v42.0` | **TLE** | — | — | TLE | **`5.35` / `5.24` / `6.07` / `5.58` / `6.70`** | 公开点刷出全场最快，但 15 Key + `L1c` 展开触发评测超时 |
| `v43.0` | 50/50 PASS | 32.41 | 300 | `-0.20` | **`5.33`** `/ 5.20 / 6.22 / 5.78 / 6.83` | `v36 + 纯净 K1/K2/K3b`，仍落入 32 分平台抖动 |
| `v44.0` | 50/50 PASS | 32.03 | 304 | `-0.58` | `5.62 / 5.40 / 6.47 / 5.95 / 6.91` | 叠加 `L3` 后全点反慢 `0.2–0.3 us` |
| `v45.0` | 50/50 PASS | 32.22 | 310 | `-0.39` | `5.55 / 5.23 / 6.37 / 5.74 / 6.78` | 仅改 `op_host` 让 `N*C<=2048` 全走单核 `ws=0`：证伪了「Tests 1–5 被 `N*C<=2048` 多核拖慢」假设 |

---

## 二、五大核心血泪教训（后续严禁再犯）

### 教训 1：本地 CPU Mock 仿真器与 910B 真机已严重失真，不可再做微调指南针
- `v36 → v42` 仿真均值一路从 `16.3554` 压到 `16.0118 us`，但线上真机连续 8 枪全部死锁在 **`31.72 – 32.61`** 的平台期（`±0.4` 分属于真机噪声与 I-Cache 布局抖动）。
- **失真根因**：CPU 仿真器把 `Sort32/MrgSort`、`Gather`、`WholeReduceSum` 统统按与 `Add/Maxs` 近似的 `1x` 代价计费，且看不到 `TPipe` 在类内导致的标量优化失效、15 个 TilingKey 的编译膨胀、以及多核 I-Cache 串行。
- **铁律**：后续任何微调必须先过 **910B3 实机剖面**；CPU 仿真器只用于 **Anti-CE / Anti-RE / 5,670 对抗正确性 / ASan 排雷**，不再用于指导微秒级微调。

### 教训 2：32.61 vs 93.00 是「3.4 倍架构代差」，绝非几个 `PipeBarrier` 能补回
- **量级算账**：公开点 1–5 我们均值约 `5.8 us`（`TBest` 约 `3.55 us`，得分率 ~`61%`），而 50 点总分仅 `32.61` → **45 个隐藏点（Tests 6–50，占 90% 权重）平均得分率仅 ~`29%`，比 Top 1 慢了整整 `3.4 倍`！**
- 在存在 `3.4x` 架构瓶颈时继续抠 `1%–2%` 的局部屏障，只会白烧每日 16 次宝贵额度。

### 教训 3：910B 真实指令吞吐表揭示了最致命误用——过早切入慢 32 倍的 `Sort32/MrgSort`
根据昇腾 910B（`NPU_ARCH_2201`）官方 Vector 指令理论吞吐表：
- `Add` / `Adds` / `Maxs` / `AddRelu` / **`BlockReduceSum`**：**`64` float elems/cycle**（`half`: `128`）
- `GatherMask`：**`32` float elems/cycle**（`half`: `64`）
- **`WholeReduceSum`**：**`64/7 ≈ 9.14` float elems/cycle**（比 `BlockReduceSum` **慢 7 倍**）
- **`Gather`**：**`5` float elems/cycle**（比 `Add` **慢 12.8 倍**）
- **`Sort32` / `MrgSort`**：**`2` float elems/cycle**（比 `Add/Maxs` **慢 32 倍！**）

**致命失误**：`v36.0` 在 `RowFast`（`size >= 1024`）把 `sortThresh` 设在 **`10U`**，`ProcessBatchChunk` 设在 **`12U / 24U`**——只要一行超过 10 个 target，就立刻放弃 64-wide `Adds+Maxs` 而跳入慢 32 倍的 `Sort32/MrgSort` + 慢 12.8 倍的 `Gather` 前缀和！而 CANN 官方 `ops-nn` 实现甚至完全不做排序。

### 教训 4：TilingKey 数量与代码膨胀直接触发 CANNJudge 编译/运行 TLE
- `v38.0` 新增 3 个 `MODE_12/13/14`（12 → 15 个 TilingKey），叠加 `v40` 的 `J2` 和 `v42` 的 `L1c` 大段 2x 展开后，尽管 `v42.0` 公开点 1–5 全部 PASS 且最快，仍在隐藏点或总评测时长上触发 **TLE**。
- **铁律**：严格控制 TilingKey 数量（`<= 12`），绝不为了离线仿真 `0.02 us` 的收益增加大段展开或冗余分支。

### 教训 5：UB 复用缓冲区边界必须靠全量对抗压测守门
- 在开发 `v46.0` 将 `VecSum1D` 升级为 `BlockReduceSum` 时，初版输出写到 `work[64..575]`，在 `RowFastMultiTile`（`C = 4097`）中覆盖了跨 tile 存活的 `swork[256..767]`（`targetScores`），**第一时间被 5,670 组对抗压测（`ADV FAIL: N=1 C=4097 K=32`）拦截**。
- **修正**：将 `VecSum1D` 严格收口在 `work[0..255]` 内（`full > 16` 采用 16-repeat `BlockReduceSum` 分块累加），彻底杜绝覆盖 `swork[256+]`，随后 `5,670/5,670 PASS` + `4/4 ASan RC=0`。

---

## 三、已落地的 `v46.0`（910B 硬件三连击）与后续破局路线

### 已打包待验：`v46.0`（基于 `v36.0` PB，12 TilingKey，仅改 2 个文件）
1. **`TPipe` 外提至 `__global__` 入口传 `TPipe*`**（`multilabel_margin_loss.cpp` + `multilabel_margin_loss.h`）：消除华为官方文档点名的 BiSheng 标量常量传播失效坑（官方实测 `aiv_scalar_time` 降 **17%**）。
2. **`VecSum1D` 改 `BlockReduceSum + WholeReduceSum`**（严格控制在 `work[0..255]` 内）：用 64-wide `BlockReduceSum` 取代慢 7 倍的双 `WholeReduceSum`（官方实测归约提速 **1.54x**）。
3. **抬高排序拐点逃离慢 32 倍 `Sort32/MrgSort`**：`RowFast` 从 `10U / 16U*sub` 抬至 `64U / 48U*sub`，`ProcessBatchChunk` 从 `12/24/28/48` 抬至 `48/72/64/96`。
4. 保留 `SmallTinyLoss::ExactRange` `otherReg[64] → otherReg[256]` 栈越界修复。

### 下一阶段冲刺 60–80+ 的三大架构手术（配合 910B3 实机剖面）
1. **精确 $O(C)$ 双边值域剪枝（Joachims KDD 2006 / `arXiv:1005.0928v2`）**：单趟向量求 $x_{\min}^T$ 和 $x_{\max}^{\bar{T}}$；若 $x_{\min}^T \ge x_{\max}^{\bar{T}} + 1$ 直接零耗时早退；否则用 32-wide `GatherMask` 剔除所有 $x_j \le x_{\min}^T - 1$ 与 $x_t \ge x_{\max}^{\bar{T}} + 1$ 的零贡献元素后再进入计算/排序。
2. **大 `C`（`C > 4096`）单次读 `labels` + `TQue` Ping-Pong 双缓冲（`BUFFER_NUM=2`）**：消除 `RowFastMultiTile` 每个 tile 重复从 GM 读整行 `labels` 的带宽浪费，并把 MTE2/Vector/MTE3 流水重叠，同时对 32B 对齐块用 `DataCopy` 替代 `DataCopyPad`。
3. **大 `N` 归约去 `SyncAll`（`SetAtomicAdd<float>`）+ 5,000 行大核瘦身**：`fp32 mean/sum` 探索 `SetAtomicAdd<float>` 去掉两道 `SyncAll` 与 Core 0 串行回读；精简非热点分支缓解 I-Cache 压力。
