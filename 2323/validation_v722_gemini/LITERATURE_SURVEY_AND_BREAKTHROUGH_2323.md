# ConfusionTransposeD (2323) 论文调研与 910B 架构破局总结

> **更新时间**：2026-12-18  
> **参考范式**：对齐 `2326/LESSONS_AND_BREAKTHROUGH_2326.md` 与 `2327/docs/LESSONS_LEARNED_AND_910B_ARCHITECTURE.md`  
> **目标平台**：华为昇腾 Atlas A2 / Ascend 910B（`dav_c220` / `NPU_ARCH_2201`，40 AIV，192 KB UB，HBM ~1.6 TB/s，CANN 9.1.0）  
> **当前最佳基线**：`V730_V727_G10A` — **50/50 PASS，`59.02` 分**（Rank 265，Tests 1–5：`4.87 / 3.98 / 4.29 / 4.47 / 4.33 µs`，均分 ~`77` 分；反推隐藏点 6–50 均分仅 ~`55` 分）  
> **说明**：本文档综合 2009–2026 年顶会/arXiv 张量转置与 Ascend NPU 优化文献、CANN 官方 `Ascend/agent-skills` 性能指南、`ops-nn`/`ops-math` 源码范式，以及 2323/2326/2327 三题跨题实战教训，定位 `59.02 → 80+` 的架构级破局路线；不改动 `2323/code/`。

---

## 一、三题横向诊断：为什么 2323 卡在 `59.02`（架构代差而非微调差距）

对照 2326（`V53` 10 发微调全部困在 `56.88 ± 1.5` 分）与 2327（`v36–v45` 8 发微调死锁在 `32.61 ± 0.4` 分）的共同规律，2323 的核心矛盾已经完全清晰：

1. **小测例已接近天花板，主失分区在隐藏大/中张量**：Tests 1–5 已达 ~`77` 分，但占 90% 权重的隐藏点 6–50 仅 ~`55` 分。
2. **Roofline 实测暴露 2.5×–4.5× 带宽代差**（基于 910B3 `roofline500.csv`，`>= 1 MB` 张量）：
   - **Path T（`CTD_GRID` 矩阵转置）**：中位 HBM 利用率仅 **`16.9%`（270 GB/s）**，`mat_512x512_dt0_off32` 甚至低至 **`9.8%`（13.40 µs）**，距 910B 优秀区间（`70%–83%`）存在 **4×+** 理论空间。
   - **Path R（连续/行搬运）**：中位 HBM 利用率仅 **`31.1%`（498 GB/s）**，距峰值（`75%–90%`）存在 **2.5×** 空间。
3. **非 Grid 微调的边际上限**：明日第 1–5 枪（`V731` Key 2 + `V732` Key 7 + `V734` Key 8 → `V735`）以及 Key 10 (`K10A`/`K10B`)、Key 4 (`K4A`) 预计可把分数稳步推进至 **`61–65` 分**；但要突破 **`75–85+` 分**，必须借助论文级方法在 910B3 实机上完成 **`CTD_GRID` 带宽重构 + 硬件原语升级 + 内存拓扑对齐**。

---

## 二、核心文献与 CANN 官方指南映射的 6 大破局方向

### 破局 1（P0，预计 +10 ~ +18 分）：解封 `CTD_GRID` + 用硬件 `TransDataTo5HD`（`vnchwconv`）替换 12.8× 慢速 `Gather` + 宽 `span` 合并写

- **文献与官方依据**：
  - **2327 实测 910B (`NPU_ARCH_2201`) 指令吞吐真相**：`Gather` 吞吐仅 **`5` float elems/cycle**（比 64-wide 向量指令慢 **12.8 倍**！）。
  - **CANN `ops-nn` Wiki（MatMul 性能分析）** 与 **Beyond Prefill-Decode Disaggregation (`arXiv:2607.25498v1`, 2026)**：昇腾 DaVinci 架构专为 16×16 矩阵转置提供硬件级 `vnchwconv` / `TransDataTo5HD` 单元，是消除通用 `Gather` 带宽墙的核心原语。
  - **cuTT (`arXiv:1705.01598`, Hynninen & Lyakh)** 与 **TTC / HPTT (`arXiv:1607.01249`, `arXiv:1704.04374`, Springer et al.)**：核心范式是**超维折叠（Super-Index Coalescing） + 块级片上暂存（Tiled/Packed Scratchpad）**，确保读 GM 与写 GM 均大段连续，把非连续跨步全部消化在片上 SRAM/UB 内。
  - **CuTe Layout Algebra (`arXiv:2603.02298`, 2026)**：通过广义张量折叠将高维 `perm` 规约为规范 2D/Batched-2D 块转置。
  - **Ascend/agent-skills `data-copy-prof.md`**：Atlas A2 单次 `DataCopy` 需达到 **`>= 16 KB`** 才能打满 UB↔HBM 带宽。
- **对照 `V730` 源码根因**：
  - `V730` 因隐藏点 RE 冻结了 `SelectGridHost` 并回退掉了 `HalfGrid`/`WordGrid`（5HD），导致 **FP16/BF16/FP32 大矩阵在 `CTD_GRID` 中被迫走 12.8× 慢速的 `Gather` LUT**！
  - 同时 `span <= 512` 导致 `mat_1024x1024_fp32` 发出 **16,384 段**碎片 MTE3 写（而 `G3A` 放宽至 `span <= 2048` 后可直降至 **64 段，降幅 256×**，单次写段突破 `>= 16 KB`）。
- **落地路径（等 910B3 到位后 P0 首攻）**：
  1. 用 `repro_grid_v728_910b3.py`（优先狙击 `I-3` 非 32B `srcBaseAddr` 与 `I-2/I-5` UB 边界）+ `build_v728_split_910b3.py` 抓取精确 ACL 错误码，彻底根治隐藏点 RE；
  2. 在 `mssanitizer` 4 模式清零前提下，重新解锁 **宽 `span`（`<= 2048`）+ `HalfGrid`/`WordGrid` 5HD**，把 Path T HBM 利用率从 `16.9%` 拉升至 **`55%–75%`**。

---

### 破局 2（P0，预计 +4 ~ +8 分）：512B GM 对齐 + 对角块重排（消除 HBM Partition Camping）+ UB Bank Conflict 规避

- **文献与官方依据**：
  - **Ruetsch & Micikevicius (NVIDIA Tech Report, 2009)《Optimizing Matrix Transpose in CUDA》**：经典证明当所有并行核按行主序同步读写 2 的幂次大矩阵（`512×512`、`1024×1024`、`4096×4096`）时，多个核的跨步列访问会同时撞击同一 HBM/DRAM 分区造成 **Partition Camping**；将二维 tile 坐标改为**对角重排（Diagonal Block Reordering：`bx' = (bx + by) % gridX`）**可彻底打散 HBM 通道拥塞。
  - **Colfax Research / CUTLASS CuTe Matrix Transpose (2024)** 与 **Retargetable Compilation via Unified Layout (`arXiv:2611.13741v1`, 2026)**：通过地址 **XOR Swizzle** 消除片上多 Bank SRAM/UB 的列读写 Bank Conflict。
  - **Ascend/agent-skills `data-copy-prof.md`**：实测 Atlas A2 上 **512B GM 地址对齐比 32B 对齐带宽高 `+30%`**。
- **对照 `V730` 源码根因**：
  - `V730` 在 `CTD_GRID` 中遇到 `yBias != 0`（如 `off32`）直接回退至 `RunCompactFallback`（性能腰斩 1.6×–2.0×）；
  - `V730` 的 `GridTranspose` 按线性 `j = id; j < g.jobs; j += blockCount` 派发作业，40 个 AIV 核在 `512×512`/`1024×1024` 上同步读/写相同列步长，极易在 HBM 通道与 L2 Cache 上形成冲突。
- **落地路径**：
  1. 在 910B3 根治 `CTD_GRID` RE 后，合入纯净 `G4B` + `G5A`（`noinline` 冷移位剥离，保持 `off0` 热路径 `.text <= 16 KB`），让 `off32` 全线恢复 512B 物理对齐写出；
  2. 在 `GridTranspose` 作业映射中做单变量 A/B：**对角块重排** `planeIdx' = (planeIdx + groupIdx) % g.planes`，零额外 UB、零指令膨胀，专治 2 次幂大矩阵 HBM/L2 拥塞。

---

### 破局 3（P1，预计 +2 ~ +5 分）：`TPipe` 外置至 `__global__` 入口 + 消除 `V↔S` 标量停顿（跨题复刻 2326 / 2327 已验证红利）

- **文献与官方依据**：
  - **Ascend/agent-skills `api-usage-prof.md`**：将 `TPipe` 定义在 Kernel 类内部会导致 BiSheng CCE 关闭类标量成员的常量折叠与寄存器提升；将 `TPipe pipe;` 外置到 `__global__ __aicore__` 并传 `TPipe*`，官方实测平均 **`aiv_scalar_time` 降低 `-17%`**（`281 → 236 µs`）。
  - **`CANN-AscendC-optimization-Cases` (`mhc_sinkhorn_optimization.md`)** 与 **CANN 8.5.0 Scalar Unit 文档**：910B3 实测 `PipeBarrier<PIPE_V>()` 仅 **`2.26 ns`**，真正拖垮小/中张量的是 `GetValue`/`SetValue`（`20–30 cycles/次` + `V↔S` 流水停顿）。
- **对照 `V730` 源码根因**：
  - `confusion_transpose_d.h` 的 `ConfusionTransposeD` 类（服务 Key 2 `CTD_COMPACT`、Key 7 `CTD_NLAST`、Key 1 `CTD_STRIDED`、`CTD_SPANS`）至今仍将 **`TPipe pipe_;` 放在类成员变量内部**！
  - Key 10（`ByteGather`，53 例 / `236.5 µs`，独占非 Grid Top 20 中 **9 席**）是所有小张量路径中唯一仍停留在 `TPipe` + `TQue` + 6 个 `TBuf` 的路径。
- **落地路径**：
  1. 将 `ConfusionTransposeD` 的 `TPipe pipe_;` 外提为 `__global__` 入口局部变量并传入 `TPipe* pipe_`（单变量 A/B，零 UB 变化、零 Grid 改动）；
  2. 在 910B3 上用 `bench_k10_910b3.py` 实测已构建好的 **`K10B`（零 `TPipe` `RawByteGather`）** 与 **`K10A`（`scratchWords 1024→2048`）**，收割 Key 10 普降 `1.5–2.5 µs` 的红利。

---

### 破局 4（P1，预计 +2 ~ +4 分）：910B 硬件校准的解析代价模型 + 紧凑 TilingKey 路由

- **文献与官方依据**：
  - **AdaptCore (`arXiv:2608.10803v1`, 2026)**：面向昇腾 NPU 动态形状的自适应框架，证明通过**离线解析代价模型 + 紧凑 TilingKey `O(1)` 在线分发**，在 80,000 动态形状上比官方 ACLNN 取得 **`1.85×`** 平均加速。
  - **cuTT (`arXiv:1705.01598`)** 与 **HPTT (`arXiv:1704.04374`)**：以硬件访存事务数 + 合并度 + 负载均衡的解析代价函数替代经验启发式，避免次优 tile 选型。
  - **KLineage (`arXiv:2605.28213v2`, 2026)**、**AgenticCANN (`arXiv:2607.26661v2`, 2026)** 与 **CANNBot-CAKE (`arXiv:2610.31034v1`, 2026)**：强调**条件化优化技能（Conditional Skills）**与**证据门控（Evidence-Gated Promotion）**——每个优化必须绑定精确的硬件生效区间，避免跨区反噬。
- **对照 `V730` 源码根因**：
  - `SelectGridHost` 当前的启发式评分公式 `waves * pack * (96*(1+min(n1,n2)) + span/2 + width/4 + area*run/128 + ...)` 未显式建模 **MTE3 写段数惩罚**、**`5HD` vs `Gather` 12.8× 算力差** 以及 **512B 对齐收益**，导致经常选中写段数高 64×–256× 的窄 `span`。
- **落地路径**：
  - 利用 910B3 `roofline500.csv` 实测数据拟合三阶段 Roofline 代价函数：
    $$T_{\text{est}} = \text{waves} \cdot \text{pack} \cdot \max\Big(T_{\text{MTE2}}(r_{\text{seg}}, r_{\text{bytes}}, \text{align}),\; T_{\text{VEC}}(\text{use5HD} ? c_{\text{5HD}} : 12.8\,c_{\text{G}}),\; T_{\text{MTE3}}(w_{\text{seg}}, w_{\text{bytes}}, \text{align})\Big)$$
  - 严格控制 TilingKey 总数不变（吸取 2327 `v38/v42` 15 Key 触发 TLE 的教训）。

---

### 破局 5（P1，预计 +1.5 ~ +3 分）：条件化 Ping-Pong 双缓冲（`loopCount >= 2` 才启用）与三级流水真重叠

- **文献与官方依据**：
  - **Ascend/agent-skills `pipeline-prof.md`** 与 **CANNBot-CAKE (`arXiv:2610.31034v1`)**：双缓冲（`BUFFER_NUM=2`）仅在 **`loopCount >= 2`** 时产生 MTE2/Vector/MTE3 流水重叠；若单核仅处理 1 个 tile（`loopCount == 1`），开启双缓冲会把可用 UB 砍半且徒增队列同步开销。
  - **Hierarchical Data Pipelining (`arXiv:2611.05751v1`, 2026)** 与 **NeuronMM (`Preprints 202511.1093`, 2025)**：强调 DMA 引擎预取与计算引擎的重叠度取决于精确的在途队列深度匹配。
- **对照 `V730` 源码根因**：
  - `V730` 的 `GridTranspose` 在 `g.depth == 2` 时使用了 `TQue<..., 1>` 单在途循环，虽然安全（无队列溢出），但**并未真正发起跨 tile 的 MTE2 预取重叠**；
  - 而在 `V716_H2`（57.57 PASS）中，真正的 `TQue<..., 2>` + `IssueGridRead(next)` 预取循环已在 `V79_ARCH1 → ARCH2` 实证带来 **`+1.10` 分**净收益。
- **落地路径**：
  - 待 910B3 解封 `CTD_GRID` 后，仅在 `waves > 1 || pack > 1` 且 UB `<= 160 KB` 时启用 `TQue<..., 2>` 真双在途预取；`waves == 1 && pack == 1` 时强制 `depth = 1` 把全部 UB 让给更大 `span`。

---

### 破局 6（P2，预计 +1 ~ +2 分）：小/中张量非 32B 碎写零额外 UB 紧缩 + 极端奇步长 Two-Pass 兜底

- **文献与官方依据**：
  - **Lyakh (TAL-SH, OSTI 1185465)** 与 **cuTT Packed Algorithm (`arXiv:1705.01598`)**：当输入输出最内维均非对齐小步长时，先在片上缓冲紧缩打包再一次大突发写出，可把 MTE3 事务数压缩 1–2 个数量级。
  - **Catanzaro et al. (PPoPP 2014)《A Decomposition for In-Place Matrix Transposition》**：对极端病态非 2 次幂/素数大维张量，将单趟极低带宽转置分解为两趟高带宽子转置（借助 workspace）可实现带宽倍增。
- **落地路径**：
  1. 明日第 4 枪用 **`V734`（Key 8 `G12A`）** 实测 41 例碎写 `3,897 → 41`（`-98.9%`）的线上得分；
  2. 910B3 上用 **`build_pack_k4_compact.py`（Key 4 `K4A`/`K4B`）** 实测复用死亡 `in` 缓冲的零额外 UB 紧缩收益；
  3. 仅当 910B3 `msprof` 发现隐藏大形状中存在单趟 HBM 利用率 `< 20%` 的极端奇步长（如素数大矩阵）时，再评估 workspace Two-Pass 方案。

---

## 三、已证伪死胡同与不可违背的硬件红线（跨 2323/2326/2327 统一铁律）

### 严禁重试的死胡同（DO NOT RETRY）
1. **无 910B3 ACL 日志前盲改 `SelectGridHost`/`GridTranspose`**：已 11/12 触发隐藏点 RE（`V728` 铁证）。
2. **`dualCopy_` 双写队列**：`BISECT_B` 实测 `-5.03` 分。
3. **堆叠未经 910B3 实测的离线微调**：`V726`（`-0.71`）、`V729`（`-1.52`），以及 2326 `V53` 与 2327 `v38–v45` 连续证实本地 Mock 无法预测 910B 微秒级收益。
4. **大标量 `SetValue`/`GetValue` 循环**：2323 `G11A`（`-7.5%`）、2326 `GetValue×41` 均证明 `V↔S` 气泡致命。
5. **切换 Triton-Ascend / FlagGems 或盲扩 TilingKey**：2326/2327 文献与实战均证明定制 AscendC 远优于通用 DSL，且过多 TilingKey 直接诱发 CANNJudge 编译/运行 TLE。
6. **在 `CTD_SMALL` / `CTD_GRID` 中误用裸 `DataCopy` 做 GM↔UB 搬运或 `kMaxTile > 64 KB`**：均已证实触发隐藏点 RE。

---

## 四、分阶段冲刺 `80+` 路线图

| 阶段 | 时间窗口 | 核心动作 | 预期分数 |
| :--- | :--- | :--- | :---: |
| **Phase 1：非 Grid 收割** | 明日（无实机窗口） | 按单变量漏斗交第 1–5 枪：`V731` (Key 2) → `V732` (Key 7) → `V733` 合包 → `V734` (Key 8 `G12A`) → `V735` 终极非 Grid 合包 | `59.02 → 61–64` |
| **Phase 2：910B3 实机排雷 + 非 Grid 二波** | 2 天后实机到位 Day 1 | ① `repro_grid_v728_910b3.py` + `build_v728_split_910b3.py` 抓 `V728` 精确 ACL 错误码；② `bench_k10_910b3.py` 验收 `K10A`/`K10B` + `K4A` + `ConfusionTransposeD` `TPipe` 外置 | `64 → 67–70` |
| **Phase 3：`CTD_GRID` 架构级解封** | 实机到位 Day 2–3 | 在 4 模式 `mssanitizer` 零异常前提下，按单变量依次上线：① 宽 `span <= 2048` + `HalfGrid/WordGrid` 5HD；② `G4B+G5A` 512B `off32` 移位写出；③ `TQue<..., 2>` 条件双缓冲 + 对角块重排（去 Partition Camping）+ Roofline 解析代价模型 | **`70 → 80–88+`** |

---

## 五、关键参考文献索引

1. **Hynninen, A.-P., & Lyakh, D. I.** (2017). *cuTT: A High-Performance Tensor Transpose Library for CUDA*. `arXiv:1705.01598`.
2. **Springer, P., Su, T., & Bientinesi, P.** (2017). *HPTT: A High-Performance Tensor Transposition C++ Library*. `arXiv:1704.04374`.
3. **Springer, P., Hammond, J. R., & Bientinesi, P.** (2016). *TTC: A Tensor Transposition Compiler for Multiple Architectures*. `arXiv:1607.01249`.
4. **Ruetsch, G., & Micikevicius, P.** (2009). *Optimizing Matrix Transpose in CUDA*. NVIDIA Technical Report.
5. **Catanzaro, B., Keller, A., & Garland, M.** (2014). *A Decomposition for In-Place Matrix Transposition*. ACM PPoPP 2014.
6. **Lyakh, D. I.** (2015). *An Efficient Tensor Transpose Algorithm for Multicore CPU, Intel Xeon Phi, and NVidia Tesla GPU*. OSTI 1185465 (TAL-SH).
7. **CuTe Layout Representation and Algebra** (2026). `arXiv:2603.02298`; **Colfax Research** (2024), *Tutorial: Matrix Transpose in CUTLASS*.
8. **Retargetable Compilation for Tensor Kernels via a Unified Layout** (2026). `arXiv:2611.13741v1`.
9. **AdaptCore** (2026). *Adaptive Matrix Multiplication for Dynamic Shapes on Ascend NPUs*. `arXiv:2608.10803v1`.
10. **CANNBot-CAKE** (2026). *Collaborative Agentic Kernel Evolution for Ascend NPU*. `arXiv:2610.31034v1`.
11. **AgenticCANN** (2026). *Automated Ascend C Operator Generation*. `arXiv:2607.26661v2`.
12. **KLineage** (2026). *Recovering the Missing When of Kernel Optimization*. `arXiv:2605.28213v2`.
13. **Beyond Prefill-Decode Disaggregation** (2026). `arXiv:2607.25498v1` (Ascend 910B `TransDataTo5HD` characterization).
14. **Hierarchical Data Pipelining for LLM Training** (2026). `arXiv:2611.05751v1`; **NeuronMM** (2025), `Preprints 202511.1093`.
15. **Huawei Ascend Official Docs**: `Ascend/agent-skills` (`api-usage-prof.md`, `data-copy-prof.md`, `memory-prof.md`, `pipeline-prof.md`), `cann/ops-nn` Wiki, `cann/ops-math` (`conversion/confusion_transpose_d`), `HyosungSink/CANN-AscendC-optimization-Cases`.
