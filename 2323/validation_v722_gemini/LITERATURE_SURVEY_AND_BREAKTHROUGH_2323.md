# ConfusionTransposeD (2323) 千篇论文深度调研与 910B 架构破局全景指南（v2.0）

> **更新时间**：2026-12-18  
> **调研规模**：OpenAlex 多轨系统检索 **2,929** 篇原始文献 → 去重与 CS/HPC/NPU 领域清洗后保留 **1,854** 篇高相关论文（2024–2026 前沿论文 **810** 篇，昇腾/DaVinci/CANN 专题 **174** 篇，标题直指 Transpose/Permutation/Swizzle/Layout **155** 篇），完整索引见同目录 [`LITERATURE_TOP100_INDEX_2323.md`](./LITERATURE_TOP100_INDEX_2323.md)（全量 1,854 篇 CSV 随本轮对话附件归档）  
> **跨题对齐**：深度整合 `2326/LESSONS_AND_BREAKTHROUGH_2326.md`（LayerNormV3 `56.88` 复盘）与 `2327/docs/LESSONS_LEARNED_AND_910B_ARCHITECTURE.md`（MultilabelMarginLoss `32.61` 复盘与 910B 指令吞吐表）  
> **目标平台**：华为昇腾 Atlas A2 / Ascend 910B（`dav_c220` / `NPU_ARCH_2201`，40 AIV，192 KB UB，HBM ~1.6 TB/s，CANN 9.1.0 `aarch64-linux`）  
> **当前最佳基线**：`V730_V727_G10A` — **50/50 PASS，`59.02` 分**（Rank 265，Tests 1–5：`4.87 / 3.98 / 4.29 / 4.47 / 4.33 µs` ~`77` 分；隐藏点 6–50 反推均分仅 ~`55` 分）  
> **隔离红线**：本文档与语料索引仅存放于 `2323/validation_v722_gemini/`，**不改动 `2323/code/`、`2326/` 或 `2327/`**。

---

## 一、千篇文献语料全景统计（10 轨正交检索）

本次调研覆盖从传统 HPC/CUDA 张量转置经典文献（2000–2023）到 2024–2026 昇腾 910B NPU / Tile 级编译 / 形式化同步验证 / 布局代数前沿论文：

- **年份分布**：`2024–2026`：**810** 篇（43.7%） | `2020–2023`：**434** 篇（23.4%） | `2015–2019`：**311** 篇（16.8%） | `<=2014`：**299** 篇（16.1%）

| 轨道编号 | 研究主题 | 收录篇数 | 代表性前沿/经典文献 |
| :--- | :--- | :---: | :--- |
| `T01_Tensor_Transpose_Algorithms` | 高维张量转置与置换分解算法 | **186** | HPTT, cuTT, TTC, GenTT, ITTPD, EITHOT, Catanzaro |
| `T02_Bank_Conflict_Swizzling_Layout` | 片上 Bank Conflict 消解与 Swizzle 布局 | **197** | TileLens, Unified Layout, Padding-Free Transpose, Partition Camping |
| `T03_Ascend_NPU_DaVinci_CANN` | 华为昇腾 910B / DaVinci / CANN 算子优化 | **191** | AscSpMM, Ascend-SpMM, HGEMM, AdaptCore, AccelSync, NeutronAscend |
| `T04_Hardware_SIMD_Shuffle_Gather` | 硬件转置原语、SIMD Shuffle 与 Gather/Scatter | **197** | Swizzle Inventor, Spatter, TensorRV, Multibyte Gather/Scatter |
| `T05_DMA_Pipelining_DoubleBuffer_HBM` | DMA 双缓冲、软件流水与 HBM 带宽墙突破 | **200** | MLIR Latency Hiding, Hierarchical Pipelining, Tawa, T-CCL |
| `T06_Layout_Algebra_Polyhedral_Coalescing` | 布局代数、多面体编译与超维索引合并 | **184** | CuTe Layout Algebra, Hexcute, LEGO, Integer Set Relations |
| `T07_Dynamic_Shape_Tiling_CostModel` | 动态形状 Tiling、解析代价模型与自动调优 | **165** | TileSight, PALM, AKG Kernel Agent, Analytical Cache Model |
| `T08_Irregular_Unaligned_Compaction_TwoPass` | 非对齐访存、字节级紧缩与两趟分解 | **187** | PACO, Hardware Accel Survey, MLIR Linalg, SConv |
| `T09_Cache_Topology_Morton_Scheduling` | L2/HBM 拓扑感知调度、Morton/Z-Order 与分核 | **192** | HBM-FPGA Transpose, TileLoom, Fleet, Multi-Chiplet Locality |
| `T10_Compiler_ScalarVector_ICache_Agentic` | 编译器标量/向量解耦、I-Cache 与 Agentic 内核演化 | **155** | PolyBlocks, CANNBot-CAKE, AgenticCANN, KLineage, MLIR-AIR |

---

## 二、三题跨题统一诊断：为什么 2323 卡在 `59.02`（架构代差而非微调差距）

综合 2326（`V53` 10 发单变量微调死锁在 `56.88 ± 1.5` 分）、2327（`v38–v45` 8 发微调死锁在 `32.61 ± 0.4` 分）与 2323（`V730` `59.02` 分）三题真机规律，核心矛盾完全一致：

1. **小测例已近天花板，失分 90% 集中在隐藏中大张量**：Tests 1–5 均分已达 ~`77` 分，但占 90% 权重的隐藏点 6–50 均分仅 ~`55` 分。
2. **910B3 Roofline 实测暴露 2.5×–4.5× 带宽代差**（`roofline500.csv`，`>= 1 MB`）：
   - **Path T（`CTD_GRID` 矩阵转置）**：中位 HBM 利用率仅 **`16.9%`（270 GB/s）**，`mat_512x512_dt0_off32` 低至 **`9.8%`（13.40 µs）**，距 910B 优秀区间（`70%–83%`）有 **4×+** 空间。
   - **Path R（连续/行搬运）**：中位 HBM 利用率仅 **`31.1%`（498 GB/s）**，距峰值（`75%–90%`）有 **2.5×** 空间。
3. **2327 实测揭示的 910B (`NPU_ARCH_2201`) 硬件吞吐真相直接宣判 `Gather` 死刑**：
   - `Add / Adds / Maxs / BlockReduceSum`：`64` float elems/cycle（`half`: `128`）
   - `GatherMask`：`32` float elems/cycle
   - **`Gather`**：仅 **`5` float elems/cycle**（比 64-wide 向量指令 **慢 12.8 倍**！）
   - `V730` 因隐藏点 RE 冻结了 `SelectGridHost` 并回退掉了 `HalfGrid`/`WordGrid`（硬件 `TransDataTo5HD` / `vnchwconv`），导致 FP16/BF16/FP32 大矩阵在 `CTD_GRID` 中被迫走 12.8× 慢速 `Gather` LUT + `span <= 512` 碎片写！
4. **本地 CPU Mock 严重失真 + 隐藏点同步/越界漏洞逃逸测试**：2326/2327/2323 均已证明本地仿真无法模拟 910B 指令吞吐、MTE2/V/MTE3 跨单元数据竞争与 I-Cache 抖动，必须以 **910B3 真机剖面 + 静态同步验证 + 严格单变量漏斗** 取代盲目微调。

---

## 三、千篇论文提炼的 8 大架构级破局方法（直击 2323 `59.02 → 85+`）

> 以下 8 大破局在原 15 篇初版调研基础上，结合本次 1,854 篇语料新增的 **GenTT (2025)**、**EITHOT/ITTPD (2025)**、**AccelSync (2026)**、**AscSpMM / Ascend-SpMM (2026)**、**Ascend HGEMM (2026)**、**TileSight (2026)**、**TileLens (2026)**、**HBM-FPGA Transpose (2025)**、**Hexcute/LEGO (2026)** 与 **PACO (SPAA 2026)** 全面升级。

### 破局 1（P0 排雷前置，解锁 +10 ~ +18 分大蛋糕的前提）：`AccelSync` 静态跨单元同步覆盖审计 + 910B3 根治 `V728` Grid RE

- **新增核心文献依据**：
  - **AccelSync (`arXiv:2605.07881`, 2026)** [*Verifying Synchronization Coverage in Accelerator Pipeline Programs*](https://doi.org/10.48550/arxiv.2605.07881)：针对 DMA / Vector / Matrix / Scalar 并发共享片上缓冲（UB）的 AI 加速器流水程序，形式化证明：**缺失或错位的跨单元 `SetFlag/WaitFlag` 屏障会引发硬件可见数据竞争，且同时逃逸 CPU 仿真、Golden 精度测试、甚至华为运行时 `msSanitizer`！** AccelSync 在 688 个非等价变异体上实现 **100% 检出**，检出 `msSanitizer` 漏报的竞争缺陷，且单核校验成本低 **400×**。
- **对照 `2323` 痛点**：
  - 凡触碰 `SelectGridHost` / `GridTranspose` 的提交 11/12 触发 CANNJudge 隐藏点 RE（`V728` 仅改 6 行 `SelectGridHost`、0 行 Kernel 改动即 RE），但在本地 `replay500` 与 `18,632` 全量回归中 100% 通过！
  - 当前已锁定 4 大根因疑点：`I-3`（`width 128→256` 令 `run ∈ {6,12,20,28}` 第 2 轮产生非 32B `srcBaseAddr`）、`I-2/I-5`（`budget=160 KB` 在 `slots==2` 或 `16–48 KB` 小矩阵触发 UB 越界/误入 `depth=2`）、`I-4`（`ByteGrid` 尾行跨度放大）、`I-1`（`multiTile` 触发 `depth=2`）。
- **落地动作**：
  1. 910B3 到位 Day 1 首跑 `repro_grid_v728_910b3.py` + `build_v728_split_910b3.py`（拆成 `ONLY_160KB` / `ONLY_W256` / `ONLY_MULTITILE`），抓精确 ACL `plog` 错误码；
  2. 引入 **`AccelSync` 式静态 Happens-Before 同步审计脚本**：对 `GridTranspose` 与所有 `Raw*` 路径中每一对跨单元写-读缓冲复用（`MTE2→V`、`V→MTE3`、`MTE3→MTE2`、`V→S`、`S→V`）静态校验是否存在必达同步边，彻底终结“本地 100% PASS、线上隐藏点 RE/WA”的盲飞循环。

---

### 破局 2（P0，预计 +10 ~ +18 分）：硬件 `TransDataTo5HD`（`vnchwconv`）+ `GenTT` 零拷贝维度分解 + `EITHOT/ITTPD` 置换分解 + 宽 `span <= 2048`

- **新增核心文献依据**：
  - **GenTT (`arXiv:2506.03686`, 2025)** [*Generate Vectorized Codes for General Tensor Permutation*](https://doi.org/10.48550/arxiv.2506.03686)：提出对可因子化/2 次幂维度进行 **$O(1)$ 零拷贝维度分解（Dimension Decomposition）**——将高维张量等价重塑为更细粒度的子维度，再将任意一般置换分解为 **高层块置换（保证 MTE2 读与 MTE3 写均大段连续）+ 低层块内 SIMD/硬件 Shuffle**，并通过虚拟化自混洗（self-shuffle）消除空操作。
  - **EITHOT (`ACM TOPC 2025`)** [*Efficient In-place Transposition of High Order Tensors on GPUs*](https://doi.org/10.1145/3711871) & **ITTPD (`ACM HPC Asia 2025`)** [*In-place Tensor Transposition with Permutation Decomposition on GPUs*](https://doi.org/10.1145/3712031.3712033)：提出**置换分解（Permutation Decomposition）**，将复杂高阶 $N$-D 转置因式分解为极少数低阶硬件友好 2D/3D 转置序列。
  - **cuTT (`arXiv:1705.01598`)** & **HPTT (`ACM ARRAY 2017`)** & **CuTe Layout Algebra (`arXiv:2603.02298`, 2026)** & **Beyond Prefill-Decode (`arXiv:2607.25498`, 2026)**：超维折叠（Super-Index Coalescing）+ 16×16 硬件 `vnchwconv` / `TransDataTo5HD` 替代慢 12.8× 的通用 `Gather`。
  - **Ascend `data-copy-prof.md`**：Atlas A2 单次 `DataCopy` 需达到 **`>= 16 KB`** 才能打满 UB↔HBM 带宽。
- **对照 `2323` 源码根因与新破局点**：
  - `ConfusionTransposeD` 本质是 **Reshape + Transpose 融合算子**，天然契合 `GenTT` 零拷贝维度分解！对任意 `perm` 后输出最内维与输入最内维不同但均含 16/8 因子（如 `32×64`、`16×N`、高维 `B×H×S×D`）的形状，不必退回 `Gather` LUT，直接折叠/分解为 `16×16` `HalfGrid`/`WordGrid` 5HD 块转置！
  - 同时解封 `span <= 2048`（使 `mat_1024x1024_fp32` 写段数从 **16,384 段直降至 64 段，降幅 256×**，单次 MTE3 突发突破 `>= 16 KB`），预期将 Path T HBM 利用率从 `16.9%` 拉升至 **`55%–75%`**。

---

### 破局 3（P0，预计 +4 ~ +8 分）：消除 HBM Partition Camping 与读放大——对角块重排 + `ShuffleK` 核间打散 + 512B 对齐 + UB XOR Swizzle

- **新增核心文献依据**：
  - **Ascend HGEMM (`Computers 2026`, `doi:10.3390/computers15010039`)** [*Efficient Low-Precision GEMM on Ascend NPU*](https://doi.org/10.3390/computers15010039)：在昇腾 NPU 上实证提出 **`ShuffleK`**（核间访存起始块错位打散，消除多 AI Core 对共享/全局内存的串行冲突）与 **`SplitK`**（提升小矩阵 AI Core 占用率），综合取得 `3.56×` 加速。
  - **TileLens (`arXiv:2607.04031`, 2026)** [*Efficiently Using Large-Granularity Memory Systems with Transparent Two-Dimensional Memory Layout*](https://doi.org/10.48550/arxiv.2607.04031)：首次系统剖析**读/写放大（Read Amplification）**——当 tile 访存粒度小于内存突发粒度时，带宽浪费可达 **64×–128×** 且引发尾核拖尾（straggler stalls）；证明 2D 块对齐 + 块内位级置换（bit permutation）可消除放大。
  - **HBM-Enabled FPGA Matrix Transposition (`IEEE FCCM 2025`, `doi:10.1109/fccm62733.2025.00038`)**：证明 HBM 在大跨步转置下的核心杀手是跨通道 Row-Buffer Miss 与短突发，必须保证每次 HBM 读写维持长连续突发并跨通道均匀分散。
  - **Ruetsch & Micikevicius (2009)**（对角块重排 `bx' = (bx + by) % gridX` 消除 2 次幂矩阵 Partition Camping）+ **Swizzle Inventor (`ASPLOS 2019`, `doi:10.1145/3297858.3304059`)** + **Padding-Free Bank Conflict Resolution (`2014`)** + **Ascend `data-copy-prof.md`**（**512B GM 对齐比 32B 高 +30% 带宽**）。
- **落地动作**：
  1. 在 `CTD_GRID` 解封后，合入纯净 **`G4B + G5A`**（`noinline` 冷移位剥离，保持 `off0` 热路径 `.text <= 16 KB`），让 `off32` 等非对齐偏移全线恢复 512B 物理对齐写出（直击 `mat_512x512_dt0_off32` 仅 9.8% 利用率顽疾）；
  2. 在 `GridTranspose` 作业派发中单变量验证 **`ShuffleK` / 对角块重排**：`planeIdx' = (planeIdx + groupIdx) % g.planes`（或按 `blockIdx` 质数步长错位起始 tile），零额外 UB、零指令膨胀，打散 40 AIV 核在 `512×512`/`1024×1024`/`4096×4096` 上的 HBM 通道与 L2 冲突。

---

### 破局 4（P1，预计 +2 ~ +5 分）：`TPipe` 外置 + 消除单线程标量发射瓶颈（`V↔S` 解耦）+ 零 `TPipe` `RawByteGather`（Key 10）

- **新增核心文献依据**：
  - **Ascend-SpMM (`arXiv:2611.01936`, 2026)** [*Accelerating Sparse Matrix-Dense Matrix Multiplication on Ascend NPUs*](https://doi.org/10.48550/arxiv.2611.01936)：明确指出昇腾 NPU **物理分离的 Cube/Vector 架构与单线程标量指令发射（Single-Threaded Scalar Instruction Dispatch）** 是不规则算子最大的隐藏瓶颈。
  - **Ascend `api-usage-prof.md`**：将 `TPipe` 作为 Kernel 类成员会关闭 BiSheng CCE 标量常量折叠；外置到 `__global__ __aicore__` 并传 `TPipe*`，官方实测平均 **`aiv_scalar_time` 降 `-17%`**（`281 → 236 µs`）。
  - **2326 / 2327 跨题铁证**：2326（`GetValue×41`）与 2327（`v46.0` 外置 `TPipe`）及 `mhc_sinkhorn`（`PipeBarrier<PIPE_V>` 仅 `2.26 ns`，而 `GetValue`/`SetValue` 耗 `20–30 cycles` + `V↔S` 流水气泡）共同印证消除标量回读与 `TPipe` 内置的高确定性收益。
- **落地动作**：
  1. 单变量将 `confusion_transpose_d.h` 中 `ConfusionTransposeD` 类的 **`TPipe pipe_;`** 外置到 `__global__` 入口并传 `TPipe*`（惠及 Key 1/2/7 等所有主力路径，零 UB 变化、零 Grid 风险）；
  2. 910B3 上用 `bench_k10_910b3.py` 实测已预构建的 **`K10B`（零 `TPipe` `RawByteGather`）** 与 **`K10A`（`scratchWords 1024→2048`）**，消灭全代码库最后一个停留在 `TPipe + TQue + 6 TBuf` 的小张量路径（Key 10 独占非 Grid Top 20 中 9 席，理论普降 `1.5–2.5 µs`）。

---

### 破局 5（P1，预计 +2 ~ +4 分）：`TileSight` 序幕/稳态/尾声解析代价模型 + `AdaptCore` 紧凑 TilingKey 路由

- **新增核心文献依据**：
  - **TileSight (`arXiv:2607.22432`, July 2026)** [*A First-Principles Tile-Centric Analytical GPU Performance Model from Cores to Clusters*](https://doi.org/10.48550/arxiv.2607.22432)：证明简单 Roofline 模型只看单一瓶颈，严重忽略了 **Prologue（序幕）+ Steady-State Overlap（稳态重叠）+ Epilogue（尾声）** 与 Tile 重用距离缓存行为！TileSight 以白盒解析方式对每个 tile 的流水线资源向量（DMA/Compute/Write）建 DAG，在融合内核上实现 `13.5%–16.2% wMAPE`，直接选出媲美专家库的最优 tile。
  - **AdaptCore (`arXiv:2608.10803`, 2026)**：面向昇腾 NPU 动态形状，离线解析代价模型 + 紧凑 TilingKey `O(1)` 在线分发，80,000 动态形状比官方 ACLNN 提速 **`1.85×`**。
  - **Hexcute (`CGO 2026`, `doi:10.1109/cgo68049.2026.11395194`)** & **LEGO (`CGO 2026`, `doi:10.1109/cgo68049.2026.11394846`)** & **KLineage (`arXiv:2605.28213`, 2026)**：用布局表达式与条件化优化技能绑定生效区间。
- **对照 `2323` 落地公式**：
  - 将 `SelectGridHost` 的盲目启发式替换为 910B3 `roofline500.csv` 拟合的 **三阶段 Prologue / Steady-State / Epilogue 解析模型**：
    $$T_{\text{est}} = T_{\text{pro}}(\text{MTE2}_1) + (N_{\text{tiles}}-1)\cdot \max\!\Big(T_{\text{MTE2}}(r_{\text{seg}}, r_{\text{bytes}}, \text{align}_{512}),\; T_{\text{VEC}}(\text{5HD} ? c_{\text{5HD}} : 12.8\,c_{\text{G}}),\; T_{\text{MTE3}}(w_{\text{seg}}, w_{\text{bytes}}, \text{align}_{512})\Big) + T_{\text{epi}}(\text{VEC}_N + \text{MTE3}_N)$$
  - 当 $N_{\text{tiles}} = 1$（`waves == 1 && pack == 1`）时，模型自动揭示序幕+尾声主导（无稳态重叠），强制关闭双缓冲把 100% UB 让给更大 `span`；严格维持现有 TilingKey 总数不膨胀（吸取 2327 15-Key 触发 TLE 教训）。

---

### 破局 6（P1，预计 +1.5 ~ +3 分）：`AscSpMM` 式条件化双缓冲 + 早期缓冲释放（Early Buffer Release）+ 真三段流水重叠

- **新增核心文献依据**：
  - **AscSpMM (`arXiv:2611.11823`, Nov 2026，实测平台即 Ascend 910B3！)** [*Efficient SpMM on Ascend NPUs via Pipelined Vector-Cube Collaboration*](https://doi.org/10.48550/arxiv.2611.11823)：在 910B3 上通过 **双槽环形缓冲（Double-Slot Ring Buffer）+ 依赖感知同步 + 早期缓冲释放（Early Buffer Release）+ 运行时自适应 Tiling**，相对稠密 GEMM 实现 **`2.36×`**、相对 NeutronSparse 实现 **`19.92×`** 几何平均加速！
  - **Analyzing Latency Hiding in MLIR AI Kernel Compiler (`arXiv:2602.20204`, 2026)** & **Tawa (`CGO 2026`, `doi:10.1109/cgo68049.2026.11394849`)** & **Hierarchical Data Pipelining (`arXiv:2611.05751`, 2026)** & **Ascend `pipeline-prof.md`**：仅在 `loopCount >= 2` 时启用双缓冲；单 tile 启用双缓冲反会腰斩 UB 且增加同步开销。
- **落地动作**：
  - 待 910B3 解封 `CTD_GRID` 后，仅当 `waves > 1 || pack > 1` 且 UB `<= 160 KB` 时开启 **`TQue<..., 2>` 真双在途预取**（复用 `V79_ARCH1→ARCH2` 已证 `+1.10` 分的预取架构，并严格同步把模板深度设为 `2`）；
  - 引入 **Early Buffer Release**：`TransDataTo5HD` / `Gather` 一旦消费完输入 slot 立刻 `FreeTensor(in)` 释放给下一轮 MTE2 预取，无需等待 MTE3 写回完成。

---

### 破局 7（P2，预计 +1 ~ +3 分）：零额外 UB 碎写紧缩 + 字节/子字打包 + 极端奇步长 `PACO`/两趟分解兜底

- **新增核心文献依据**：
  - **PACO (`ACM SPAA 2026`, `doi:10.1145/3816782.3819210`)**：将多次跨步重排融合为单次全局高效置换（Three-Stage Local-Exchange-Local），最小化全局 I/O 往返。
  - **Vectorization for Accelerated Gather/Scatter and Multibyte Data Formats (`2016`)** & **Lyakh TAL-SH (`OSTI 1185465`)** & **Catanzaro (`PPoPP 2014`)** & **HPCA Cache-Efficient Matrix Transposition (`doi:10.1109/hpca.2000.824350`)**：当输入输出最内维均非 32B 对齐小步长时，片上紧缩打包后整段写出可压缩 MTE3 事务 1–2 个数量级；对极端素数/奇步长大矩阵，两趟高带宽子转置（借助 workspace）可突破单趟低效天花板。
- **落地动作**：
  1. 明日第 4 枪实测 **`V734`（Key 8 `G12A`）**（41 例碎写 `3,897 → 41`，`-98.9%`）；
  2. 910B3 实测 **`K4A`（Key 4 `RawSmallGather` 复用死亡 `in` 缓冲零额外 UB 紧缩）**；
  3. 仅当 910B3 `msprof` 发现隐藏点存在单趟利用率 `< 20%` 的极端素数大维时，再引入 workspace Two-Pass 兜底。

---

### 破局 8（P2，跨题核间负载均衡与 I-Cache 瘦身）：小/中张量核数释放 + 冷路径 `noinline` 剥离 + 严控 TilingKey

- **新增核心文献依据**：
  - **2326 `LOW_CORES` 路由盲区审计**（128 KB 中等形状被误压至 2–4 核）+ **Ascend HGEMM `SplitK` (`Computers 2026`)** + **NeutronAscend (`ACM TACO 2025`, `doi:10.1145/3762662`)** + **MiniMax-H3 on Ascend NPUs (`arXiv:2612.09934`, 2026)** + **2327 `v42` 15-Key TLE 教训**。
- **落地动作**：
  - 对 2323 的 `op_host` 做一次 **756-shape 网格路由审计**（复刻 2326 成功经验），排查是否存在 `64 KB – 512 KB` 中等张量核数分配不足（`blockDim` 过小）的盲区；
  - 所有冷路径（非对齐移位、异常尾块）一律 `__attribute__((noinline))` 剥离，确保 `off0` 热路径 `.text <= 16 KB` 驻留 I-Cache；绝不新增冗余 TilingKey。

---

## 四、跨三题统一红线与严禁重试清单（DO NOT RETRY）

1. **无 910B3 ACL 日志与静态同步审计前，严禁盲改 `SelectGridHost` / `GridTranspose`**（11/12 RE 铁证）。
2. **严禁启用 `dualCopy_`**（`BISECT_B` 实测 `-5.03` 分）；Key 7 写合并必须复用既有 `copy_` 队列（`V732`）。
3. **严禁堆叠未经 910B3 实测的离线微调**（2323 `V726`/`V729`、2326 `V53`、2327 `v38–v45` 三题全线证伪本地 Mock 指南针）。
4. **严禁大标量 `SetValue`/`GetValue` 循环**（2323 `G11A` `-7.5%`，2326 `GetValue×41` 气泡）。
5. **严禁盲扩 TilingKey 或切换 Triton-Ascend / FlagGems**（2327 15-Key 触发 TLE；2326/2327 证实定制 AscendC 显著优于通用 DSL）。
6. **严禁在 `CTD_SMALL`/`CTD_GRID` 中误用裸 `DataCopy` 或令 `kMaxTile > 64 KB`**（均已证触发隐藏点 RE）。

---

## 五、分阶段冲刺 `80–88+` 行动路线图

| 阶段 | 时间窗口 | 核心动作与对应破局 | 预期分数 |
| :--- | :--- | :--- | :---: |
| **Phase 1：非 Grid 单变量漏斗** | 明日（无实机窗口） | 第 1–5 枪依次交付：`V731` (Key 2 `G7A`) → `V732` (Key 7 纯净 `G5B`) → `V733` 合包 → `V734` (Key 8 `G12A`, 破局 7) → `V735` 合包；同步做 `op_host` 756-shape 核数审计（破局 8） | `59.02 → 61–64` |
| **Phase 2：910B3 排雷 + 标量/Key10 红利** | 910B3 到位 Day 1 | ① `repro_grid_v728_910b3.py` + `build_v728_split_910b3.py` 抓精确 ACL 错误码 + `AccelSync` 静态同步审计（破局 1）；② `bench_k10_910b3.py` 验收 `K10A`/`K10B` + `K4A` + `ConfusionTransposeD` `TPipe` 外置（破局 4） | `64 → 68–72` |
| **Phase 3：`CTD_GRID` 架构级全面解封** | 910B3 到位 Day 2–3 | 4 模式 `mssanitizer` + 静态同步审计零异常前提下，单变量依次上线：① 宽 `span <= 2048` + `HalfGrid/WordGrid` 5HD + `GenTT` 维度分解（破局 2）；② `G4B+G5A` 512B 对齐写出 + `ShuffleK`/对角块重排去 Partition Camping（破局 3）；③ `TileSight` 三阶段解析代价模型（破局 5）+ `AscSpMM` 条件 `TQue<...,2>` 双缓冲与早期缓冲释放（破局 6） | **`72 → 82–88+`** |

---

## 六、10 轨精选核心参考文献（Top 30 精选，全量 1,854 篇见 CSV）

> 完整 **1,854** 篇论文（含 Track、年份、引用数、相关性分、作者、会议/期刊、DOI/URL）已归档于同目录 [`LITERATURE_TOP100_INDEX_2323.md`](./LITERATURE_TOP100_INDEX_2323.md)（全量 1,854 篇 CSV 随本轮对话附件归档）。

| 轨道 | 年份 | 引用 | 论文标题与链接 | 发表场所 |
| :---: | :---: | :---: | :--- | :--- |
| `T01` | 2026 | 0 | [Scheduling Data to Compute: Hierarchical Data Pipelining for LLM Training on AMD GPUs](https://doi.org/10.48550/arxiv.2611.05751) | arXiv |
| `T01` | 2017 | 67 | [HPTT: a high-performance tensor transposition C++ library](https://doi.org/10.1145/3091966.3091968) | ACM SIGPLAN International Workshop on Libraries, Languages and Compilers for Array Programming (ARRAY) |
| `T01` | 2026 | 0 | [Tensor Program Compilation for Deep Learning on Modern GPUs](https://hdl.handle.net/1807/153811) | TSpace (University of Toronto) |
| `T02` | 2026 | 0 | [Accelerating Tiled Programs with Lazy Hardware (De)compression](https://doi.org/10.48550/arxiv.2612.18027) | arXiv |
| `T02` | 2026 | 6 | [TileLens: Efficiently Using Large-Granularity Memory Systems with Transparent Two-Dimensional Memory Layout](https://doi.org/10.48550/arxiv.2607.04031) | arXiv |
| `T02` | 2026 | 1 | [Retargetable Compilation for Tensor Kernels via a Unified Layout Abstraction](https://doi.org/10.48550/arxiv.2611.13741) | arXiv |
| `T03` | 2026 | 2 | [AscSpMM: Efficient SpMM on Ascend NPUs via Pipelined Vector-Cube Collaboration](https://doi.org/10.48550/arxiv.2611.11823) | arXiv |
| `T03` | 2026 | 2 | [Efficient Low-Precision GEMM on Ascend NPU: HGEMM’s Synergy of Pipeline Scheduling, Tiling, and Memory Optimization](https://doi.org/10.3390/computers15010039) | Computers |
| `T03` | 2026 | 1 | [Multi-Scale Dequant: Eliminating Dequantization Bottleneck via Activation Decomposition for Efficient LLM Inference](https://doi.org/10.48550/arxiv.2605.13915) | arXiv |
| `T04` | 2026 | 0 | [Optimizing self-attention mechanisms on RISC-V vector processors: software acceleration and architectural analysis](https://hdl.handle.net/2117/462949) | UPCommons institutional repository (Universitat Politècnica de Catalunya) |
| `T04` | 2016 | 2 | [Vectorization for accelerated gather/scatter and multibyte data formats](http://hdl.handle.net/2262/82891) | Trinity's Access to Research Output (TARA) (Trinity College Dublin) |
| `T04` | 2019 | 10 | [Multi-dimensional Vectorization in LLVM](https://doi.org/10.1145/3303117.3306172) | Workshop on Programming Models for SIMD/Vector Processing (WPMVP) |
| `T05` | 2026 | 0 | [Analyzing Latency Hiding and Parallelism in an MLIR-based AI Kernel Compiler](https://doi.org/10.48550/arxiv.2602.20204) | arXiv |
| `T05` | 2026 | 0 | [SPM-Arrow: A Memory-Hierarchy Optimized RISC-V Vector Accelerator for Energy-Efficient Machine Learning](https://doi.org/10.1109/iatmsi68868.2026.11466272) | IEEE International Conference on Interdisciplinary Approaches in Technology and Management for Social Innovation (IATMSI) |
| `T05` | 2026 | 0 | [T-CCL: Resource Efficient and Performant Collective Communication using Tensor Memory Accelerator](https://doi.org/10.48550/arxiv.2610.07098) | arXiv |
| `T06` | 2019 | 0 | [Polyhedral Compilation for Domain Specific Languages](https://inria.hal.science/tel-02385670) | HAL |
| `T06` | 2025 | 1 | [Hexcute: A Tile-based Programming Language with Automatic Layout and Task-Mapping Synthesis](https://hdl.handle.net/1807/150187) | TSpace (University of Toronto) |
| `T06` | 2009 | 0 | [Data layout optimization techniques for modern and emerging architectures](http://rave.ohiolink.edu/etdc/view?acc_num=osu1228324157) | Preprint/Unknown |
| `T07` | 2026 | 6 | [TileSight: A First-Principles Tile-Centric Analytical GPU Performance Model from Cores to Clusters](https://doi.org/10.48550/arxiv.2607.22432) | arXiv |
| `T07` | 2025 | 21 | [Dataflow & Tiling Strategies in Edge-AI FPGA Accelerators: A Comprehensive Literature Review](https://doi.org/10.48550/arxiv.2505.08992) | arXiv |
| `T07` | 2024 | 10 | [PALM: A Efficient Performance Simulator for Tiled Accelerators with Large-scale Model Training](https://doi.org/10.48550/arxiv.2406.03868) | arXiv |
| `T08` | 2026 | 24 | [Hardware Acceleration for Neural Networks: A Comprehensive Survey](https://doi.org/10.48550/arxiv.2512.23914) | Transactions on machine learning research |
| `T08` | 2024 | 20 | [Towards a high-performance AI compiler with upstream MLIR](https://doi.org/10.48550/arxiv.2404.15204) | arXiv |
| `T08` | 2026 | 3 | [Accelerating Recommender Model ETL with a Streaming FPGA–GPU Dataflow](https://doi.org/10.1145/3871842) | ACM Transactions on Reconfigurable Technology and Systems |
| `T09` | 2025 | 7 | [TileLoom: Automatic Dataflow Planning for Tile-Based Languages on Spatial Dataflow Accelerators](https://doi.org/10.48550/arxiv.2512.22168) | arXiv |
| `T09` | 2025 | 2 | [High Throughput Matrix Transposition on HBM-Enabled FPGAs](https://doi.org/10.1109/fccm62733.2025.00038) | IEEE International Symposium on Field-Programmable Custom Computing Machines (FCCM) |
| `T09` | 2026 | 0 | [KFC: A Language and Compiler for Overlapping Compute and I/O on Hybrid HBM-HBF GPUs](https://doi.org/10.48550/arxiv.2612.15049) | arXiv |
| `T10` | 2026 | 0 | [Benchmarking CUDA, CuPy, and Triton Kernel Optimizations for 3D Point Cloud Segmentation: An Empirical Comparison of Latency, Memory Efficiency, and GPU Utilization](https://doi.org/10.69987/jacs.2026.60503) | Journal of Advanced Computing Systems |
| `T10` | 2026 | 3 | [PolyBlocks: A Compiler Infrastructure for AI Chips and Programming Frameworks](https://doi.org/10.48550/arxiv.2603.06731) | arXiv |
| `T10` | 2026 | 5 | [Taming Bitwise Behavior in GPU Kernels with Tensor Core: Black-Box Reconstruction, Compiler Enforcement, and Static Verification](https://doi.org/10.48550/arxiv.2609.11356) | arXiv |

### 补充经典与官方工程参考
- **Ruetsch, G., & Micikevicius, P.** (2009). *Optimizing Matrix Transpose in CUDA*. NVIDIA Technical Report.
- **Lyakh, D. I.** (2015). *An Efficient Tensor Transpose Algorithm for Multicore CPU, Intel Xeon Phi, and NVidia Tesla GPU* (TAL-SH). OSTI 1185465.
- **CANNBot-CAKE** (2026). *Collaborative Agentic Kernel Evolution for Ascend NPU* (`arXiv:2610.31034v1`); **AgenticCANN** (2026, `arXiv:2607.26661v2`); **KLineage** (2026, `arXiv:2605.28213v2`); **Beyond Prefill-Decode Disaggregation** (2026, `arXiv:2607.25498v1`).
- **Huawei Ascend Official**: `Ascend/agent-skills` (`api-usage-prof.md`, `data-copy-prof.md`, `memory-prof.md`, `pipeline-prof.md`), `cann/ops-nn` Wiki, `cann/ops-math` (`conversion/confusion_transpose_d`), `HyosungSink/CANN-AscendC-optimization-Cases` (`mhc_sinkhorn_optimization.md`).
