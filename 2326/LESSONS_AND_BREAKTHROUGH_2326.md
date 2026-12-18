# LayerNormV3 (2326) 实战经验教训与论文级破局总结

> **更新时间**：2026-12-18  
> **目标平台**：华为昇腾 Atlas A2 / Ascend 910B（48 AIV，192 KB UB，CANN 9.1.0 `aarch64-linux`）  
> **当前最佳基线**：`V53F_SINGLE_SR_P2_OVERLAP` — **56.88 / 100 分**（50/50 PASS，Rank 134，`T1–T5: 4.05 / 4.16 / 9.18 / 4.19 / 10.64 μs` vs `TBest: 3.57 / 3.58 / 4.28 / 3.56 / 4.11 μs`）

## 一、10 发单变量消融实测复盘（基于 `V50` `56.81` 分）

| 序号 | 候选版本 | 单一改动 | CANNJudge 结果 | T1–T5 (`μs`) | 结论 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `V53C` (`SCALAR_MTE2`) | 标量读回改 MTE2 Load1D + Sync | PASS `54.99` (`-1.82`) | `4.22 / 4.38 / 9.53 / 4.27 / 11.18` | **淘汰**：L2 命中时标量读反而优于 MTE2+Sync |
| 2 | `V53H` (`TINY_PRE_MTE2`) | 消除 MTE2 前 U64 `DIV/REM` + 提前 MTE2 | **TLE**（ID `2022548`） | `4.16 / 4.20 / 9.44 / 3.98 / 10.84` | **搁置**：T4 首次打进 `3.98μs`，待 910B 真机查隐藏 TLE |
| 3 | `V53D` (`H18_1MB`) | Host 1MB 分界阈值调整 | PASS `56.51` (`-0.30`) | `4.15 / 4.24 / 9.57 / 4.28 / 11.07` | **淘汰** |
| 4 | `V53E` (`WIDETILED`) | WideTiled 路径微调 | **TLE**（ID `2022730`） | `4.30 / 4.31 / 9.34 / 4.30 / 10.63` | **搁置**：待 910B 真机定位 |
| 5 | `V53I` (`ALIGNED_DATACOPY`) | 4 处运行时对齐分支 `DataCopy` | PASS `55.06` (`-1.75`) | `4.39 / 4.26 / 9.48 / 4.42 / 11.44` | **淘汰**：运行时分支膨胀反而降速 |
| 6 | **`V53F` (`SR_P2_OVERLAP`)** | SingleRow Pass2 流水重叠 | **PASS `56.88` (`+0.07` 新高)** | **`4.05 / 4.16 / 9.18 / 4.19 / 10.64`** | **保留为新基线** |
| 7 | `V53A` (`TINY512`) | Tiny 宽度上限扩到 512 | PASS `55.30` (`-1.51`) | `4.33 / 4.14 / 9.42 / 4.14 / 10.84` | **淘汰** |
| 8 | `V53B` (`CAP20K`) | UB batch 上限提到 20K | PASS `53.88` (`-2.93`) | `4.27 / 4.29 / 9.60 / 4.32 / 11.02` | **淘汰** |
| 9 | `V53G` (`RV_CAP`) | RowVarying cap 调整 | PASS `55.40` (`-1.41`) | `4.33 / 4.27 / 9.50 / 4.37 / 10.83` | **淘汰** |
| 10 | `V53J` (`TINY_EARLY_STATS`) | Tiny 提前写回 `mean`/`rstd` | **WA**（ID `2023213`） | `4.20 / 4.29 / 9.62 / 4.28 / 10.98` | **淘汰**：隐藏点精度/同步越界 |

### 核心方法论教训
1. **集群波动淹没微调**：CANNJudge 评测存在约 **`±1.5` 分** 的集群抖动（同一批提交 T1–T5 整体同向漂移 `5–8%`）。**严禁再把 16 次/天额度浪费在 `< 1%` 收益的阈值微调上**，只投入预期收益 **`>= 5–20` 分** 的架构级/算法级重构。
2. **严格单变量演进**：`V53H` / `V53E` / `V53J` 在本地 Mock 全过但在 CANNJudge 触发隐藏 TLE/WA，证明绝不能多改动打包盲投；每次必须基于最新 PASS 基线只合入 1 个可归因改动，并先过 5 门控（BiSheng CCE + ASan 84/88 + Fuzz 120 + 38 文件纯 LF）。
3. **Host 路由盲区常态化网格审计**：756-shape 网格审计抓出 `op_host/layer_norm_v3_tiling.cpp:199` 的 `LOW_CORES` 盲区（`!p.bf16 && totalBytes <= 131072ULL` 把 `128 KB` 中等形状强压到仅 2–4 核）。

## 二、论文 + CANN `ops-nn` 源码对照 `V53F` 抓出的 5 大根因

对 `V53F`（`layer_norm_v3.h` 3,043 行）逐项统计，并与 CANN 官方 `ops-nn`（910B `dav_c220`）及 2025–2026 顶会/arXiv 论文交叉验证：

1. **最大瓶颈（预计 +15 ~ +25 分）：BF16 误走逐列顺序舍入，而非 FP32 向量归约**
   - `V53F` 在 FP32/FP16（T1/T2/T4）已达 TBest 的 **`85–88%`**（`4.05/3.57`, `4.16/3.58`, `4.19/3.56`），但在 BF16（T3/T5）仅 **`38–46%`**（`9.18/4.28`, `10.64/4.11`）。
   - 官方 [cann/ops-nn](https://gitcode.com/wuziyu/ops-nn/overview) 910B `LayerNormV4` 全路径（`SingleRead` / `Transpose` / `CustomAlignLimit` / `Basic`）均为 **`Cast(CAST_NONE)` 到 FP32 → 全程 FP32 归约与归一化 → 输出 `Cast(CAST_ROUND)` 回 BF16**。
   - 开源反例 [CANNlabmind/best](https://gitcode.com/CANNlabmind/best)（`04_LayerNormV3`）因逐元素 `RoundBfloat(sum + GetValue(i))` 模拟 `ml_dtypes` 仅得 **`37.58` 分**。
   - **探针已就绪**：Shot #11 `V55A_PROBE_TINY_BF16_FP32_WRS`（仅改 `RunTinyBf16`）；PASS 后立刻在 `V55B` 全路径解锁 `Batches<Bf16Mode=1>`、`WideTiled`、`RowVaryingVec` 与 `SplitReductionD` 的 BF16 FP32 归约。

2. **标量回读气泡（`V53F` 中 `count(GetValue) = 41`）**
   - [mhc_sinkhorn_optimization.md](https://github.com/HyosungSink/CANN-AscendC-optimization-Cases/blob/main/14-contest-mhc-sinkhorn-a2/docs/mhc_sinkhorn_optimization.md)（910B3 实测）证明 `PipeBarrier<PIPE_V>()` 仅耗 **`2.26 ns/次`**，真正拖垮耗时的是 **`GetValue()`/`SetValue()`（`20–30 cycles/次`）触发的 `V↔S` 流水停顿**（`SetFlag/WaitFlag<V_S>`，参见 [CANN 8.5.0 Scalar Unit 文档](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00031.html)）。
   - 破局：参照 `ops-nn` `LayerNormCustomAlignLimit`，归约结果留在 UB 向量寄存器内，用 **`Brcb`** 广播 `mean`/`rstd` 并全向量计算，消除 `V↔S` 切换。

3. **`TPipe` 放在 Kernel 类内部导致常量折叠失效（`V53F` 中 `count(TPipe) = 4`）**
   - 官方 [Ascend/agent-skills `api-usage-prof.md`](https://github.com/Ascend/agent-skills/blob/master/skills/ascendc-operator-performance-optim/references/api-usage-prof.md) 实测：`TPipe` 作为类成员会让 BiSheng CCE 关闭类标量常量折叠；将 `TPipe pipe;` 外置到 `__global__ __aicore__` 并传 `TPipe*`，实测平均 `scalar_time` 降 **`-17%`**（`281 → 236 μs`）。

4. **归约链、三源融合与 Counter Mask 全面缺失（`BlockReduceSum = 0`、`Mla = 0`、`SetMaskCount = 0`）**
   - 官方实测 910B 归约速度：**`1× BlockReduceSum + 1× WholeReduceSum` 最快** > `3× BlockReduceSum` > `2× WholeReduceSum`（当前 `V53F` 有 26 处 `WholeReduceSum`、0 处 `BlockReduceSum`）。
   - [CANNBot-CAKE (arXiv:2610.31034v1)](https://arxiv.org/html/2610.31034v1) 指出小 shape 瓶颈在向量指令固定发射开销，推荐用 **`Mla`** 融合仿射变换，并在 `loopCount == 1` 时禁用双缓冲（[pipeline-prof.md](https://github.com/Ascend/agent-skills/blob/master/skills/ascendc-operator-performance-optim/references/pipeline-prof.md)）。
   - [AscendOptimizer (arXiv:2603.23566v1)](https://arxiv.org/html/2603.23566v1) 推荐使用 `SetMaskCount()`（`MaskMode::COUNTER`）消除主/尾块标量 `div/mod`。

5. **窄行非对齐与超宽 `D > UB` 的算法升级**
   - **`D ≤ 64` 非对齐**：采用 `ops-nn` `LayerNormV4Transpose`（16 行单次 strided `DataCopyPad` → `TransDataTo5HDImpl` 转置 → FP32 二叉树 `Add`，零 `ReduceSum`）；`mhc_sinkhorn` 实测单次 strided `DataCopyPad` 可降 `mte2 -54% / mte3 -68% / 总时长 -18%`。
   - **超宽 `D > UB`**：用 **Blocked Chan's Welford**（块内 256B SIMD Two-Pass，块间/核间 Chan 并行归并，参见 [Chan-Golub-LeVeque 1983](https://www.semanticscholar.org/paper/Algorithms-for-Computing-the-Sample-Variance%3A-and-Chan-Golub/86ce3be74f021dd6a31dd33ff631a8899082addb) / [Pébay 2008](https://www.osti.gov/servlets/purl/1028931)），将统计阶段 HBM 读取从 2 次降为 **1 次**，且避免 Naive One-Pass（$E[x^2]-E[x]^2$）的 $O(n\kappa^2 u)$ 灾难性抵消。
   - **对齐与带宽**：[data-copy-prof.md](https://github.com/Ascend/agent-skills/blob/master/skills/ascendc-operator-performance-optim/references/data-copy-prof.md) 实测 Atlas A2 上 **512B GM 对齐比 32B 高 +30% 带宽**，单次 `DataCopy >= 16 KB` 才能打满 UB↔HBM 峰值。

## 三、已验证死胡同与硬件红线（禁止重复踩坑）

### 已淘汰方向（DO NOT RETRY）
- `V53A` (`TINY512`), `V53B` (`CAP20K`), `V53C` (`SCALAR_MTE2`), `V53D` (`H18_1MB`), `V53G` (`RV_CAP`), `V53I` (`ALIGNED_DATACOPY`), `V53J` (`TINY_EARLY_STATS`)
- `PINGPONG`（`-1.38` 分）、`Reciprocal`/`Rsqrt`、`PIPE_S` 标量 BF16、`TinyBf16 width<=128`、`SplitReductionD` `SyncAll` 前预取（`-2.03` 分）、单核 `Tiny`（`-0.93` 分）
- Cube 单元（`Mmad`）辅助独立 LayerNorm 归约、GPU Warp-Shuffle 逐元素 Welford、切换 Triton-Ascend / FlagGems（[AdaptCore arXiv:2608.10803v1](https://arxiv.org/html/2608.10803v1), [arXiv:2608.25570](https://arxiv.org/pdf/2608.25570)）

### BiSheng CCE & 910B 硬件红线
1. 单一 `REGISTER_TILING_DEFAULT`、零 lambda、显式 `__aicore__`、零 unsigned↔float 转换、零 `sqrtf`/`fabsf`/`Rsqrt`/`Reciprocal`。
2. `WholeReduceSum` / `BlockReduceSum` 的 `repeatTime` 底层为 **`uint8_t`（上限 255）**，超限会静默模 256 截断导致隐藏 WA。
3. `DataCopyPad` 在 `arch22` 上 `srcStride`/`dstStride` 跟随地址空间（GM 按字节，UB 按 32B block，`blockLen < 32B` 时 `ub_gap = ub_row_blocks - 1`）。
4. `X - mean` 后 padding 尾元素会变为 `-mean`，平方归约前**必须对尾位清零**（[Liger-Kernel](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/layer_norm.py)）。
5. `SyncAll<true>()` 仅在所有参与核必然到达时调用（严禁放在 `batch % coreNum != 0` 的行循环内，否则 507035 死锁），且 Host 必须配置非零 workspace。
6. 严禁修改原始 `repo/2326/code/`。

## 四、后续执行优先级
1. **P0**：验证 `V55A` → PASS 后立刻出 `V55B_FULL_BF16_FP32_WRS`（冲击 **70–85+ 分**）。
2. **P1**：单变量推进 `TPipe` 外置 + 去 `GetValue`（`Brcb`）+ `Mla` 融合；再单变量推进 `1×BlockReduceSum + 1×WholeReduceSum` + `SetMaskCount()`。
3. **P2**：实现 `D ≤ 64` 转置二叉树归约 + 单次 strided `DataCopyPad`；910B 真机回归后用 `msprof` 实测 Blocked Chan's Welford、`LOW_CORES` 路由修复并定位 `V53H` TLE 根因。
