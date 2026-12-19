# 2323 ConfusionTransposeD — V7.15 Key 5 (`RawFlat`) LUT 算法优化报告（Gemini 独立候选）

- **基线版本**：`ConfusionTransposeD_2323_v7.14.zip`（`59,689 B`，SHA256 `4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4`）
- **基线线上成绩**：CANNJudge `53.70`（Rank 270，Pass `50/50`，`2026/12/12 00:30:49`，公开点 1–5：`4.88 / 3.80 / 6.10 / 4.43 / 4.39 µs`）
- **攻关目标**：仅优化 **Key 5 (`RawFlat`)** 的偏移表（LUT）生成算法，减少逐轴 FP32 倒数求商（`MulsImpl<float>`）、`CastImpl(CAST_FLOOR)`、整乘加及 `PIPE_V` 屏障开销；不重复上一轮 `noinline` / `P0` 阈值回滚，不改动 Host、ABI 及其他 Key。
- **隔离开发目录**：`2323/validation_v715_gemini/`（未触碰 `2323/code/`、`validation_v714/`、`ICT/OPTIMIZATION_LOG.md`、Git 或 NPU）

---

## 一、交付清单与 SHA256 指纹

两份候选均为**单变量独立候选**，仅修改 `op_kernel/confusion_transpose_d.cpp`（38 文件路径不变、纯 LF 且末尾 LF、ABI 字节大小严格不变：`CTDCompact=64 B`、`CTDSmall=32 B`、`CTDFlat=296 B`、`CTDGrid=104 B`、`Full=432 B`），且全部仅使用 V7.14 已在真实 CANN 9.1.0 `dav_c220` 验证通过的原语（`AddsImpl<int32_t>`、`MulsImpl`、`AddImpl`、`CastImpl`、`GatherImpl<uint32_t>`、`copy_gm_to_ubuf_align_b8`、`copy_ubuf_to_gm_align_b8`、`set_flag`/`wait_flag`/`pipe_barrier`）。

| 项目 | 路径 | 改动文件 | 文件数 / 字节 | SHA256 |
|---|---|---|---|---|
| V7.14 基线压缩包 | `ConfusionTransposeD_2323_v7.14.zip` | — | 38 / `59,689 B` | `4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4` |
| V7.14 基线源码树 | `baseline_v714/code/` | 无 | 38 | Tree: `620c812687ca5cbe76a765fe1388c9651e74ed240f92f0bf791ff68465ccb99d`<br>Kernel: `c028dc6caebe67f97ecf05a969749a0e4c8a09d8d1826d52636e03ed666eecbd` |
| **候选 01** | `candidates/cand_01_padded_gather_lut/` | 仅 `op_kernel/confusion_transpose_d.cpp` | 38 | Tree: `84721d085e2398d4ab312c0b56cd7f6e70a564b0c5dcc09be24cd27d2ec579f9`<br>Kernel: `a1f1a135a05f24d07b180d6cbebef7a952b84221458a434192d50ac2377a4fe7` |
| **候选 02** | `candidates/cand_02_grouped_seed_expand/` | 仅 `op_kernel/confusion_transpose_d.cpp` | 38 | Tree: `798fe9148ffaac8ba705f10ee3367cf9f790b3376786a13d9a6d702ec0f95494`<br>Kernel: `b9bc78aa967f9fbc7755163ffe6abdcd0fad902b1e5c795cf59defd2fe44f46c` |
| 补丁 01 | `patches/01_padded_gather_lut.patch` | 单变量 patch（`patch -p2` 干净合入） | `4,420 B` | `6a662c631456b3a16ef82b37b1b7b37f05bbdfac3ffec86f30b3f59150131eb3` |
| 补丁 02 | `patches/02_grouped_seed_expand.patch` | 单变量 patch（`patch -p2` 干净合入） | `5,306 B` | `05b3ed7dc6902829fefd16d8fa3a6ec105b331e602187b2a720d95b5b80a1f01` |

完整逐文件 SHA256 清单见 `results/candidate_fingerprints.json`。

---

## 二、两份候选的建表算法设计

### 1. 问题根因（V7.14 `RawFlat` 瓶颈）

V7.14 中 `RawFlat` 对每个 `scratch=1024` 词分块执行：
1. 先阻塞等待 `RawRead` 的 `MTE2->V` 完成，再开始建表（无法隐藏 DMA 读延迟）；
2. 对每个分块写 8 个标量种子，做 7 轮倍增 `AddsImpl<int32_t>` + `AddsImpl<float>` 生成 `index` 与 `pos`；
3. 对全部 `axisCount` 条轴串行执行 `MulsImpl<float>` → `PIPE_V` → `CastImpl<int32_t, float>(CAST_FLOOR)` → `PIPE_V` → `MulsImpl<int32_t>` → `PIPE_V` → `AddImpl<int32_t>` → `PIPE_V`（每轴 4 条 Vector 指令 + 4 道 `PIPE_V` 屏障）；
4. 当 `active > 1024`（如 `INT64 [2,3,4,5,7]` 的 `1680` 词）时，第二块还必须增加 `V->S` + `S->V` 同步并重跑全套浮点和 `Cast`。

### 2. 候选 01：`cand_01_padded_gather_lut`（精确整数填充行展开 + 一次 `uint32` Gather 压紧）

- **触发条件**：`p.tileWords >= words && p.rank >= 2 && rowWords <= 32 && lcmUnit <= 64 && fitsBudget`（其中 `rowWords = extent[last] * lanes`，`pitchWords = Align8(rowWords)`，`lcmUnit = (8 / gcd(rowWords, 8)) * rowWords`）。
- **核心算法**：
  1. 立即发射 `RawRead(in, x, total)`（与后续建表重叠，直到最终数据重排前才 `wait_flag(MTE2, V)`）。
  2. **标量建行种子**：在 `tmp`（复用原 `posAt` 起始的 12 KiB scratch）中仅写入 1 条最内层行（`rowWords` 个 `int32_t`，尾部 `pitchWords - rowWords` 补 0 避免未初始化读）；在 `pack` 中写入 `min(rowCount, rowsPerLcm)` 行（`<= 64` 个字节偏移）。
  3. **零额外 UB 复用策略**：当 `Align32(words * 4) <= Align32(total)`（所有 `word == 4` 的 FP32/INT32/INT64 等用例）时，将 `pack` 暂存于尚未使用的 `out` 缓冲区（`outAt`），`tmp` 仅占用原 `posAt` 的 `<= 12,288 B` 预算内空间，总 UB 峰值**严格低于或等于 V7.14 基线**（32 KiB 低 UB 也完全安全）。
  4. **纯整数倍增展开**：对 `tmp` 沿所有外层轴 `d = last..1` 调用 `RawRepeat(tmp, entries, extent[d-1], srcStride[d-1])`；对 `pack` 以 32B 对齐单位 `lcmUnit` 做 `RawRepeat` 展开（若有 `remRows` 尾行，用 1 次 32B 对齐 `AddsImpl<int32_t>` 补齐）。
  5. **压紧并重排**：1 次 `RawReorder<uint32_t>(index, tmp, pack, words*4, paddedWords*4)` 将填充行压紧为致密偏移表 `index`（`RawReorder` 内部自动按 8192 分块且以 `pipe_barrier(PIPE_V)` 结尾，之后覆写 `out` 完全无冒险），再 `wait_flag(MTE2, V)` → `RawReorderWord(out, in, index, ...)` → `RawWrite`。
  6. **回退路径**：不满足条件时走原 `RawFlat` 分块逻辑，保留 `start > 0` 的 `V->S` 同步，且同样将 `wait_flag(MTE2, V)` 下移到首次 `RawReorderWord` 之前以重叠 DMA。

### 3. 候选 02：`cand_02_grouped_seed_expand`（紧凑 8 对齐内层分组种子展开 + 回退首轴折叠）

- **主路径（分组种子展开）触发条件**：`p.tileWords >= words && p.rank >= 2`，从最内层向外出合并若干轴找到最小 8 词对齐前缀 `seed`（满足 `seed % 8 == 0 && seed <= 160 && seed * 4 <= words`）。
  - 例：`INT64 [2,3,4,5,7]` perm `[4,2,0,3,1]`（`1680` 词）的 `lanes=2 -> 6 -> 30 -> 60 -> 120`（`120 % 8 == 0`，`120 <= 160`，`120*4 <= 1680`），命中主路径！
  - 用无除法/取模的增量 `coord[16]` 里程表写出 `seed` 个标量偏移后，直接沿外层轴调用 `RawRepeat(index, ...)` 完成整表构建：**0 浮点、0 Cast、0 scratch UB、0 额外 Gather**。
- **回退路径加速（首轴折叠 + DMA 重叠）**：
  - 当不满足主路径（如 `FP32 [2,3,4,5,6]` 的 `seed=360 > 160`，或 `tileWords < words` 的奇数总词数/多 tile 用例）时，检测 `p.axisCount > 0 && p.inverse[0] == 1.0f`（即 `divisor == 1`，`floor((i + 0.5) * 1.0) == i`）。
  - 直接将 `d = 0` 折叠进初始 iota 步长 `step = word + coefficient[0]`，从 `d = 1` 开始循环：每个 `scratch` 分块直接省去 4 条 Vector 指令（1 `Muls<float>` + 1 `Cast` + 1 `Muls<int32>` + 1 `Add<int32>`）和 4 道 `PIPE_V` 屏障，并重叠 `RawRead` DMA 与建表。

---

## 三、真实提取 Raw 函数体的指令级与 UB 对比（Direct RawModel 实测）

以下数据来自 `scripts/direct_raw_v715_test.cpp` 直接提取并执行三个版本 `#if !defined(CTD_SOFT_MOCK)` 的真实 `RawFlat` 函数体（详见 `results/direct_raw_*.log`）。**注意**：这是指令语义/计数与 UB 峰值对比，**不是**实板硬件耗时。

| 用例（全部命中 Key 5，`blk=1`） | 版本 | 标量写表项数 | Vector 算术 (`adds/muls/add/cast`) | `Gather` 次数 | `PIPE_V` 屏障 | `S->V` / `V->S` | DMA `R/W` | UB 峰值 (B) |
|---|---|---:|---|---:|---:|---|---:|---:|
| **`fp32 [2,3,4,5,6]`**<br>perm `[0,2,1,4,3]`<br>`total=2880 B, 720w, tileW=720` | V7.14 基线 | 16 (8 idx + 8 pos) | 34 (`14 / 10 / 5 / 5`) | 2 | 28 | `1 / 0` | `1 / 1` | `19,968` |
| | **cand_01** | **45** (`5 tmp + 40 pack`) | **13 (`13 / 0 / 0 / 0`)** | 4 (+2) | **15 (-46%)** | `1 / 0` | `1 / 1` | **`13,504` (-32%)** |
| | **cand_02** | 16 (回退+首轴折叠) | 30 (`14 / 8 / 4 / 4`) | 2 | 24 (-14%) | `1 / 0` | `1 / 1` | `19,968` |
| **`int64 [2,3,4,5,7]`**<br>perm `[4,2,0,3,1]`<br>`total=6720 B, 1680w, tileW=1680` | V7.14 基线 | 32 (2×16) | 68 (`28 / 20 / 10 / 10`) | 2 | 55 | `2 / 1` | `1 / 1` | `32,704` |
| | **cand_01** | **30** (`6 tmp + 24 pack`) | **16 (`16 / 0 / 0 / 0`)** | 4 (+2) | **18 (-67%)** | `1 / 0` | `1 / 1` | `29,376` (-10%) |
| | **cand_02** | **120** (分组种子) | **4 (`4 / 0 / 0 / 0`)** | **2 (+0)** | **5 (-91%)** | `1 / 0` | `1 / 1` | **`20,416` (-38%)** |
| **`fp32 [2,3,4,5,7]`**<br>perm `[4,2,0,3,1]`<br>`total=3360 B, 840w, tileW=840` | V7.14 基线 | 16 | 34 (`14 / 10 / 5 / 5`) | 2 | 28 | `1 / 0` | `1 / 1` | `21,888` |
| | **cand_01** | 27 (`3 tmp + 24 pack`) | 15 (`15 / 0 / 0 / 0`) | 4 (+2) | 17 (-39%) | `1 / 0` | `1 / 1` | `19,296` (-12%) |
| | **cand_02** | 120 (分组种子) | **3 (`3 / 0 / 0 / 0`)** | **2 (+0)** | **4 (-86%)** | `1 / 0` | `1 / 1` | **`10,336` (-53%)** |
| **`fp16 [2,3,4,5,7]`**<br>perm `[4,2,0,3,1]`<br>`total=1680 B, 840w, tileW=832` | V7.14 基线 | 32 | 54 (`14 / 20 / 10 / 10`) | 3 | 49 | `2 / 0` | `1 / 2` | `18,464` |
| | **cand_01** | 32 (回退+DMA重叠) | 54 (`14 / 20 / 10 / 10`) | 3 | 49 | `2 / 0` | `1 / 2` | `18,464` |
| | **cand_02** | 32 (回退+首轴折叠) | **46 (`14 / 16 / 8 / 8`)** | 3 | **41 (-16%)** | `2 / 0` | `1 / 2` | `18,464` |
| **`fp32 [3,5,7,9,3]`**<br>perm `[4,2,0,3,1]`<br>`total=11340 B, 2835w, tileW=2832` | V7.14 基线 | 64 | 122 (`42 / 40 / 20 / 20`) | 3 | 103 | `4 / 2` | `1 / 2` | `46,560` |
| | **cand_01** | 64 (回退+DMA重叠) | 122 (`42 / 40 / 20 / 20`) | 3 | 103 | `4 / 2` | `1 / 2` | `46,560` |
| | **cand_02** | 64 (回退+首轴折叠) | **106 (`42 / 32 / 16 / 16`)** | 3 | **87 (-16%)** | `4 / 2` | `1 / 2` | `46,560` |

> **关键覆盖统计**（在新增 1,155 例直测套件中的 536 次 Key 5 执行中）：
> - `baseline_v714`：`0 / 536`（`0%`）零浮点/零 Cast；
> - `cand_01_padded_gather_lut`：**`202 / 536`（`37.7%`）** 完全消除浮点与 Cast；
> - `cand_02_grouped_seed_expand`：**`89 / 536`（`16.6%`）** 完全消除浮点与 Cast 且零额外 Gather，其余绝大多数回退用例由 `foldFirst` 每分块减少 4 条 Vector 指令 + 4 道 `PIPE_V` 屏障。

### 预期收益区间与潜在回退风险

- **`cand_01_padded_gather_lut`**：
  - **预期收益**：覆盖面广（如 `fp32 [2,3,4,5,6]` 与 `int64 [2,3,4,5,7]` 均命中），彻底去掉全部 FP32 倒数/Cast 及多半 `PIPE_V` 屏障，且标量写表极小（`27~64` 项）。
  - **潜在风险**：(1) 多出 1 次 `RawReorder<uint32_t>`（对 720w/1680w 为 2 次 `GatherImpl` 调用）；(2) Key 5 入口 `.text` 体积将大于 V7.14 的 `1,736 B`，需由 Codex 实测真实 CANN ELF 增量，确认冷态 I-Cache 取指代价（`~0.35–0.48 µs/KB`）是否小于省下的 `PIPE_V`/Cast 耗时。
- **`cand_02_grouped_seed_expand`**：
  - **预期收益**：对紧凑分组种子用例（如 `int64/fp32 [2,3,4,5,7]`）将 Vector 算术压到 `3~4` 条、屏障压到 `4~5` 道且零额外 Gather；对所有 `divisor==1` 的多 tile/奇轴回退用例无额外代码复杂度地稳定减少 14%–16% 的 Vector/屏障开销。
  - **潜在风险**：(1) 当 `seed` 接近上限 `160`（如 `120`）时，标量里程表循环在 AI Core Scalar 管线上的实测耗时需上板验证（若 `seed` 上限偏大，Codex 可收紧至 `<= 96` 或 `<= 128` 复测）；(2) `fp32 [2,3,4,5,6]` 的 `seed=360 > 160`，仅吃到回退路径的首轴折叠 + DMA 重叠收益。

---

## 四、本地验证结果与未执行项清单

### 1. 已执行的本地验证（100% PASS，断言全开）

| 验证套件 | 覆盖内容 | `baseline_v714` | `cand_01` | `cand_02` | 日志文件 |
|---|---|---|---|---|---|
| 静态约束与补丁检验 | 38 文件、纯 LF + 末尾 LF、ABI (`64/32/296/104/432 B`)、无 `WordTile`、无 16/32-bit `TransDataTo5HD`、`patch -p2` 干净合入 | PASS | PASS | PASS | `results/static_checks.log` |
| **新增 Direct RawModel + 600 例分层随机套件** (`scripts/direct_raw_v715_test.cpp`) | 直接提取真实 `#if !defined(CTD_SOFT_MOCK)` raw 函数体；检查 Vector 队列序（`PIPE_V` 不等 `PIPE_S`）、事件配对、32B 向量指针对齐、UB `<= 188,416 B`、GM 越界与哨兵字节、512B 输出所有权、空闲核保护、11 dtype 随机 NaN/全位模式逐字节校验、0/32/511 独立输入输出偏移、32 KiB 低 UB、17D/18D 秩保护、`[2]^12` 反转、奇轴高维、`8/64/1024/8192` 边界 + **600 例固定种子 (`20261212`) 分层随机几何** | `1,155` 检查 / `898` raw / `536` Key5<br>`peakUB=188,416`<br>**PASS** | `1,155` 检查 / `898` raw / `536` Key5<br>`peakUB=188,416`<br>**PASS** | `1,155` 检查 / `898` raw / `536` Key5<br>`peakUB=188,416`<br>**PASS** | `results/direct_raw_*.log` |
| V7.14 `raw_model.cpp`（实提 raw 函数体） | 原 V7.14 raw 模型全量（含原 `507035` 负对照用例首测、11 dtype、0/32/511、32 KiB/192 KiB UB） | `2,614` cases<br>`peakUB=188,416`<br>**PASS** | `2,614` cases<br>`peakUB=188,416`<br>**PASS** | `2,614` cases<br>`peakUB=188,416`<br>**PASS** | `results/regression_*.log` |
| V7.14 `regression.cpp` | 高层 mock 全量回归（Key 1–12） | `18,650` cases **PASS** | `18,650` cases **PASS** | `18,650` cases **PASS** | `results/regression_*.log` |
| V7.14 `extended.cpp` | 扩展 Batch / 空闲核 / 偏移回归 | `10,080` cases **PASS** | `10,080` cases **PASS** | `10,080` cases **PASS** | `results/regression_*.log` |
| V7.14 `stratified.cpp` | 分层基准形状回归 | `528` cases **PASS** | `528` cases **PASS** | `528` cases **PASS** | `results/regression_*.log` |
| V7.14 `dtype_specialized.cpp` × 11 | 全部 11 种 dtype 编译期特化（`DTYPE_X` 宏） | `1,287` cases **PASS** | `1,287` cases **PASS** | `1,287` cases **PASS** | `results/regression_*.log` |
| **本地合计** | — | **34,314 cases PASS** | **34,314 cases PASS** | **34,314 cases PASS** | — |

### 2. 未执行的真实工具链与硬件验证（明确标注，交由 Codex 接力）

| 验证项 | 状态 | 说明 |
|---|---|---|
| 真实 CANN 9.1.0 `dav_c220` 原生编译 | **未执行** | 本沙箱无 CANN 工具链 |
| 真实 ELF 体积统计（Key 5 入口、`RawFlat` 到下一函数区间、整段 `.text`） | **未执行** | 需 CANN 编译后由 `llvm-objdump` / `readelf` 实测 |
| Ascend 910B3 硬件仿真器（B3 sim）验证 | **未执行** | 需真机/仿真环境 |
| Ascend 910B2 / 910B3 / 910B4 实板冷热分层 A/B 基准测试 | **未执行** | 需由 Codex 在独占 NPU 上执行单变量 A/B，禁止将本报告中的操作计数或 CPU 时间换算为 NPU 加速比 |
| CANNJudge 评测提交 / 正式压缩包覆盖 | **未执行** | 遵循隔离约束，交由 Codex 在实板确认净收益后决定合入 |

---

## 五、给 Codex 的接力验证建议

1. **单变量原生编译与 ELF 检查**：分别将 `patches/01_padded_gather_lut.patch` 与 `patches/02_grouped_seed_expand.patch` 应用到 V7.14 基线（`patch -p2`），分别编译 FP32 / FP16 / INT8 / INT64 目标，记录 Key 5 入口大小、入口至下一函数区间及整段 `.text` 增量。
2. **重点实板分层 A/B**：优先对比 `Key 5` 目标集（`fp32 [2,3,4,5,6]`、`int64/fp32/fp16 [2,3,4,5,7]`、奇轴高维、`[2]^12`）及非 Key 5 公开点 1–5 的冷态（前 40 次）与稳态（后 50 次中位数）延迟；若某候选在冷态因 Key 5 `.text` 膨胀导致小用例回退，直接丢弃或微调准入阈值。
3. **可选组合验证**：仅当 `cand_01` 与 `cand_02` 各自独立验证有清晰归因后，再评估是否以 `cand_02`（分组种子 + 首轴折叠）为主、`cand_01` 仅服务 `rowWords <= 16` 的小行用例做组合实验。
