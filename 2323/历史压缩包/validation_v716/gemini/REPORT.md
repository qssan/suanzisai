# 2323 ConfusionTransposeD — V7.16 独立并行优化报告（Key 8 / Key 9 / Key 10）

- **基线版本**：随包 `ConfusionTransposeD_2323_v7.14.zip`（`59,689 B`，SHA256 `4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4`）；同时已验证三份独立补丁均可在 **V7.14 与 V7.15** 上通过 `patch -p2` 零冲突合入。
- **隔离开发目录**：`2323/validation_v716_gemini/`（未修改 `2323/code/`、Key 5、Host 路由、共享 helper、ABI、其他题目或共享日志，未使用 SSH/NPU/Git）。
- **交付范围**：三个单变量独立候选（P0 Key 8 `RawRows`、P1 Key 9 `RawSeedGeneral`、P2 Key 10 `ByteGather`），每个仅修改 `op_kernel/confusion_transpose_d.cpp`，严格保持 38 个常规文件、纯 LF 与末尾 LF、ABI `64/32/296/104/432 B`、队列深度 1、单 `TPipe`、无 `WordTile`、无 16/32 位 `TransDataTo5HD`。

---

## 一、三份独立候选与 SHA256 指纹

| 优先级 | 候选目录 | 补丁文件 | 改动范围 | Tree SHA256 / Kernel SHA256 / Patch SHA256 |
|---|---|---|---|---|
| **P0 · Key 8** | `candidates/cand_01_key8_row_merge/` | `patches/01_key8_row_merge.patch` (`2,850 B`) | 仅 `RawRows` | Tree: `af591889493cfc03f20054f379605172d76ec44d2d17f1b603e0a1b8616a3150`<br>Kernel: `b11e523cb175ccfad20e45a0c3e63851be792d3333a650fef58748780783af74`<br>Patch: `877932d9c0a57f046a4023b4f6edca04c99988bd7d5c745166e885766e73f627` |
| **P1 · Key 9** | `candidates/cand_02_key9_inc_seed/` | `patches/02_key9_inc_seed.patch` (`1,444 B`) | 仅 `RawSeedGeneral` | Tree: `41c0ed8f2e2b2536f2883f4f23ce3194556d23a4c15254406235725b4e86870d`<br>Kernel: `7eaee2f75e0c6140e32ea1d606b427840f4719f937f22e533d9d110914d48153`<br>Patch: `e84adb4bc0b2639ae599109debe256c01e478d3323544f082e6f592cbc1bb445` |
| **P2 · Key 10** | `candidates/cand_03_key10_byte_gather/` | `patches/03_key10_byte_gather.patch` (`4,145 B`) | 仅 `ByteGather` | Tree: `a4fc49d88d93395cc5db7a899840250190e8cf7dad350f3849df6415de1f88e6`<br>Kernel: `aa4a0c734ffdd1e1c430b0bf2b57cac6d07d166b5e45d62b1bb276b8a9e61096`<br>Patch: `b9c4845bc4501acaaf6f81946402bc1489b88850836916d530bfdeababed8518` |

完整 38 文件逐文件哈希见 `results/candidate_fingerprints.json`。

---

## 二、算法设计与真实提取函数体指标对比

### 1. P0 · Key 8 `RawRows` (`cand_01_key8_row_merge`) — 短行合并与紧凑输出

- **瓶颈定位**：在 210 组真实基准中，Key 8 命中的 `118/118` 组均满足 `row % 32 != 0`。最慢的 `[5,819]` INT64（V7.14 B2 实测 `12.52 / 12.50 µs`）每行 40 B 按 64 B 补齐，导致 Gather 膨胀至 `13,104` 词（被迫拆成两段 >8192）且 MTE3 写出 `819` 个 40 B 跨距短段；对比同规模 `[5,820]` INT64 走 Key 9 仅 `4.06 µs`。
- **算法重构**：
  - 当 `row < pitch && p.rank >= 2` 时，取最小倍率 `k = 32 / (row & -row)`（`k ∈ {2,4,8,16}`），使 `k * row` 严格为 32 B 整数倍、`groupWords = k * valid` 严格为 8 词（4B）或 16 词（2B）整数倍。
  - 在源步长恒定的 `innerRows = extent[last - 1]` 轴上，当 `fullGroups = innerRows / k >= 2`、`(p.rank == 2 || remRows == 0)` 且 `groupWords <= 528` 时：
    1. 无除模标量生成首组 `k` 行偏移（`groupWords` 项，如 `[5,819]` INT64 仅 40 项）；
    2. `RawRepeat(index, groupWords, fullGroups, k * sOuter)` 展开全部完整组；
    3. 2D 尾行（`remRows > 0`）直接复用首组前 `remRows * valid` 项，以 1 次 32B 对齐的 `AddsImpl<int32_t>` 紧接在后（0 填充槽、0 越界索引）；高维且 `remRows == 0` 时继续外轴 `RawRepeat`；
    4. 紧致重排 `RawReorderWord(out, in, index, word, total, total)` 并单次连续写回 `RawWrite(y, out, 1, total)`。
  - 不满足条件（如跨外轴进位或超大组）原样回退 V7.14 路径。UB 布局为 `256 + 2 * Align32(total) + Align32(words * 4)`，严格不超过原路径 UB。

**真实提取 `RawRows` 函数体对比（`results/direct_v716_*.log`，118 组基准中命中 32 组，涵盖前 14 个最慢用例）**：

| Key 8 基准用例 | V7.14 B2 中位数 | 有效 Gather 词数 (基线 → 候选01) | Gather 调用数 | LUT `Adds` / `PIPE_V` | 输出 DMA 短段数 | 峰值 UB (B) |
|---|---:|---:|---:|---:|---:|---:|
| **`descriptor_5x819_dt9_off0`** | `12.52 µs` | **`13,104 → 8,190` (-37.5%)** | **`3 → 2`** | `10/11 → 9/10` | **`819 → 1`** | **`137,856 → 98,552`** |
| **`descriptor_5x819_dt9_off32`** | `12.50 µs` | **`13,104 → 8,190` (-37.5%)** | **`3 → 2`** | `10/11 → 9/10` | **`819 → 1`** | **`137,856 → 98,552`** |
| `descriptor_17x241_dt1/dt27` (×4) | `6.04–6.08 µs` | **`7,712 → 4,097` (-46.9%)** | `2 → 2` | `9/10 → 5/6` | **`241 → 1`** | **`54,752 → 33,092`** |
| `descriptor_17x241_dt9` (×2) | `5.64–5.88 µs` | **`9,640 → 8,194` (-15.0%)** | **`3 → 2`** | `10/11 → 7/8` | **`241 → 1`** | **`110,176 → 98,632`** |
| `descriptor_17x241_dt0` (×2) | `5.36–5.46 µs` | **`5,784 → 4,097` (-29.2%)** | `2 → 2` | `9/10 → 6/7` | **`241 → 1`** | **`62,944 → 49,476`** |
| `descriptor_33x127_dt1/dt27` (×4) | `4.46–4.71 µs` | **`6,096 → 4,191` (-31.3%)** | `2 → 2` | `9/10 → 4/5` | **`127 → 1`** | **`45,216 → 33,788`** |

> 说明：在旧 `v714 raw_model` 2,614 例中总 Gather 调用数由 `12,939` 略增至 `12,957`（+18），原因是紧凑输出总词数不再碰巧被行填充凑成 64/128 整倍数而多出尾段 `GatherImpl` 调用，但实际搬运元素量与 MTE3 DMA 块数大幅下降。

---

### 2. P1 · Key 9 `RawSeedGeneral` (`cand_02_key9_inc_seed`) — 无除模增量种子递推

- **改动**：严格保留 `p.seedWords == lanes` 连续直写分支；仅对 `p.seedWords != lanes` 分支（67 组基准中命中 **33 组**，含 `5×820 INT64`、`64×128 FP16/BF16`、`public2/4_u8_9` 等），以 16 B 紧凑栈数组 `uint8_t coord[16]{}`（`runs = seedWords / lanes <= 64 < 255`，绝不溢出、不引入大数组）按连续 `run` 递推源偏移 `off`，彻底消除标量循环内的全部 `/` 和 `%` 指令（以 `5×820 INT64` `seedWords=40, lanes=2` 为例，从约 220 次标量除模降至 **0 次**）。
- **UB 与同步**：与 V7.14 完全一致（`key9PeakUB = 98,656 B`）。

---

### 3. P2 · Key 10 `ByteGather` (`cand_03_key10_byte_gather`) — DMA 重叠 + 序列复用 + 首轴折叠

- **改动**：
  1. **输入 DMA 与 LUT 建表重叠（`kind=2` 与 `kind=0` 均生效）**：发射 `DataCopyPad(a, src, ...)` 并 `input.EnQue(a)` 后立即构建 `index` 偏移表，将 `a = input.DeQue<uint8_t>(); Cast(wide, a, CAST_NONE, total); PipeBarrier<PIPE_V>();` 下移至 `Reorder` 之前，使 MTE2 读入与全套建表并行。
  2. **`kind == 2` 增量种子**：`seedWords == runBytes` 直写 `2*i`，其余用 `uint8_t coord[16]{}` 增量递推消除除模。
  3. **`kind == 0` 分块序列复用 + 首轴折叠**（25 组 Key 10 基准**全部为 `kind == 0`**，最慢为 `5×820 / 5×819 UINT8` `6.16 / 6.12 µs`）：
     - 首块调用 `CreateVecIndex` 生成 `index[0]` 与 `pos`；后续分块零 `CreateVecIndex`，直接 `Adds(pos, pos, float(scratchWords), n)` 复用 `pos` 并 `Cast(index[start], pos, CAST_FLOOR, n)` 生成整数序号（`5×819` 4 分块将 `CreateVecIndex` 调用从 `8 → 2`）。
     - 当 `p.axisCount > 0 && p.inverse[0] == 1.0f` 时将 `d = 0` 折叠进 `step = 2 + p.coefficient[0]`，每分块省去 4 条 Vector 指令和 4 道 `PipeBarrier<PIPE_V>()`（`5×819/5×820 UINT8` 轴循环开销直接减半）。
- **UB 与安全**：不增加任何缓冲区，队列深度 1、单 `TPipe`，完整保留 `0x00/0x7f/0x80/0xff` 逐字节无损语义。

---

## 三、本地验证汇总与未执行项清单

### 1. 已执行的本地验证（`g++ -O3 -std=c++17`，断言全开，100% PASS）

| 验证套件 | 覆盖说明 | `cand_01` (Key 8) | `cand_02` (Key 9) | `cand_03` (Key 10) |
|---|---|---|---|---|
| 静态约束 + 双基线补丁合入 + ABI | 38 文件、纯 LF + 末尾 LF、ABI `64/32/296/104/432 B`、无 `WordTile`/16-32 位 `TransDataTo5HD`、`patch -p2` 在 V7.14 与 V7.15 均干净合入 | PASS | PASS | PASS |
| **V7.16 Direct RawModel + Key 10 实执** (`scripts/direct_v716_test.cpp`) | 210 组真实基准 + 11 dtype × (0/32/511 独立偏移) + 32 KiB 低 UB + Key 10 专项 (`128 B..16 KiB`、奇 run、`0x80/0xff`、`8192` 边界、奇尾)。**路由命中**：`2:102, 3:20, 4:77, 5:63, 8:390, 9:101, 10:279`（共 `1,032`）；**真实执行**：`3:20, 4:77, 5:63, 8:390, 9:101, 10:279`（共 `930`，其中 Key 10 `kind=0` 实执 `223`、`kind=2` 实执 `56`，不跳过！） | PASS<br>`key8CompactHits=151`<br>`rawPeakUB=98,656` | PASS<br>`key9IncHits=53`<br>`rawPeakUB=137,856` | PASS<br>`k10Exec=279`<br>(0 失败) |
| V7.14 `raw_model.cpp`（实提 raw 体） | 原 V7.14 raw 模型全量 | `2,614` PASS (`UB=188,416`) | `2,614` PASS (`UB=188,416`) | `2,614` PASS (`UB=188,416`) |
| V7.14 `regression.cpp` + `extended.cpp` + `stratified.cpp` | 高层逐字节回归 | `29,258` PASS | `29,258` PASS | `29,258` PASS |
| V7.14 `dtype_specialized.cpp` × 11 | 全部 11 种 dtype 编译期特化 | `1,287` PASS | `1,287` PASS | `1,287` PASS |
| **单候选本地合计** | — | **34,191 PASS** | **34,191 PASS** | **34,191 PASS** |

失败反例：三份候选在全部 `34,191` 次本地检查中 **0 失败**（无反例）。

### 2. 未执行项（交由 Codex 实板验收）

- **真实 CANN 9.1.0 `dav_c220` 编译与 ELF 体积测量**：**未执行**（需实测 Key 8 / Key 9 / Key 10 入口字节数及整段 `.text` 增量，严防 I-Cache 冷态膨胀）。
- **Ascend 910B3 仿真器与 910B2/B3/B4 实板冷热分层 A/B（含 400 例留出盲测集）**：**未执行**（严禁将本文软件指令计数换算为硬件微秒）。
- **最终合并与 CANNJudge 提交**：**未执行**。

---

## 四、推荐优先上板验证的 30 个基准配置（每候选 10 例，来自 `gemini-training-210.json`）

### P0 · Key 8 (`cand_01_key8_row_merge`) 推荐 10 例
1. `descriptor_5x819_dt9_off0`（`[5,819]` INT64，V7.14 `12.52 µs`，DMA `819→1`，Gather `13104→8190`）
2. `descriptor_5x819_dt9_off32`（`[5,819]` INT64 off32，`12.50 µs`，验证非对齐输出）
3. `descriptor_17x241_dt1_off32`（`[17,241]` FP16，`6.08 µs`，`k=16`，Gather `-46.9%`）
4. `descriptor_17x241_dt27_off0`（`[17,241]` BF16，`6.06 µs`，2B 路径对照）
5. `descriptor_17x241_dt9_off32`（`[17,241]` INT64，`5.88 µs`，`8194` 词跨 8192 边界）
6. `descriptor_17x241_dt0_off0`（`[17,241]` FP32，`5.36 µs`，`k=8`）
7. `descriptor_33x127_dt27_off0`（`[33,127]` BF16，`4.71 µs`，`grpW=528` 上限边界 + `remRows=15`）
8. `mat_33x63_dt0_off32`（`[33,63]` FP32，`3.08 µs`，中等规模 2D 收益与标量写表折中点）
9. `attn_2x7x12x3_dt9_off32`（3D `ext=[2,12,7]` INT64，`2.70 µs`，验证高维 `remRows==0` 路径）
10. `public8_u8_9`（5D `ext=[2,4,3,6,5]` INT64，`4.04 µs`，验证未命中回退路径无 I-Cache 回退）

### P1 · Key 9 (`cand_02_key9_inc_seed`) 推荐 10 例
1. `mat_64x128_dt27_off0`（`seedW=8`，`4.40 µs`，2B 高频慢例）
2. `mat_64x128_dt1_off32`（`seedW=8`，`4.32 µs`，非 512B 偏移）
3. `descriptor_5x820_dt9_off0`（`seedW=40, lanes=2`，`4.06 µs`，高除模密度代表）
4. `descriptor_5x820_dt9_off32`（`seedW=40, lanes=2`，`3.96 µs`）
5. `mat_64x64_dt0_off0`（`seedW=8`，`3.14 µs`，FP32 代表）
6. `mat_32x64_dt9_off0`（`seedW=8, lanes=2`，`3.12 µs`）
7. `public4_u8_9`（3D `ext=[3,4,5]`，`seedW=40`，`2.89 µs`，多轴进位）
8. `public2_u8_9`（3D `ext=[2,3,4]`，`seedW=40`，`2.70 µs`，公开点回归监测）
9. `mat_32x64_dt0_off0`（`seedW=8`，`2.68 µs`）
10. `mat_64x64_dt27_off32`（`seedW=8`，`2.59 µs`，小延迟冷态灵敏度监测）

### P2 · Key 10 (`cand_03_key10_byte_gather`) 推荐 10 例
1. `descriptor_5x820_dt4_off0`（`4100 B`，5 分块 + 4B 尾块，`6.16 µs`，核心目标）
2. `descriptor_5x819_dt4_off0`（`4095 B`，4 分块 + 1023B 奇尾，`6.12 µs`，核心目标）
3. `descriptor_5x820_dt4_off32`（`4100 B` off32，`6.06 µs`）
4. `descriptor_5x819_dt4_off32`（`4095 B` off32，`6.05 µs`）
5. `nhwc_c24_p3_dt4_off32`（`3696 B` 3D，`5.94 µs`，4 分块复用）
6. `nhwc_c12_p3_dt4_off0`（`1848 B` 3D，`3.90 µs`，2 分块复用）
7. `perm_3x4x5x17_dt4_off32`（`1020 B` 4D，`3.44 µs`，单分块首轴折叠 + DMA 重叠）
8. `public8_u1_4`（`720 B` 5D，`3.30 µs`，公开点高维回归）
9. `perm_2x3x4x5x7_dt4_off0`（`840 B` 5D，`3.27 µs`）
10. `nhwc_c3_p2_dt4_off0`（`462 B` 3D，`run=3` 奇步长，`3.08 µs`，验证非 `foldFirst` 场景）
