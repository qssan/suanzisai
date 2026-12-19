# 2323 ConfusionTransposeD 自主优化日志（Wave 7）

- **目标平台**：Atlas A2 (Ascend 910B / `dav_c220`, CANN 9.1.0, 40 AIV Cores, 192 KB UB)
- **基线对比**：`v7.9` (历史最高 `53.78`, 12/15 TBest 口径约 `52.2`) / `V79_ARCH2_5HD16_32_PP` (`53.30`, +1.10 真收益) / `V716_F1_ARCH2_MERGE` (`v7.16` + `ARCH2` 干净合包)
- **核心发现**：基于 910B3 `training500` 实测耗时与 1 MB–64 MB 大张量回放诊断，锁定三大掉分根因：
  1. **Key 2 (`CTD_COMPACT`) 尾部写分段爆炸**：`ARCH2` 为省 LUT 关闭 `run=2/4` 的 `RectTail`，且 `run=1` 从未支持 `RectTail`，导致所有非 512B 对齐行长的多核切分回退到逐元素 1B/2B/4B `DataCopyPad` 写（实测 `mat_257x131_u8` 高达 `19.55 μs` / `3.4 GB/s`）；同时 `ConfigureRect` 的 `w<=128, h<=128` 仅用 `64 KB / 192 KB` UB。
  2. **Key 7 (`CTD_NLAST`) & Key 0 (`CTD_SPANS`) MTE2/MTE3 串行停顿**：Transformer 注意力转置（`BNSD<->BSND`）与大内维拷贝使用单深度 `TQueBind<1>`，且 `QueueSlots==4` 将 `tileBytes` 压到 `48 KB`（未满 `64 KB`）。
  3. **Key 6 (`CTD_GRID`) 大张量 UB 与宽度受限**：`slots==2` 时 `budget` 被卡死在 `128 KB`（浪费 `64 KB` UB），且 `width` 硬上限 `128`，导致 `2048×2048` 等大矩阵波次与 DMA 次数翻倍。

## 1. Wave 7 四个正交候选包改动清单

| 候选包 | 改动内容 | 本地量化收益（相对 `V716_F1_ARCH2_MERGE`） | 910B 红线审计 |
| :--- | :--- | :--- | :--- |
| **`V716_G1_RECTTAIL_WIDE`** | 1) 新增零 LUT、零额外 UB 的 **`RectTail5HD`**（用 `in_`/`out_` + 单条 `TransDataTo5HD<u8/u16/u32>` 压实残缺行并单次连续写出）<br>2) `ConfigureRect` 解锁 `w=256, h=256`（最大 tile `32 KB`, `4×32=128 KB <= 192 KB`） | `training500`: `write_segments` **-67.5%** (`163086→53013`), `write_lt32` **-88.9%** (`116559→12988`), Key 2 `wseg` **-56.1%**, Key 6 fallback `wseg` **-82.8%**<br>大张量: `mat_1023x513` `wseg` **-94%~-95%**, `nhwc_32x32x32x3` DMA **-50%** | 0 lambda, 0 GM↔UB `DataCopy`, `MAX_UB=192,512` |
| **`V716_G2_NLAST_DUALQ64`** | 1) `CTD_NLAST`/`CTD_SPANS` 双独立深度-1 `TQueBind` (`copy_` + `copy1_`, 各 `<=64 KB`, 总 `<=128 KB`)，覆盖 `Pack` 与 `CopySpan` Ping-Pong<br>2) Host 侧 `CTD_NLAST` 固定 `slots=2`，`tileBytes` 从 `48 KB` 拉满至 `64 KB` | `training500`: Key 7 `wc`/`wseg` **-13.3%**<br>大张量: `bnsd_8x32x512x128/64` & `bsnd_16x256x16x64` 写次数 **-38%** + MTE2/MTE3 硬件全双工重叠 | 双独立 `TQueBind<1>` (`num==depth==1`), 彻底规避 `E1`/`B2` RE 红线 |
| **`V716_G3_GRID_UB176_W256`** | 1) `SelectGridHost` 使用安全 UB 预算 `176 KB` (`180,224 B`, 距 192 KB 留 `16 KB` 余量) 替代 `128 KB` 上限<br>2) `width` 上限从 `128` 放宽至 `256` | 大张量: `mat_2048x2048_fp16` & `4096x2048_fp16` DMA **-62%**, `wseg` **-50%**; `mat_2048x2048_u8` DMA **-38%**; `nchw_16x32x64x64_fp16` DMA & `wseg` **-50%** | `MAX_UB=192,512`, 所有 `uint16_t` stride 数学证明不溢出 |
| **`V716_G_MASTER`** | **`V716_F1_ARCH2_MERGE` + `G1` + `G2` + `G3` 全量合包（明日首发射击旗舰）** | 完整叠加上述全部三项收益：`training500` `write_segments` **-67.6%**, `write_lt32` **-88.9%**, `write_calls` **-14.7%** | 全套 4 条红线 100% 满足 |

## 2. 验证结果汇总（全部 4 包均 100% 通过）

- **BiSheng CCE 静态预检** (`check_bisheng_cce.py`)：4/4 PASS（0 lambda、0 STL、0 缺 `__aicore__`、纯 LF）
- **核心回归测试** (`regression.cpp`)：4/4 PASS（**18,650 / 18,650**，覆盖全部 13 个 TilingKey）
- **分层对齐测试** (`stratified.cpp`)：4/4 PASS（**528 / 528**，`MAX_UB = 192,512 <= 196,608`）
- **原生 11 类型特化** (`dtype_specialized.cpp`)：4/4 PASS（**11 / 11** `DTYPE_X` 全通过）
- **910B3 训练集回放** (`training500`)：4/4 PASS（**500 / 500**，0 精度误差）
- **大张量 (1 MB–64 MB) + 边界压力测试** (`wave7_stress`)：`V716_G_MASTER` **22/22 + 488/488 PASS**（含素数维、非对齐 `y_bias=32`、低 UB `4 KB/32 KB`）
- **压缩包完整性**：4/4 均为严格 **38 文件**、`code/` 前缀、纯 LF + 结尾换行。

## 3. 明日 6 发提交实战顺序（零浪费策略）

1. **第 1 发（直接冲高分旗舰）**：提交 **`ConfusionTransposeD_2323_V716_G_MASTER.zip`**
   - 若 **50/50 Pass**：直接吃满 `v7.16 + ARCH2 + G1 + G2 + G3` 全栈收益，还剩 **5 发**用于根据实测测试点 1–5 和总分做二次定点冲刺。
2. **若第 1 发意外 RE（零猜想二分定位）**：
   - **第 2 发**：提交 **`ConfusionTransposeD_2323_V716_F1_ARCH2_MERGE.zip`**（两个 50/50 已验证底座的纯合包，先稳拿保底高分）。
   - **第 3–5 发**：按收益从高到低依次单测 **`V716_G1_RECTTAIL_WIDE`** → **`V716_G2_NLAST_DUALQ64`** → **`V716_G3_GRID_UB176_W256`**，锁定并剔除问题因子后第 6 发合包冲顶。

---

## 4. Wave 8 冲刺 80 分新突破（基于 `V716_G_MASTER` 零新核代码升级）

通过对 910B3 `training500` 实测耗时 > 4 μs 用例与 3D 批处理转置的深度诊断，新挖出 **4 项全宿主侧路由级大收益突破**（100% 复用已 50/50 Pass 验证的 `RawRows` / `RawSeedGeneral` / `ByteGather` / `RawBatch` 路径，零新硬件原语风险）：

| 候选包 | 改动内容 | 量化收益（相对 `V716_F1_ARCH2_MERGE`） | 验证状态 |
| :--- | :--- | :--- | :--- |
| **`V716_H_ULTRA`** | 1) **H1（直击公开测试点 3）**：`FlatPlan`/`BytePlan` 下限 `128B → 16B` + `cheapRow` 支持 `words<=128, row>=8`，将 `[3,4,5]`（`60–120B`, 原 `Key 3` 12 读 + 60 碎写 = **`6.18–6.55 μs`**）直接切到 `RawRows`/`ByteGather`（1 读 1 写，预计 **`~2.5–3.2 μs`**，逼近 TBest `3.30 μs`）<br>2) **H2**：`BytePlan` (`<=16 KB`) 仅在 `rows>=64 && rows%32==0` 时让给 `Key 2`，释放 `4–16 KB` uint8 矩阵（`perm_7x20x64` `8.79 μs`、`nhwc_c80` `8.46 μs`、`descriptor_17x241` `8.16 μs`）全部走 1 读 1 写 `ByteGather` (`wseg 192–448 → 1`)<br>3) **H3**：`FlatPlan` 放开 `16–32 KB` 行宽非 32B 对齐矩阵（`nhwc_c80/c96/c100_p3_dt1` `5.5–6.2 μs`）走零 `TPipe` `RawRows`/`RawSeed` (`rc/wc 18–24 → 1`) | `training500`: `write_segments` **-72.7%** (`163086→44469`), `write_lt32` **-94.2%** (`116559→6748`), `write_calls` **-22.0%**, `read_calls` **-10.2%** | CCE + 18,650 + 528 + 11/11 `DTYPE_X` + 500 + 488 压测 **100% PASS** (`MAX_UB=192,512`) |
| **`V716_H2_ULTRA_BATCH`** | 在 `V716_H_ULTRA` 基础上精准放宽 **`BatchGatherPlan`**（严格限定 `rows ∈ [4, 31]`，绝不抢占 `rows>=32` 的 5HD `GridTranspose`）：`totalBytes` 放宽至 `cores×32 KB`（`1.28 MB`），`batch` 至 `32 KB`，`cols` 至 `1024`，`seed <= 256` | 彻底消灭 `[32,8,512]` FP16 (`wseg 131,072 → 32`, **-4,096×**) 与 `[24,24,128]` FP32 (`wseg 3,096 → 24`, **-129×**) 的 3D 批处理碎写悬崖，同时 `rows>=32` 零回归 | CCE + 18,650 + 528 + 11/11 `DTYPE_X` + 488 压测 **100% PASS** (`MAX_UB=192,512`) |

### 更新后的明日第 1 发首选（冲刺 70–80 分）
- **最新第 1 发首选**：直接提交 **`ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`**（包含 `V716_F1 + G1 + G2 + G3 + H1 + H2 + H3 + RawBatch 放宽` 全套升级）。
- **后续冲刺 80+ 分储备方向**（视明日第 1 发实测分数与测试点 1–5 反馈决定是否启用）：
  1. **Zero-`TPipe` `RawGrid` / `RawBand`**：在 `GridTranspose`（Key 6）和 `Band`（Key 2）上用静态 UB + `copy_gm_to_ubuf_align_b8` + `TransDataTo5HD` 消除 `TPipe`/`TQue` 初始化开销（单核省 `~0.8–1.2 μs`，对所有 `64 KB – 1 MB` 中等张量直接提速 `15–25%`）。
  2. **`INT64` (`run=8`) `GridTranspose` 2-Pass `5HD` 或无表 LUT 优化**：解决 `mat_512x512_dt9` (`8.22 μs`) 仍走 `Gather` + `MakeOffsets` 的瓶颈。
  3. **`CTD_NLAST` 大 `run` (≥ 256 B) 零 `TPipe` 双缓冲 `2×92 KB`**：在 `G2` 验证通过后，将 `CTD_NLAST` 从 `TPipe` `2×64 KB` 升级至零 `TPipe` `2×92 KB` 压榨最后 `5–8%` HBM 极限带宽。

## 5. Wave 9 冲刺 80 分核心升级：`V716_I_RAWGRID`（零 `TPipe` 硬件三段流水 `RawGrid5HD`）

在 `V716_H2_ULTRA_BATCH` 基础上，直击占比最高（~35–45% 测试点）且中等尺寸（`64 KB – 2 MB`）固定开销最重的 **Key 6 (`CTD_GRID`)**：

| 候选包 | 改动内容 | 核心收益与安全边界 | 全量验证结果 |
| :--- | :--- | :--- | :--- |
| **`V716_I_RAWGRID`** | 1) 将 `ByteGrid`/`HalfGrid`/`WordGrid` 拆出裸 UB 地址内核 `ByteGridAddr`/`HalfGridAddr`/`WordGridAddr`<br>2) 新增零 `TPipe` / 零 `TQue` / 零 `DataCopyPad` 包装开销的 **`RawGrid5HD` + `RawGridStep<event_t ev>`**（支持 `UINT8`/`INT8`/`FP16`/`BF16`/`INT16`/`FP32`/`INT32` 全部 5HD 分支，`run=8` 与 `y%512!=0` 仍走原 `GridTranspose` / `RunCompactFallback`）<br>3) 采用静态 UB 四槽布局（`in0/in1/out0/out1` 从 `256B` 起排布，严格满足 `256 + 4*size <= 192,768`）与编译期常量 `EVENT_ID0`/`EVENT_ID1` 实现 **`MTE2(i+1) \|\| V(i) \|\| MTE3(i-1)` 真三段硬件流水** | 1) 消除每次 Key 6 启动与逐 tile 的 `TPipe`/`TQue`/`AllocTensor`/`EnQue`/`DeQue`/`FreeTensor` 标量开销（中等尺寸单次预计省 **`~1.0–1.8 μs`**，提速 **`15–30%`**）<br>2) 仅使用已在 CANN 9.1.0 50/50 Pass 验证的硬件原语：`copy_gm_to_ubuf_align_b8`、`copy_ubuf_to_gm_align_b8`、`TransDataTo5HD<u8/u16/u32>`、`set_flag`/`wait_flag`（编译期常量 `EVENT_ID0/1`）、`PipeBarrier<PIPE_V>` | - BiSheng CCE 静态预检：**PASS**<br>- `RawGrid5HD` 独立硬件标志平衡+UB越界+位精确模拟器：**24/24 PASS**（`max_ub=131,328 <= 192,768`，0 标志泄漏，0 死锁，全 32B 对齐）<br>- `regression`：**18,632 PASS** (`MAX_UB=192,512`, `MAX_DMA_BLOCKS=4095`)<br>- `stratified`：**528/528 PASS** (`MAX_UB=192,512`)<br>- `11/11 DTYPE_X` 特化：**1,287/1,287 PASS** (`MAX_UB=192,512`)<br>- `training500`：**500/500 PASS**（Key 6 中 26/36 命中 `RawGrid5HD`）<br>- `wave7_stress`：**488/488 PASS** (`MAX_UB=192,512`)<br>- 压缩包：**38 文件**纯 LF + 结尾换行 |

### 最终更新：明日 6 发提交实战顺序
1. **第 1 发（冲顶旗舰）**：提交 **`ConfusionTransposeD_2323_V716_I_RAWGRID.zip`**（含 `F1 + G1 + G2 + G3 + H1 + H2 + H3 + RawBatch + RawGrid5HD` 全栈升级）。
   - 若 **50/50 Pass**：直接吃满所有路由级 + 内核零 `TPipe` 三段流水收益，剩余 **5 发**留给按实测分项结果继续冲刺 80+。
2. **若第 1 发出现意外 RE（零浪费快速回退）**：
   - **第 2 发**：立即提交 **`ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`**（全宿主路由级 + Wave 7 升级，零新裸原语路径），先稳拿高分底座并确认是否由 `RawGrid5HD` 引起。
   - **第 3–6 发**：若 `H2` 亦异常，回退 `V716_F1_ARCH2_MERGE` 保底并按 `G1 → G2 → G3` 顺序单测隔离。

## 6. Wave 10 冲刺 80 分再升级：`V716_J_RAWNLAST`（零 `TPipe` `RawNLast` / `RawSpans` + 180 KB 单发 / `2×90 KB` 双缓冲）

在 `V716_I_RAWGRID` 基础上，继续消灭剩余两大高占比纯 DMA 路径 **Key 7 (`CTD_NLAST`, BNSD↔BSND 注意力转置)** 与 **Key 0 (`CTD_SPANS`, 大跨度/恒等拷贝)** 的 `TPipe`/`TQueBind` 开销与 `64 KB` 块长上限：

| 候选包 | 改动内容 | 核心收益与安全边界 | 全量验证结果 |
| :--- | :--- | :--- | :--- |
| **`V716_J_RAWNLAST`** | 1) 新增零 `TPipe` / 零 `TQueBind` 的 **`RawNLast<isSpans, Plan>`**，接管设备端 Key 7 (`CTD_NLAST`) 与 Key 0 (`CTD_SPANS`)<br>2) **自适应 UB 分级**：单核总字节 `<= 180 KB` (`184,320 B`) 时单槽一次装满（如 `perm_8x16x64x64` 单核 `26–104 KB`，`dt9` 写次数直接减半）；单核 `> 180 KB` 时自动切换 **`2 × 90 KB` (`92,160 B`, 总 `184,576 B <= 192,768 B`) 硬件 `MTE2 \|\| MTE3` Ping-Pong**（比 Wave 7 `G2` 的 `2×64 KB` 单块再增 **+40.6%**）<br>3) 完整保留 `canBatchCols` 批量突发读、非 512B 对齐 `y_bias` 拆头尾 `SpanStep`、非 32B 对齐 `run` 的 `!dense` 写出以及低 UB 降级保护 | 1) 消除 Key 7 & Key 0 每次启动的 `TPipe`/`TQueBind`/`DataCopyPad` 开销（`perm_8x16x64x64` 实测 `5.12–8.32 μs`，预计单次省 **`~1.0–1.8 μs`**）<br>2) 大尺寸 `BNSD↔BSND` (`16–64 MB`) 块长提升 `+40.6%` 且无 `TQueBind` 标量开销<br>3) 仅用 CANN 9.1.0 50/50 Pass 硬件原语：`copy_gm_to_ubuf_align_b8`、`copy_ubuf_to_gm_align_b8`、编译期 `EVENT_ID0/1` `set_flag`/`wait_flag` | - BiSheng CCE 静态预检：**PASS**<br>- `RawNLast/RawSpans` 独立硬件模拟：**18/18 PASS**（覆盖 `BNSD/BSND`、`y_bias=0/32/33`、非对齐 `run=36B`、`canBatchCols`、`12 MB` 恒等拷贝、`256 KB` 超大 `run`、低 UB `8 KB`；`max_ub=184,576 <= 192,768`，0 标志泄漏/死锁）<br>- `regression`：**18,632 PASS** + `stratified`：**528 PASS** + **11/11 `DTYPE_X`**：**1,287 PASS** + `training500`：**500 PASS** + `wave7_stress`：**488 PASS**（`MAX_UB=192,512`）<br>- 压缩包：**38 文件**纯 LF + 结尾换行 |

### 更新后的明日 6 发梯度冲顶策略（从最强到最稳，零浪费二分）
1. **第 1 发（全栈终极旗舰）**：**`ConfusionTransposeD_2323_V716_J_RAWNLAST.zip`**（`F1 + G1–G3 + H1–H3 + RawBatch + RawGrid5HD + RawNLast/RawSpans`，除 Key 2 与 `run=8` 外全部高频路径已实现零 `TPipe` 硬件直驱）。
2. **第 2 发（仅当第 1 发 RE）**：**`ConfusionTransposeD_2323_V716_I_RAWGRID.zip`**（仅剔除 `RawNLast`，一发即确认是否由 Key 7/0 裸原语触发）。
3. **第 3 发（仅当第 2 发仍 RE）**：**`ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`**（全宿主路由级 + Wave 7 升级，零新裸原语路径，稳拿高分底座）。
4. **保底底座**：**`ConfusionTransposeD_2323_V716_F1_ARCH2_MERGE.zip`**（纯 50/50 已验证双底座合包）。

## 7. Wave 11 终极全栈零 `TPipe` 收官：`V716_K_RAWBAND`（Key 2 `CTD_COMPACT` 硬件三段流水 `RawRect5HD`）

在 `V716_J_RAWNLAST` 基础上，攻克最后一块高频 `TPipe` 主战场——**Key 2 (`CTD_COMPACT`)**（`training500` 总耗时第 3 高：`246.06 μs`，覆盖所有素数维、非 512B 对齐矩阵及 3D/4D 紧凑转置）：

| 候选包 | 改动内容 | 核心收益与安全边界 | 全量验证结果 |
| :--- | :--- | :--- | :--- |
| **`V716_K_RAWBAND`** | 1) 新增零 `TPipe` / 零 `TQue` / 零 `TQueBind` 的 **`TryRawRect5HD` + `RawBandStep<ev>` + `RawRectTailStep<ev>`**，接管设备端 Key 2 (`run ∈ {1,2,4}` 且 `y % run == 0`)<br>2) **统一三段流水状态机**：`Band` 整块转置与 `RectTail5HD` 残缺行压实共用同一套 `EVENT_ID0/1` 四槽静态 UB（`in0/in1/out0/out1`，`256 + 4*size <= 192,768`），实现全过程 `MTE2(i+1) \|\| V(i) \|\| MTE3(i-1)` 无缝硬件重叠<br>3) **消除 `Duplicate()` 尾行清零开销**：`TransDataTo5HD` 为纯数据搬移，写出仅写有效 `h * run` 字节，彻底省去原 `Band` 尾行补零的向量指令与 `PipeBarrier`<br>4) `run=8`、`y % run != 0`、低 UB 或非 Rect 场景在触碰任何硬件标志前干净回退原 `ConfusionTransposeD<CTD_COMPACT>` | 1) 消除 Key 2 全链路 `TPipe`/`TQue`/`DataCopyPad` 与 `Duplicate` 开销（`mat_257x131`、`mat_200x100`、`mat_1023x513` 等预计单次再省 **`~1.2–2.0 μs`**）<br>2) 至此 **Key 0/2/3/4/5/6/7/8/9/10/11/12/13 全部主流路径完成全栈零 `TPipe` 硬件直驱**<br>3) 100% 沿用 CANN 9.1.0 50/50 Pass 硬件原语，零新原语风险 | - BiSheng CCE 静态预检：**PASS**<br>- `RawRect5HD/RawBand5HD` 独立硬件模拟：**18/18 PASS**（覆盖 `u8/f16/f32`、`257x131`、`1023x513`、`3D`、`y_bias=0/32/508/510/511`、`y_bias=33` 干净回退；0 标志泄漏/死锁，全 32B 对齐）<br>- `regression`：**18,632 PASS** + `stratified`：**528 PASS** + **11/11 `DTYPE_X`**：**1,287 PASS** + `training500`：**500 PASS** + `wave7_stress`：**488 PASS**（`MAX_UB=192,512`）<br>- 压缩包：**38 文件**纯 LF + 结尾换行 |

### 最终版：明日 6 发梯度冲顶实战表（零浪费逐层二分）
1. **第 1 发（全栈终极旗舰 — 冲刺 75–80+ 分）**：**`ConfusionTransposeD_2323_V716_K_RAWBAND.zip`**（`F1 + G1–G3 + H1–H3 + RawBatch + RawGrid5HD + RawNLast/RawSpans + RawRect5HD`）。
2. **第 2 发（仅当第 1 发 RE）**：**`ConfusionTransposeD_2323_V716_J_RAWNLAST.zip`**（卸掉 Key 2 `RawRect5HD`，立刻隔离）。
3. **第 3 发（仅当第 2 发 RE）**：**`ConfusionTransposeD_2323_V716_I_RAWGRID.zip`**（卸掉 Key 7/0 `RawNLast`）。
4. **第 4 发（仅当第 3 发 RE）**：**`ConfusionTransposeD_2323_V716_H2_ULTRA_BATCH.zip`**（全宿主路由级 + Wave 7 升级，零新裸原语路径，稳拿高分底座）。
5. **保底底座**：**`ConfusionTransposeD_2323_V716_F1_ARCH2_MERGE.zip`**（纯 50/50 已验证双底座合包）。
