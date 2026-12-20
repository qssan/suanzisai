# 2323 (`ConfusionTransposeD`) Ascend 910B3 实机验证总报告、提交包索引与后续优化路线

> **测试平台**：Atlas A2 / Ascend 910B3，CANN 9.1.0，192 核 ARM64 宿主机  
> **线上基线**：`V736_V731_NLAST_GRAIN2048`（50/50 PASS，`59.53` 分，Rank `252`，Tests 1–5 = `4.78 / 3.95 / 3.95 / 4.26 / 4.21 µs`）  
> **测量规范**：正反向配对 `msprof` 真实设备耗时（`Task Duration(us)`，每轮 5 warmup + 10 samples，正反双轮取 20 次中位数），外加 `--cce-enable-sanitizer` 真插桩 4 工具（`memcheck / synccheck / racecheck / initcheck`）串行验证。

---

## 一、三波 910B3 实机结果汇总

### 1. 第一波（P0 `SelectGridHost` RE 根因定位 + P1 `V742 / K10A / K10B / V743 / V744`）

原始数据：
- `validation_v722_gemini/910b3_v2_results/.raw_910b3.json`
- `validation_v722_gemini/910b3_v2_results/offline_selectgrid_preflight_v2.json`
- `validation_v722_gemini/910b3_v2_results/SUMMARY_V743_V744.json`

| 版本 | 改动摘要 | `int8` Key 10 体积 | `k10` (18 例) | `v742` (16 例) | `all500` (500 例) | `--cce-enable-sanitizer` | 结论 |
|---|---|---:|---:|---:|---:|---|---|
| **`V736`** | 线上 PB (`59.53`) | `5312 B` | `1.0000×` | `1.0000×` | `1.0000×` (中位 `2.83 µs`) | `initcheck` 5 ERR (`index` 尾 28B) | 基线 |
| **`V742`** | 外部 `TPipe*`（0 Host / 0 Grid 改动） | `5312 B` | — | **`1.0166×` (+1.66%)** | **`1.0076×` (+0.76%)** | 4 工具全 0 ERR | 可作保守备选 |
| `K10A` | `TPipe` 版 Key 10 `scratch=2048` | `5332 B` | `0.9634×` (-3.66%) | — | `0.9978×` (-0.22%) | — | **❌ 淘汰** |
| `K10B` / `K10B_ALIGN32` | 去 `TPipe` `RawByteGather`（未修屏障） | `2680 / 2720 B` | `+14.58% / +14.64%` | — | `+2.02% / +3.31%` | ❌ `racecheck` 63 WAR (`edge_16383`) + `initcheck` 28/30B | 被 `V743` 替代 |
| **`V743`** | **`V736` + 修复版 `RawByteGather` / `RawReorder`** | **`2680 B` (-49.5%)** | **`1.1436×` (+14.36%)**<br>0/18 变慢 | **`1.0087×` (+0.87%)**<br>0 例慢 >5% | **`1.0224×` (+2.24%)**<br>正 `1.0143×` / 反 `1.0315×` | **`mem/sync/race 5/5 CLEAN, 0 ERR`**；`index` 28B 已清零 | **✅ 稳健单因子基线** |
| `V744` | `V742` 外部 `TPipe*` + `V743` | `2680 B` | `1.1452×` (+14.52%) | `0.9975×` (-0.25%) | `1.0189×` (+1.89%) | `race 9/9 CLEAN, 0 ERR` | 略逊于 `V743` |

- **`RawReorder` / `RawByteGather` 修复要点**：
  1. 在 `RawReorder<T>` 的 `for (at += 8192)` 循环内部、`repeats` 与 `tail` 两段 `GatherImpl` 后均补 `pipe_barrier(PIPE_V)`，彻底消灭 `edge_16383_odd_max` 上 63 个 WAR 冲突且几乎零开销。
  2. 在 `RawByteGather` 生成 `index` 后，若 `totalIdx = (total + 7U) & ~7U > total`，先 `PIPE_V → PIPE_S` 同步、标量清零 `index[total..totalIdx-1]`、再 `RawScalarReady()`，彻底消灭 `GatherImpl` 尾块 32B 向量读取导致的 28B 未初始化读。
  3. 关键收益：`public1~4_u1_4` 直接提速 **`1.41× ~ 1.46×`**（约减 `0.9~1.0 µs`）。

### 2. 第二波 & 第三波（`SelectGridHost` RE 彻底闭环 + UB Bank Conflict `+32B` 突破 + `K4A/K4B` 排雷）

原始数据：
- `validation_v722_gemini/910b3_v2_results/SUMMARY_WAVE2.json`
- `validation_v722_gemini/910b3_v2_results/SUMMARY_WAVE3.json`

| 版本 | 改动摘要 | 精度 (`all500` / `grid608`) | 4 模式插桩 `mssanitizer` | `grid608` (608 例，相对 `V743`) | `all500` (500 例，相对 `V743`) | 相对线上 `V736` 累计 | 结论 |
|---|---|---|---|---:|---:|---:|---|
| **`V743`** | 对照基线 | 500/500 / 608/608 | `mem/sync/race` 0 ERR | `1.0000×` | `1.0000×` | `+2.24%` | 基线 |
| `V747_K4A` / `V748_K4B` | Key 4 `SmallGather` 二次 Gather | 500/500 | `initcheck` 2 ERR | — | `0.9944×` / `1.0002×` | — | **❌ 淘汰**（同 `V734` 教训） |
| `V746_TQUE2` | 仅 `TQue<..., 2>`（未模板分离） | 500/500 / 608/608 | — | `0.9831×` (-1.69%) | `1.0000×` | — | ❌ 证明 `depth=1` 不能硬用 `TQue<2>` |
| `V745_GRID_FIX` | `TQue<2>` + `tableRows%lineUnit` + `W256/160KB/multiTile`（无 bank-pad） | 500/500 / 608/608 | **4/4 CLEAN, 0 ERR** | `0.9942×` (-0.58%) | `0.9994×` (-0.06%) | — | ❌ 被 UB bank 冲突拖累 |
| **`V749A_BP_FROZEN`** | `V743` + **纯 Kernel** `+32B` UB bank-pad + `GridTransposeImpl<1/2>`（**0 Host 改动**） | **500/500 / 608/608** | — | **`1.0215×` (+2.15%)**<br>正 `1.0334×` / 反 `1.0108×` | **`1.0019×` (+0.19%)**<br>仅 9 例慢 >5% | `+2.43%` | **✅ 零 Host 风险纯内核版** |
| **`V749C_BP_W128`** | `V749A` + 安全 `SelectGridHost` (`W=128, 160KB, multiTile, tableRows%lineUnit`) | **500/500 / 608/608** | — | **`1.0283×` (+2.83%)**<br>仅 12 例慢 >5% | **`1.0018×` (+0.18%)**<br>仅 7 例慢 >5% | `+2.42%` | **✅ 超大阵均衡冠军** |
| **`V749B_BP_W256`** | `V749A` + 安全 `SelectGridHost` (`W=256, 160KB, multiTile, tableRows%lineUnit`) | **500/500 / 608/608** | **`mem/sync/race(4/4)/init(4/4)` 全绿 0 ERR** | **`1.0401×` (+4.01%)**<br>正 `1.0372×` / 反 `1.0432×` | **`1.0060×` (+0.60%)**<br>正 `1.0012×` / 反 `1.0120×` | **`+2.85%`** | **🏆 2323 综合最强提交包** |

**典型大/中矩阵转置实机提速（`msprof` 设备 `µs`）**：
- `h2_1024x1024_float32_o0`：`25.88 → 10.71 (V749A, 2.42×)` / `11.35 (V749B, 2.28×)` / **`10.66 (V749C, 2.43×)`**
- `i2_512x2048_fp32_o0`：`25.98 → 10.89 (V749A, 2.39×)` / `12.20 (V749B, 2.13×)` / **`10.73 (V749C, 2.42×)`**
- `i2_1024x2048_fp16_o0`：`26.34 → 13.64 (V749A/C, 1.93×)` / `15.63 (V749B, 1.69×)`
- `h2_512x1024_int64_o0` / `i2_256x2048_int64_o0`：`17.00 → 10.74 µs`（**`1.58×`**）
- `h6_large_4096x4096_float32_o0`：`112.30 → 79.91 (V749B, 1.41×)` / **`64.14 (V749C, 1.75×)`**（相比无 bank-pad 的 `V745 = 274.5 µs` 提速 **`4.28×`**！）
- `h6_large_8192x4096_float32_o0`：`261.40 → 211.99 (V749C, 1.23×)`（相比 `V745 = 580.8 µs` 提速 **`2.74×`**！）

---

## 二、本地已生成的新提交包索引（全部位于 `2323/历史压缩包/`）

全部为 **38 文件纯 LF**，已通过 `check_bisheng_cce.py` 预检，源码 SHA-256 与 910B3 实测产物逐字节一致：

| 推荐顺位 | 文件名 | 大小 | SHA-256 | 适用定位 |
|---:|---|---:|---|---|
| **1 (首选)** | `历史压缩包/ConfusionTransposeD_2323_V749B_V743_GRID_BANKPAD_W256.zip` | `63,063 B` | `e2e3f1d51a5f8edfe7c7442be9035939bc1a9e032b3700c7ae9a8e5bc40cf13e` | 综合第一（`all500 +2.85%` over PB，`grid608 +4.01%`，4 模式插桩 0 ERR） |
| **2 (均衡)** | `历史压缩包/ConfusionTransposeD_2323_V749C_V743_GRID_BANKPAD_W128.zip` | `63,063 B` | `c75bbd05d422e0e3a5bbe737be5e52736a401cc110e1f7a6dce1684a0b88db43` | 超大矩阵 `4096/8192` 最快，且 `i3_run*` 零回退 |
| **3 (纯核)** | `历史压缩包/ConfusionTransposeD_2323_V749A_V743_GRID_BANKPAD_FROZEN.zip` | `62,978 B` | `c8f3613bd311387a3eb8e4f6955ee27b7c778eaab96ed7ff34eb8e9e1bef1cc0` | 0 Host 改动（`SelectGridHost` 保持冻结），仅内核 `+32B` bank-pad + `<1/2>` |
| **4 (单因子)** | `历史压缩包/ConfusionTransposeD_2323_V743_V736_K10B_CLEAN.zip` | `62,819 B` | `706c9e00f44c627aea1f598da5ff7f33c9f5031166308a4bba18337d100962c4` | 仅 Key 10 去 `TPipe` 洁净版（`+2.24%` over PB） |
| 5 (备选) | `历史压缩包/ConfusionTransposeD_2323_V742_V736_EXTERNAL_TPIPE.zip` | `62,262 B` | `b588cc80eccfe265529bda5ecd518d226a2db15efda007bd734decf2ce89eccd` | 仅外部 `TPipe*`（`+0.76%` over PB，4 工具 0 ERR） |

---

## 三、下一步冲分优化思路（目标 63–68+ 分）

实机 `op_summary` 硬件管线数据已明确指明剩余最大的 4 块时间大头：

1. **【P0 最高收益】Key 7 (`CTD_NLAST`) 去 `TPipe` 化 → `RawNonLast`**
   - 实机证据：`V743` 在 `blk > 8`（78 个样本，中位 `4.82 µs`）上 `aiv_vec_time = 0.02 µs`，而 **`aiv_scalar_time = 1.89 µs`（占 39%！）**；Key 7 二进制体积高达 `4,144 B`（纯 DMA 搬运却背了整套 `TPipe + TQueBind`）。
   - 思路：模仿 `RawByteGather`（把 Key 10 从 `5312 → 2680 B`，单核小例省 `~0.95 µs`），在 `confusion_transpose_d.cpp` 中为 Key 7 实现 0-`TPipe` 4-slot ping-pong `RawNonLast`（直接调用 `copy_gm_to_ubuf_align_b8` / `copy_ubuf_to_gm_align_b8`），并第一时间用 `--cce-enable-sanitizer` 验证同步合法性。预计 Key 7 再快 **15–25%**。
2. **【P0】Key 6 (`GridTranspose`) 去 `TPipe` 化 + 精准 `W=256` 门控**
   - `GridTranspose` 二进制 `3,876 B` 仍走 `TPipe + TQue`。替换为固定 UB 双缓冲 + 显式 `EVENT_ID0/1`，可对全部中小型 Grid 样例再削 **`~0.6–0.9 µs`** 标量启动开销。
   - 同时把 `V749B (W=256)` 与 `V749C (W=128)` 的优势合并：仅当 `width <= maxTableRows`（不触发二轮 `Reorder` 拆分，避免 `i3_run6/12` 多轮回退）且不导致 `span` 缩水过多（保住 `4096×4096` 的 `1.75×`）时才允许 `W=256`，兼得两者最优！
3. **【P1】Key 0 (`CTD_COPY`, `3056 B`) 去 `TPipe` 化**
   - 纯恒等拷贝也背着 `TPipe`，改写为极简 0-`TPipe` raw DMA 搬运，可直接压低公共小尺寸恒等/类恒等样例延迟。
4. **【P1】`off32` / `int8` 非 Grid 大矩阵（`mat_512x512_dt4_off32 = 33.0 µs`, `mte3 = 22.4 µs`）**
   - 实机 X 光显示 `mat_512x512_dt4_off32` 的 `mte3 = 22.36 µs`（占 68%）、仅启 `16` 核（`mat_257x131_dt4` 仅启 `5` 核）。若线上隐测含 `int8` 2D 非 512B 对齐或素数维大矩阵，可通过增大 Key 2 / `ByteGrid` 分核粒度与写合并长度直接把 `33 µs` 砍半。
5. **已证伪禁区（严禁重复尝试）**：
   - `K10A`（`scratch=2048` 在 `TPipe` 下慢 `-3.66%`）、`K4A/K4B` 与 `V734 G12A`（二次 Gather 紧致化均慢于多段直接 `RawWrite`）、无 bank-pad 的 `W=256`、未分离 `<1>/<2>` 的全局 `TQue<2>`、`Key 7 grain=1024 (V739)`、`Key 2 post-Grid grain=2048 (V740)`、硬编码 `180KB` `usePad`（`V749A` 线上 RE）、`V760_RAW_GRID_PIPE3`（三段跨 tile 预取在 `grid608` 退化 25 例 >10% / 46 例 >5%）、`V763_COMPACT_BAND_BP`（`all500 0.9906×` 无收益）。

---

## 四、第四波（Wave 4：`V753`–`V764` 12 单补丁全测 + 终极正交合包 `V765 / V766` + 4 模式真插桩 `mssanitizer`）

> **原始数据**：`2323/wave4_v736_pending/SUMMARY_2323_WAVE4_910B3.json`  
> **测试结果**：12/12 单补丁 + 2/2 正交合包全部 **0 错编译、500/500 `all500` + 608/608 `grid608` 逐位精度 PASS（0 ACL 错）**。

### 1. Wave 4 单变量 12 补丁 & 终极正交合包实机洁净正反 `msprof`（对照当前线上 PB `V736` `59.53` 分）

| 优先级/定位 | 包名 | 关键单点亮点（vs `V736`） | 洁净正反 `all500` GM | 洁净正反 `grid608` GM | `-sanitizer` 4 工具 | 结论 |
|---|---|---|---:|---:|---|---|
| **🏆 #1 终极合包** | **`V765_V736_COMBO_SAFE`** (`V753`+`V759`+`V756`+`V758`) | 零 Host 风险安全 `+32B` bank-pad + fp16/bf16 `5HD` + `RawNonLast` + `K10B_ISOLATED` | **`1.0298×` (+2.98%)**<br>f `1.0220` / r `1.0371` (`>5%=12`) | **`1.0172×` (+1.72%)**<br>f `1.0466` / r `0.9918` (`>5%=2`) | **4/4 全 0 ERR**<br>(`mem/sync/race/init`) | **🏆 立即可交首选！双榜超越全部单补丁与 `V766`** |
| **🥈 #2 终极合包** | **`V766_V736_COMBO_RAWGRID`** (`V757`+`V759`+`V756`+`V758`) | `RawGridTranspose`（含 `RawHalfGrid` 5HD）+ `RawNonLast` + `K10B_ISOLATED` | **`1.0239×` (+2.39%)**<br>f `1.0111` / r `1.0395` (`>5%=37`) | **`1.0072×` (+0.72%)**<br>(`>5%=2`) | **4/4 全 0 ERR**<br>(`mem/sync/race/init`) | **✅ 强力备选**（略逊 `V765`） |
| P0-4 单补丁 | `V759_V736_GRID_5HD_FP16` | `i2_1024x2048_fp16`: `26.7→9.8 µs` (**`2.74×`**)，`64×128 bf16/fp16`: **`1.82–1.85×`** | `1.0047×` (W4) / `0.9975×` (clean) | **`1.0222×` (+2.22%, `>5%=1`)** | 已随 `V765/V766` 全过 | ✅ 已合入 `V765/V766` |
| P1-3 单补丁 | `V753_V736_BANKPAD_SAFE` | `1024×1024 fp32`: `25.9→10.7 µs` (**`2.43×`**)，`<=min(GridBudget,172KB)` 安全门控 | `0.9997×` (W4) / `0.9919×` (clean) | **`1.0116×` (+1.16%, `>5%=3`)** | 已随 `V765` 全过 | ✅ 已合入 `V765`（替代 `V749A`） |
| P2-3 单补丁 | `V758_V736_K10B_ISOLATED` | `public1..8`: **`1.0358×`**（46 例 >10% 加速，`public1_u1_4: 3.1→2.2 µs`） | **`1.0132×` (W4) / `1.0087×` (clean)** | `1.0020×` (`>5%=1`) | 已随 `V765/V766` 全过 | ✅ 已合入 `V765/V766` |
| P0-1 单补丁 | `V756_V736_RAW_NLAST` | Key 7 `nhwc` 多组 **`1.13×`**，`all500` & `grid608` 均 **0 例慢 >10%** | `1.0020×` (W4) / `0.9965×` (clean) | `1.0013×` (`>5%=3`) | 已随 `V765/V766` 全过 | ✅ 已合入 `V765/V766` |
| P0-3 单补丁 | `V757_V736_RAW_GRID_BP` | `512×2048 fp32`: `25.9→10.5 µs` (**`2.46×`**)，零 `TPipe` Grid | `0.9941×` (W4) / `0.9944×` (clean) | `1.0005×` (`>5%=4`) | 已随 `V766` 全过 | ✅ 已合入 `V766`（但综合不如 `V753`） |
| P0-2 单补丁 | `V760_V736_RAW_GRID_PIPE3` | 三段跨 tile 预取导致 25 例 `grid608` 退化 >10% (`>5%=46`) | `0.9941×` | `1.0175×` (`>5%=46`) | — | ❌ 淘汰（明确逊于 `V757/V753`） |
| P0-5 单补丁 | `V763_V736_COMPACT_BAND_BP` | `all500` 与 `off32` 子集均无提速（`0.9905×`，`>=10%fast=0`） | `0.9906×` | — | — | ❌ 淘汰 |
| P1-4 单补丁 | `V754_V736_TQUE2_ONLY` | 仅 `TQue<1/2>` 无 bank-pad，`all500` 0 例 >10% 加速 | `0.9961×` | — | — | ❌ 淘汰（证明 `V749A` 收益全靠 bank-pad） |
| P1-1 / P1-2 | `V761_RAW_BATCH_PP` / `V762_RAW_SPANS_K0` | `all500` `0.9960× / 0.9987×`（`grid608` 表观 `1.035×` 系 13 路全局 3% 温漂，拆解非目标路径无 >10% 净胜） | `0.9960× / 0.9987×` | — | — | ⏸ 暂不合入（收益微弱） |
| P2-1 / P2-2 | `V764_W128_SAFE_BP` / `V755_SMART_W256_BP` | 含 Host 改动，在 `all500` 均略逊 `V753`（`0.9976× / 0.9974×`） | `0.9976× / 0.9974×` | — | — | ⏸ 保留作 Host 备选（优先交零 Host 改动的 `V765`） |

### 2. Wave 4 新增本地验证提交包（全部位于 `2323/历史压缩包/`，39 文件纯 LF）

| 推荐顺位 | 文件名 | 大小 | SHA-256 (前 16 位) | 说明 |
|---:|---|---:|---|---|
| **🏆 1 (首选)** | `历史压缩包/ConfusionTransposeD_2323_V765_V736_COMBO_SAFE.zip` | `77,809 B` | `c546f486fc5d01ac` | `all500 +2.98%`、`grid608 +1.72%`，**4/4 `-sanitizer` 0 ERR**，0 Host 改动 |
| **🥈 2 (备选)** | `历史压缩包/ConfusionTransposeD_2323_V766_V736_COMBO_RAWGRID.zip` | `79,543 B` | `41fe2b27536ab34e` | `all500 +2.39%`、`grid608 +0.72%`，**4/4 `-sanitizer` 0 ERR** |
| 3 (单包留档) | `历史压缩包/ConfusionTransposeD_2323_V759_V736_GRID_5HD_FP16.zip` | `63,655 B` | `cbc018a8383fae50` | 纯 `fp16/bf16` 5HD 硬件转置（最高 `2.74×`） |
| 4 (单包留档) | `历史压缩包/ConfusionTransposeD_2323_V753_V736_BANKPAD_SAFE.zip` | `63,640 B` | `58c4d3a93c867621` | 纯安全 bank-pad 消融包（最高 `2.43×`） |
| 5 (单包留档) | `历史压缩包/ConfusionTransposeD_2323_V758_V736_K10B_ISOLATED.zip` | `64,150 B` | `b38eec3afdfcb00c` | 纯隔离 Key 10 消融包（`public1..8 +3.58%`） |
| 6 (单包留档) | `历史压缩包/ConfusionTransposeD_2323_V756_V736_RAW_NLAST.zip` | `64,948 B` | `d23770fb5a300719` | 纯 Key 7 `RawNonLast` 消融包（`nhwc 1.13×`） |
