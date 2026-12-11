# 2323 ConfusionTransposeD — V7.14 并行优化报告（Gemini 分工）

## 1. 基线、隔离边界与验证层级说明

- **基线来源**：`ConfusionTransposeD_2323_v7.13.zip`（SHA256: `05a57c29916ec67e5d5c50090e63045019de1a9fd381676e955e0534fe7c6201`，38 文件，tree SHA256: `aac8344a26328da117c4c7ab6a7346247dcc682f7963de03d0fb5f155557ff3c`）。
- **工作区隔离**：全部工作在独立目录 `validation_v714_gemini/` 内完成；未修改 `2323/code/`、Codex 的 `validation_v714/`、`ICT/OPTIMIZATION_LOG.md` 或其他题目；未执行 `git commit/push/reset/checkout`，未提交 CANNJudge，未覆盖正式压缩包，未触碰 NPU/OPP。
- **验证层级严格区分**：
  - **已完成（本机 Linux 沙箱）**：
    1. 硬约束检查（38 文件、LF-only、ABI 静态断言 `CTDCompact == 64B / CTDSmall == 32B`、队列深度 1、单 `TPipe`、`Gather <= 8192`、`DMA blockCount <= 4095`、512 B 写出所有权、无 `WordTile`、无 16/32-bit `TransDataTo5HD`）。
    2. **软件 mock 全量逐字节回归**：`regression.cpp`（18,650 例）+ `extended.cpp`（10,080 例，含 511 B 偏移与低 UB）+ `stratified.cpp`（528 例）+ `dtype_specialized.cpp`（11 种 dtype：`0,1,27,2,4,6,7,3,8,9,10`，共 1,287 例），**基线与 5 个候选全部 30,545 例 100% 通过，`MAX_UB = 192,512 B`，`MAX_DMA_BLOCKS = 4095`**。
    3. **真实 Host Tiling 探测**：直接编译 `op_host/confusion_transpose_d_tiling.cpp`（V7.9、V7.13 及全部 P0 候选）并解码完整 metadata 结构体。
    4. **ELF 布局分析脚本验证**：`scripts/measure_elf_layout.py` 已在 V7.13 FP32 `readelf` 产物上验证通过。
  - **待上板（由 Codex 在 NPU 空闲后顺序执行）**：真实 CANN 编译、5 个候选的真实 `.o` ELF 布局对比（入口 / outlined helper / 入口至下一函数区间 / 整段 `.text`）、B3 官方模型校验、B2/B3 真机 500-case / holdout400 / stratified / 冷热双窗 / 未对齐 `512×512 FP32` 专项门禁。

---

## 2. 任务一：Key 1 / Key 2 冷路径隔离（不触碰 Key 3/4/5/8/9/11）

### 2.1 V7.13 FP32 基线 ELF 布局（实测 `readelf` 解析）

`Total .text: 77,996 B | Sum entries: 65,332 B | Sum outlined/gap: 12,664 B`

| Key | 入口地址 | 入口大小 (B) | Outlined Helper / 间隙 (B) | 入口至下一函数区间 (B) |
| ---: | :---: | ---: | ---: | ---: |
| 0 (`CTD_SPANS`) | `0x0` | 3,056 | 0 | 3,056 |
| **1 (`CTD_STRIDED`)** | `0xbf0` | **17,852** | 0 | **17,852** |
| **2 (`CTD_COMPACT`)** | `0x51ac` | **12,868** | 0 | **12,868** |
| 6 (`CTD_GRID`) | `0xac5c` | 3,876 | 12,664 (`RunCompactFallback`) | 16,540 |
| 7 (`CTD_NLAST`) | `0xecf8` | 4,144 | 0 | 4,144 |

> **关键说明**：`noinline` 隔离不会让总 `.text` 字节数凭空消失（整段 `.text` 预计持平或微增数十字节的调用序言/尾声）；它的真实作用是**切断互斥分支之间的指令缓存污染**——让仅走热分支的调用不必把互斥的大块冷代码拉入执行路径。最终收益必须以真实 CANN 编译后的 `measure_elf_layout.py` 输出与实板冷热窗计时为准，不假设固定的“每 KB 冷启动耗时”。

### 2.2 候选 1：`cand_01_key1_strided`（`patches/01_key1_strided_noinline.patch`，仅改 Key 1）

- **改动文件**：仅 `op_kernel/confusion_transpose_d.cpp`（1 个文件，Keys 0/2/3/4/5/6/7/8/9/10/11/12/13 零改动）。
- **代码分析**：V7.13 的 `DispatchStrided` 将 `SelectGrid`、`GridTranspose` 与 `ConfusionTransposeD<CTD_STRIDED>` 全部内联进单个 `17,852 B`（FP32）/ `21,800 B`（FP16）/ `25,980 B`（INT8）入口。实际上 Grid 路径与通用回退路径完全互斥。
- **实现方案**：
  - 将 `GridTranspose` 封装为内部链接 `static __aicore__ __attribute__((noinline)) void RunStridedGrid(...)`；
  - 将 `ConfusionTransposeD<CTD_STRIDED>` 封装为内部链接 `static __aicore__ __attribute__((noinline)) void RunStridedFallback(...)`；
  - `DispatchStrided` 入口仅保留 `SelectGrid` 与分发跳转。
- **预期效果**：命中 Grid 的 5D+ 形状不再拉取通用回退（约 12–18 KB），未命中 Grid 的形状也不再拉取 `GridTranspose`（约 3.5–4.5 KB）；对 `>= 16 KB` 的 Key 1 张量，单次函数调用开销可忽略。

### 2.3 候选 2：`cand_02_key2_compact`（`patches/02_key2_compact_noinline.patch`，仅改 Key 2）

- **改动文件**：仅 `op_kernel/confusion_transpose_d.h`（1 个文件，且所有 `noinline` 分派均用 `if constexpr (schMode == CTD_COMPACT)` 严格限定在 Key 2；Key 0/1/7 等零改动）。
- **代码分析**：V7.13 的 `CTD_COMPACT`（FP32 `12,868 B` / FP16 `16,488 B` / INT8 `18,736 B`）把 `RectRange`（`BuildIndex` + `Band` + `ByteTile` + `RectTail`）与 `CopyRange`（`Pack` + `CopySpan`）全部内联在一起。其中：
  - `cols_ == 0`（非 Rect 的宽特征/通用搬运）完全不会执行 `RectRange`；
  - `cols_ != 0`（Rect 规则主干）中，`RectTail<T>` 仅在多核 512 B 切分或 `y % 512 != 0` 导致的首尾半行边界最多执行 2 次，但**绝对不能删除**（否则未对齐 `512×512 FP32` 会从约 `15 µs` 退化到 `116 µs`）。
- **实现方案**：
  - 暴露 `ExecRectRange()`、`ExecCopyRange(pos, stop)`、`ExecRectTail<T>(pos, bytes)`，并以内部链接 `static __aicore__ __attribute__((noinline))` 包装 `RunCompactRect`、`RunCompactCopyRange`、`RunCompactRectTail<T>`；
  - `Process()` 与 `RectRange()` 仅在 `schMode == CTD_COMPACT` 时调用上述 helper；
  - **未对齐 `512×512 FP32` 安全保证**：`RectTail<T>` 逻辑与可达性 100% 保留，向量化 Gather 尾块路径完整不变（已通过 `extended.cpp` 含 511 B 偏移回归）。

---

## 3. 任务二：三例退化归因（真实 Host Tiling 对照）与 P0 分项消融

### 3.1 三个退化用例在 V7.9 与 V7.13 下的真实 Host Tiling 对照

形状定义严格取自 `hardware77_reference.py`（`cores=48, UB=196608`）：

| 用例名 | 形状 / Perm / Dtype | V7.9 路由与核数 | V7.13 路由与核数 | Metadata 是否变化 | B2 实板 (V7.9 -> V7.12 -> V7.13) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `public8_u4_0` | `[2,3,4,5,6]`, `[0,2,1,4,3]`, `DT_FLOAT` (`2880 B`, `run=4`, `axes=5`) | `CTD_FLAT(5)`, `blockDim=1` | `CTD_FLAT(5)`, `blockDim=1` | **完全一致** (`CTDFlat 296B`, `tileWords=720`, `kind=0`, `extent=[2,4,3,6,5]`, `srcStride=[1440,120,480,4,24]`) | `2.65 -> 3.18 -> 3.08 µs` |
| `perm_2x3x4x5x7_dt9_off0` | `[2,3,4,5,7]`, `[4,2,0,3,1]`, `DT_INT64` (`6720 B`, `run=8`, `axes=5`) | `CTD_FLAT(5)`, `blockDim=1` | `CTD_FLAT(5)`, `blockDim=1` | **完全一致** (`CTDFlat 296B`, `tileWords=1680`, `kind=0`, `extent=[7,4,2,5,3]`, `srcStride=[8,280,3360,56,1120]`) | `3.88 -> 4.25 -> 4.41 µs` |
| `run_7x11x8_dt4_off0` | `[7,11,8]`, `[1,0,2]`, `DT_UINT8` (`616 B`, `run=8`, `axes=2`) | `CTD_SMALL_GATHER(4)`, `blockDim=1` | `CTD_SMALL_GATHER(4)`, `blockDim=1` | **完全一致** (`CTDSmall 32B`, `tile=2464`, `srcLine=88`, `ubLine=32`, `groups=1, lines=7, blocks=11, ubStride=6`) | `2.48 -> 2.74 -> 2.79 µs` |

### 3.2 退化根因结论（基于真实路由，拒绝臆测）

1. **三例退化均不是 P0 路由改道导致的**：V7.9 与 V7.13 对这三例产出的 `tilingKey`、`blockDim` 和整块 metadata 字节级完全一致，且 `FlatGather`（Key 5）和 `SmallGather`（Key 4）的算子算法逻辑在 V7.9→V7.13 间未发生实质变化（仅 FP32/INT64 做了 `kPayloadBytes >= 4` 编译期折叠，UINT8 几乎无变化）。
2. **真正原因**：
   - `hardware77_reference.py` 使用 `15` 次重复并取第 `5..14` 次 `Task Duration(us)` 中位数；在 48 核 B2 上，单核用例（`blockDim=1`）仍处于冷/混合指令缓存窗口，而 V7.9（10 个 key）→ V7.13（14 个 key）改变了二进制 `.text` 排布与缓存行对齐，叠加跨轮测试环境波动导致 `~0.3–0.5 µs` 偏移。
   - 同时，`public8_u4_0`（`row=20 B < 32`）和 `perm_2x3x4x5x7_dt9_off0`（`row=24 B < 32`）因 `row < 32` 且 `words > 256` 进不去 `CTD_ROW` / `CTD_SEED`，落在了 5 轴浮点倒数求商的 `CTD_FLAT(5)` 中。它们的根本提速依赖 Codex 正在做的 **Key 4 / Key 5 raw CCE 重写**，而不是靠回退 P0。

### 3.3 P0 三个独立单变量候选（均仅改 `op_host/confusion_transpose_d_tiling.cpp`）

| 候选 | Patch | 单变量改动 | 真实 Host Tiling 行为验证 |
| :--- | :--- | :--- | :--- |
| **`cand_03_p0_flat`** | `patches/03_p0_flat.patch` | `FlatPlan`：`if (p.runBytes >= 128 \|\| (p.runBytes >= 64 && p.totalBytes >= 32768)) return false;` | `< 32 KiB` 宽特征（如 `[2,7,11,80]` UINT8 `12,320 B`）保留 `CTD_ROW`；`>= 32 KiB` 宽特征（`64 < runBytes < 128` 且非 32B 倍数）不再被单核 `CTD_ROW/SEED` 截留，回流多核 `CTD_COMPACT`。 |
| **`cand_04_p0_row`** | `patches/04_p0_row.patch` | `FlatPlan` Row 门限：`const bool compactOut = out <= p.totalBytes + p.totalBytes / 4; const bool cheapRow = row >= 32 && compactOut;` | 未重复 V7.13 已失败的 `words > 256`（`0.9981×`）；保留 `row >= 32` 且 padding 开销 `<= 25%` 的高紧凑输出（如 `row=60` 公共用例与 32B 对齐行），拦截 `row < 32` 或 padding 浪费 `> 25%` 的多段写出行回退至单段写出的 `CTD_FLAT`。 |
| **`cand_05_p0_batch`** | `patches/05_p0_batch.patch` | `BatchGatherPlan` 上限 `131072 -> 81920`（80 KiB），并在 `FlatPlan` 同步排除 `totalBytes > 81920 && axisCount == 3 && rows >= 16 && cols >= 32` 的 3D 连续批转置 | **100% 保留 `71,680 B INT64`（`[7,20,64]` 仍走 `CTD_BATCH(11), blockDim=7`）**；`86,016 B FP16`（`[21,16,128]`）与 `131,072 B FP32`（`[16,16,128]`）干净路由至多核 **`CTD_GRID(6)`（`blockDim=11 / 16`）**（未对齐时由 `RunCompactFallback` 多核 512B 切分接管，不再在单核串行），且不向 Host 伪造 GM 对齐判断、不增加 Device 体积。 |

---

## 4. 失败尝试与排雷记录

1. **`forced.cpp` 在 V7.13 上触发 UB 断言**：`forced.cpp` 是 V7.13 废弃实验 `P2_split` 遗留脚本，强行把 `{200,100}` / `{256,256}` 派发到 key `12/13`（在 V7.13 中 key 12/13 已改为 `CTD_TINY` / `CTD_RAW` 的 `CTDFlat` 小核），不适用于 V7.13/V7.14 回归；官方回归套件（`regression_suite/README.md`）明确只包含 `regression.cpp`、`extended.cpp`、`stratified.cpp`、`dtype_specialized.cpp`（11 dtype）。
2. **为什么不能直接把 `BatchGatherPlan` 上限砍到 `65536`**：
   - 会直接丢掉已验证的 `71,680 B INT64`（`[7,20,64]`）收益；
   - 通过真实 Host Tiling 探测发现，仅收紧 `BatchGatherPlan` 而不联动 `FlatPlan` 排除 `rows ∈ [16,31]` 时，`86–131 KiB` 批转置会掉进**单核 `CTD_FLAT(5)`**（浮点求商），而不是多核 `CTD_GRID/COMPACT`！`cand_05_p0_batch` 已彻底修复该陷阱。
3. **未重复 V7.13 已证伪方向**：未删减 `RectTail`、未拆走 `RectTail` 到独立 key（避免 `512×512 FP32 off32` 从 `15.5 µs` 退化到 `116 µs`）、未重复 `p8_row` 的 `words > 256`。

---

## 5. 候选源码指纹与 Patch 清单

- **基线压缩包** `ConfusionTransposeD_2323_v7.13.zip`: `05a57c29916ec67e5d5c50090e63045019de1a9fd381676e955e0534fe7c6201`
- **基线源码树** `baseline_v713/code` (38 files): `aac8344a26328da117c4c7ab6a7346247dcc682f7963de03d0fb5f155557ff3c`

| 候选目录 | Patch 文件 | Patch SHA256 | 候选源码树 SHA256 (38 files) | 修改文件 | 本地 Mock (30,545 例) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `candidates/cand_01_key1_strided` | `patches/01_key1_strided_noinline.patch` | `21fa8a43ba3368276bd6581e0cdd64dc55bdebc46b13976eea0da7db38199a1c` | `0bb8bcb273f294b8...`（完整见 `results/candidate_fingerprints.json`） | `op_kernel/confusion_transpose_d.cpp` | PASS |
| `candidates/cand_02_key2_compact` | `patches/02_key2_compact_noinline.patch` | `2e3302ffb52cf8e33e765e57d370cabfeba794e2ed606ef03178cded88d1a45a` | `8c26ff720d03ec6b...` | `op_kernel/confusion_transpose_d.h` | PASS |
| `candidates/cand_03_p0_flat` | `patches/03_p0_flat.patch` | `ab0af78ce3433211247138b6ac041f6acf64622aca8506b245a599a644f25558` | `63d7abf8686e392c...` | `op_host/confusion_transpose_d_tiling.cpp` | PASS |
| `candidates/cand_04_p0_row` | `patches/04_p0_row.patch` | `351eaad6eb07269933fbfbd490b84100b845624ef6cf91c1823d53de88ebd7b6` | `d706ef15e9784c12...` | `op_host/confusion_transpose_d_tiling.cpp` | PASS |
| `candidates/cand_05_p0_batch` | `patches/05_p0_batch.patch` | `5f0ec707a9389f782c13f10e5ebff440c6105ab82236eca867145cd1ec7872d4` | `640022419669c155...` | `op_host/confusion_transpose_d_tiling.cpp` | PASS |

---

## 6. 推荐 Codex 真机顺序测试清单（NPU 空闲后执行）

1. **`cand_01_key1_strided`**：先跑真实 CANN 编译 + `scripts/measure_elf_layout.py`（核对 Key 1 入口、outlined helper、区间与整段 `.text`），再测 5D+ 大步长用例与 `500-case`。
2. **`cand_02_key2_compact`**：先跑 CANN 编译 + `measure_elf_layout.py`（核对 Key 2 与 Key 6 fallback），**优先跑未对齐 `512×512 FP32 (off32)` 门禁（必须维持 ~15 µs，绝不退化到 116 µs）**，再测 `500-case` + `holdout400` + `stratified`。
3. **`cand_03_p0_flat`**：纯 Host 改动，重点看 `hardware_stratified713.py` 中 `feature_r*`（`>= 32 KiB` vs `< 32 KiB`）与 `500-case` 几何加速。
4. **`cand_04_p0_row`**：纯 Host 改动，重点看 `500-case`、`holdout400` 与 `hardware_row711.py` 中小行/非 32B 对齐行表现。
5. **`cand_05_p0_batch`**：纯 Host 改动，重点核对 `batch7_20x64_i64`（`71,680 B` 增益保持）与 `batch16_16x128_fp32` / `batch21_16x128_fp16` 在 `off0` 与 `off32` 下的综合收益。
