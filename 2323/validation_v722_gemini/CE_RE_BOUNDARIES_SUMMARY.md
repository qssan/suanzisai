# ConfusionTransposeD (2323) CE / RE 边界全量总结与 Roofline 差距分析

> **目标平台**：Atlas A2（Ascend 910B / `dav_c220`，40 AIV 核，192 KB 物理 UB，CANN 9.1.0，BiSheng CCE）  
> **评测平台**：CANNJudge（50 个测试点，公开 1–5 + 隐藏 6–50，满分 100 分，队伍：南科启明）  
> **当前最高通过基准**：`V730_V727_G10A` — **50/50 PASS，59.02 分**（Rank 265，`2026/12/17 21:58:32`，Tests 1–5：`4.87 / 3.98 / 4.29 / 4.47 / 4.33 µs`）  
> **更新日期**：2026-12-17（覆盖至 `V730` `59.02` 与 `V731`/`V732` 备战包）

---

## 一、全部 CE（Compile Error）边界（6 类，已 100% 根治）

| # | 触发版本 / 题目 | 报错位置与现象 | 根因 | 固化防线 |
|---|---|---|---|---|
| **CE-1** | `2323 v7.5` (2026/12/10) | `auto_gen_confusion_transpose_d_kernel.cpp` 在 `confusion_transpose_d.cpp:348` 模板/花括号解析失败 → `FATBIN` 链接失败 | 设备端代码存在未闭合花括号/模板语法错误 | 提交前强制全分支真机宏编译检查（无 mock） |
| **CE-2** | `2323 v7.7` (2026/12/10) | CANN 9.1.0 `opbuild` (`func.cmake:732`) 报 `confusion_transpose_d_tiling.cpp:262` 缺少 `}` | Host Tiling 语法错误 | 本地 g++ Host Tiling 编译门禁 |
| **CE-3** | `2323 ARCH3_v1`、`2327 v4.2/v4.4` | BiSheng CCE 报 `INFERCHANNEL` 编译失败 | `__aicore__` 函数内使用 C++11 Lambda 会被 BiSheng CCE 编成 `__host__`，设备端无法调用 | `tools/check_bisheng_cce.py` 强制禁止 `__aicore__` 内 Lambda（上线后全线 0 CE） |
| **CE-4** | `2327 v4.3` | Host `opbuild` 阶段编译失败 | 共享头文件 `tiling_key.h` 包含了设备专用头文件 `kernel_operator.h` | 严禁 Host/共享头 include 设备端头文件 |
| **CE-5** | `2323 v7.9` 开发期 | `FATBIN` 重复符号链接失败 / CCE 标量类型转换报错 | 全局非 `static` `noinline` 函数导致多 TU 符号冲突；CCE 要求标量转 `float` 前先显式转 `int32_t` | fallback 必须用 `static __aicore__ __attribute__((noinline))`；标量浮点转换显式经过 `int32_t` |
| **CE-6** | `2323 V722_G_COMBO_8` (2026/12/16) | 合并 8 补丁包时 CCE 编译报错（已在 `V722_G_COMBO_8_CEFIX` 修复） | 跨补丁合并后出现宏/签名与 BiSheng CCE 严格语义不兼容 | 所有提交包打 zip 前必须过 `check_bisheng_cce.py` + 纯 LF 与尾部换行校验 |

---

## 二、全部 RE（Runtime Error）边界与性能回退黑名单

### 2.1 已证实根因的 7 条硬红线（Confirmed）

| # | 实测版本 / 提交 ID | 现象 | 已证实根因 | 安全边界结论 |
|---|---|---|---|---|
| **RE-1** | `v7.2 / v7.3 / v7.4` (ID `1872605`) | 隐藏点 RE | `WordTile` / `TransDataTo5HD` UB 偏移与对齐违规 | `TransDataTo5HD` 必须严格满足 32B/512B 对齐与 `TPipe` 规范 |
| **RE-2** | `v7.8` (ID `1882241`) | rank-12 反转 FP32 `[2]*12` RE | 单次原生 `Gather` 传入 `count=16384`（`256×64` lanes）超过硬件单次 **8192** 上限 | 原生 `Gather` 单次元素数必须硬切分 `<= 8192` |
| **RE-3** | `v7.11` (ID `1891051`) | 多 tile 非对齐 batch fallback RE | 循环内重复构造 `TPipe` 违反 AscendC「单 Kernel 单 `TPipe`」铁律 | 单个 kernel 路径最多构造 1 个 `TPipe`，严禁循环内重建 |
| **RE-4** | `V79_B2_PP_PACK_FULLUB` (ID `1969359`) | 隐藏点 RE | `kMaxTile` 从 `64 KB` 提到 `96 KB` 且 `slots=2`，总 UB 达 `192,512 B` 撞破 192 KB 物理上限 | `TPipe` 实际安全上限远低于 192 KB（见 RE-7，`H2` 稳定工作区在 `<= 160 KB`） |
| **RE-5** | `V79_C1_BLOCK32_2D` (ID `1969848`) & `V79_C2_BLOCK32_2D_MULTICORE` (ID `1969961`) | 隐藏点 RE | 将 GM↔UB 搬运由 `DataCopyPad` 改为 `DataCopy`；在 `V79_C1_FIX_PAD` 恢复 `DataCopyPad` 后立刻 50/50 PASS | 910B CANN 9.1.0 下对任意偏移/非对齐长度场景**严禁**用 `DataCopy` 替代 `DataCopyPad` |
| **RE-6** | `V716_I_RAWGRID` (ID `1982781`)、`V716_J_RAWNLAST`、`V716_K_RAWBAND` | 3 联 RE（`I/J/K` 均堆叠了 `RawGrid5HD`） | `RawGrid5HD` 同时踩中 3 条风险：① 与含 `TPipe` 的 `GridTranspose` 同分支内联；② 无 `TPipe` 裸 `256U` 地址直调 `TransDataTo5HD`；③ `copy_ubuf_to_gm_align_b8` 传入非零 `dstGap` | 严禁把多个高风险新内核堆叠到同一个提交包；`TransDataTo5HD` 与非零 `dstGap` 未经实机 ACL 日志验证不得上线 |
| **RE-7** | `V716_L1_GRAIN_DENSE` (2026/12/16 14:40:05) | Tests 1–5 变慢 (`5.28/4.05/4.48/4.64/4.33µs`) 且隐藏点 RE | ① `BytePlan` 将 `totalBytes` 由 `16384` 抬至 `18432`，使 `ByteGather` `TPipe` UB 从 `160 KB` 涨到 `180 KB` 触碰 `TPipe` 上限；② `RawSeedGeneral` 在 Tests 1–5 反降速；③ 同时改小了 `MakePlan` `grain` | `BytePlan` 上限锁死 `16384`（`TPipe` UB `<= 160 KB`）；Tests 1–5 不要把小 shape 强切 `RawSeedGeneral` |

### 2.2 Wave 16 隔离实验暴露的 RE 边界（2026-12-16）

以下 3 次提交均为**严格单变量隔离实验**（相对 57.57 通过版 `H2` 仅改单一路径），本地回归全部 100% PASS，但在 CANNJudge 隐藏点 6–50 触发 RE：

| # | 实测版本 / 提交 ID | 相对 `H2` (57.57 PASS) 的唯一改动 | 实测结果 | 暴露出的隐蔽边界 |
|---|---|---|---|---|
| **RE-8** | `V716_M1_PURE_GRAIN` (ID `1989142`, 15:06:26) | **Kernel 0 字节差异**；Host 仅改 `MakePlan` `grain`（`8–16 KB → 2 KB`）+ `BatchGatherPlan`（放宽 `runBytes==16`、奇数行 `33..63`） | Tests 1–5 加速 (`4.86/3.91/3.96/4.24/4.05µs`)，**隐藏点 RE** | 纯 Host 调度参数改动也能触发隐藏点 RE：降低 `grain` 会间接改变 `CTD_GRID` 的 `g.depth`（翻倍至双缓冲）或命中未覆盖边界 |
| **RE-9** | `V716_N1_H2_OFF32_GRID` (ID `1990321`, 16:10:40) | **Host 0 字节差异**；仅改 `CTD_GRID` 分支 20 行（`GridTranspose` 同分支内联两次 + `shiftBias` 512B 移位 `off32`） | Tests 1–5 持平 (`4.89/3.80/4.10/4.45/4.38µs`)，**隐藏点 RE** | `GridTranspose` 重型 `TPipe` 对象同分支两次内联导致 AIV 栈帧逼近/超过 32 KB 上限（`ACL 361001`），或 `shiftBias` 命中尾部非对齐边界 |
| **RE-10** | `V716_N2_H2_RAWNLAST` (ID `1990589`, 16:25:28) | **Host 0 字节差异、`CTD_GRID` 0 字节差异**；仅把 `CTD_NLAST`/`CTD_SPANS` 替换为零 `TPipe` 的 `RawNLast` | Tests 1–5 持平 (`4.90/4.04/4.28/4.45/4.34µs`)，**隐藏点 RE** | 未经 910B 实机验证的底层 Raw 原语组合（`PIPE_MTE2 <-> PIPE_MTE3` 直接乒乓、大 `lenBurst > 64 KB`、`uGap > 0` 或非 32B 对齐 `nBurst > 1`）在隐藏点 RE |
| **RE-11** | `v7.15` (2026/12/12) | 早期历史版本 | 隐藏点 RE（已回退至 `v7.14` 基线） | 归档记录 |

### 2.3 2026-12-17 二分终审：`SelectGridHost` 永久冻结铁律（RE-12 ~ RE-15）

2026-12-17 通过系统二分隔离，彻底锁定了隐藏测试点 6–50 的**头号 RE 元凶**：

| # | 实测版本 / 提交 ID | 相对通过基线（`v7.16` / `A1`）的改动 | 实测结果 | 终审结论 |
|---|---|---|---|---|
| **RE-12** | `BISECT_A2a_GRID_NO_SHIFT` & `BISECT_A2b_GRID_SHIFT_ONLY` | 仅改动 `CTD_GRID` / `SelectGridHost` 路径 | 隐藏点 RE | 无论是否带 `shiftBias`，改动 Grid 调度/内核均触发 RE |
| **RE-13** | `PROBE_G1_A1_5HD` (ID `2015312`, `2026/12/17 20:48:23`) | `BISECT_A1` (`57.76` PASS) + `HalfGrid`/`WordGrid` 5HD 扩展 | Tests 1–5 PASS (`4.93/4.01/4.34/4.48/4.33µs`)，**隐藏点 RE** | 扩大 5HD Grid 覆盖范围触发隐藏点 RE |
| **RE-14** | `V728_A1_160KB_NO_5HD` (ID `2015614`, `2026/12/17 21:04:59`) | `BISECT_A1` (`57.76` PASS) + **仅 6 行 `SelectGridHost` 放宽**（`160KB`/`width<=256`/`multiTile`），**Kernel 0 字节改动** | Tests 1–5 PASS (`4.95/4.01/4.09/4.39/4.23µs`)，**隐藏点 RE** | **决定性证据！** 即使 Kernel 一字未改，只要放宽 `SelectGridHost` 就立刻触发隐藏点 RE |
| **RE-15** | `PROBE_G2_A1_5HD_160KB_TQUE1` | `A1` + 5HD + 160KB + TQue depth=1 | 隐藏点不稳定 / RE | 降深无法消除 `SelectGridHost` 放宽带来的隐藏点 RE |

> **核心统计铁律（2026-12-17 实证）**：
> - 凡触碰 `SelectGridHost` / `GridTranspose` 的提交：**11 / 12 触发隐藏点 RE**；
> - 凡将 `SelectGridHost` / `GridTranspose` **完全冻结在 `v7.16` / `A1` 原版** 的提交：**7 / 7 连续 100% 50/50 PASS**（`v7.16` `57.57`、`A1` `57.76`、`V726` `57.05`、`V727` `58.38`、`V729` `56.86`、`V730` `59.02` 等）。
> - **结论**：在拿到 910B 实机 ACL 精确报错日志前，**永久冻结 `SelectGridHost` 与 `GridTranspose`**，主攻非 Grid 路径（Key 2 / Key 7 / Key 10 / Key 13）。

### 2.4 已验证的性能回退黑名单（0 RE 但掉分，严禁复用）

| 编号 | 版本 / 补丁 | 实测分数变化 | 掉分根因与避坑规则 |
|---|---|---|---|
| **REG-1** | `BISECT_B_HEADER_NLAST`（`dualCopy_` 双写队列） | `57.57 → 52.54` (**`-5.03` 分**) | `confusion_transpose_d.h` 引入 `dualCopy_` 导致调度/同步开销激增；后续 `V732`（纯净 `G5B`）已彻底剔除 `dualCopy_`，仅复用既有 `copy_` 队列 |
| **REG-2** | `V726_A1_PLUS_FULL_OPT` (`16:52:15`) | `57.76 → 57.05` (**`-0.71` 分**) | 混入大量未经 910B3 实测验证的离线微调，抵消正收益 |
| **REG-3** | `V729_V727_PURE_KERNEL_OPTS` (`21:43:45`) | `58.38 → 56.86` (**`-1.52` 分**) | 在 `V727` 上叠加离线 kernel 微调直接掉分；证明**严禁上线未经 910B3 实测确认的离线微调** |
| **REG-4** | `G11A`（Key 10 `ByteGather` 激进改写） | 910B3 实测 **`-7.5%`** | 单核 `ByteGather` 改写引入额外开销，已废弃；Key 10 必须先经 910B3 实测验证 |

---

## 三、Roofline 进展：从 `50.62` 到 `59.02` 与后续空间

| 阶段 / 里程碑 | 50 测例总分 | 排名 | 相对 TBest 倍数 (`100/分`) | 相对上一里程碑 |
|---|---:|---:|---:|---:|
| 基线期（`v7.x` 早期） | `50.62` | — | `1.98×` | — |
| `V716_H2_ULTRA_BATCH` (12/16) | `57.57` | 270 | `1.74×` | `+6.95` |
| `BISECT_A1_PLANS_ONLY` (12/17) | `57.76` | 272 | `1.73×` | `+0.19` |
| `V727_A1_G6A_G8A_G9A` (12/17 21:27) | `58.38` | 270 | `1.71×` | `+0.62` |
| **当前线上最高：`V730_V727_G10A` (12/17 21:58)** | **`59.02`** | **265** | **`1.69×`** | **`+0.64`** |
| 目标线 | `80.00` | — | `1.25×` | 需再提速 `1.36×` |

---

## 四、后续工程铁律

1. **永久冻结 `SelectGridHost` / `GridTranspose`**：未获 910B 实机 ACL 日志定位前，任何提交不得改动 Grid 选路或 Grid 内核。
2. **只合入 910B3 实测正收益的单变量补丁**：如 `A1`（+0.19）、`G6A+G8A+G9A`（+0.62）、`G10A`（+0.64）均走“910B3 实测正收益 → 单变量验证 → 合入”路线，100% PASS 且单调涨分；绝不混入未实测的离线微调（`V726`/`V729` 教训）。
3. **禁止 `dualCopy_` 与无验证 Raw 原语**：Key 7 等写合并严格复用既有 `copy_` 队列（见 `V732`）。
4. **本地评测脚本避坑**：`eval_round.py` CLI 入口固定编译 `STAGE` 目录（`g13_to_g32_campaign/stage_src`）而非 `sys.argv[3]`；验收独立目录时必须直接调用 `er.compile_and_run_replay500(dir, tag)` 与 `er.compile_and_run_regression(dir, tag)`。
5. **打包与审查红线**：每包必须为 38 文件纯 LF + 尾部换行（零 `.orig`/`.rej`），过 `check_bisheng_cce.py`、`replay500`（500/500）与 `18,632` 全量回归（`KEY_CASES 1..13`）。
