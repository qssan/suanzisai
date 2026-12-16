# ConfusionTransposeD (2323) CE / RE 边界全量总结与 Roofline 差距分析

> **目标平台**：Atlas A2（Ascend 910B / `dav_c220`，40 AIV 核，192 KB 物理 UB，CANN 9.1.0，BiSheng CCE）  
> **评测平台**：CANNJudge（50 个测试点，公开 1–5 + 隐藏 6–50，满分 100 分，队伍：南科启明）  
> **当前最高通过基准**：`V716_H2_ULTRA_BATCH` — **50/50 PASS，57.57 分**（Rank 270，Tests 1–5 均分 `77.03`，反推隐藏测试点 6–50 均分 `55.41`）  
> **更新日期**：2026-12-16（覆盖至 Wave 16 `N2` RE）

---

## 一、全部 CE（Compile Error）边界（5 类，已 100% 根治）

| # | 触发版本 / 题目 | 报错位置与现象 | 根因 | 固化防线 |
|---|---|---|---|---|
| **CE-1** | `2323 v7.5` (2026/12/10) | `auto_gen_confusion_transpose_d_kernel.cpp` 在 `confusion_transpose_d.cpp:348` 模板/花括号解析失败 → `FATBIN` 链接失败 | 设备端代码存在未闭合花括号/模板语法错误 | 提交前强制全分支真机宏编译检查（无 mock） |
| **CE-2** | `2323 v7.7` (2026/12/10) | CANN 9.1.0 `opbuild` (`func.cmake:732`) 报 `confusion_transpose_d_tiling.cpp:262` 缺少 `}` | Host Tiling 语法错误 | 本地 g++ Host Tiling 编译门禁 |
| **CE-3** | `2323 ARCH3_v1`、`2327 v4.2/v4.4` | BiSheng CCE 报 `INFERCHANNEL` 编译失败 | `__aicore__` 函数内使用 C++11 Lambda 会被 BiSheng CCE 编成 `__host__`，设备端无法调用 | `tools/check_bisheng_cce.py` 强制禁止 `__aicore__` 内 Lambda（上线后全线 0 CE） |
| **CE-4** | `2327 v4.3` | Host `opbuild` 阶段编译失败 | 共享头文件 `tiling_key.h` 包含了设备专用头文件 `kernel_operator.h` | 严禁 Host/共享头 include 设备端头文件 |
| **CE-5** | `2323 v7.9` 开发期 | `FATBIN` 重复符号链接失败 / CCE 标量类型转换报错 | 全局非 `static` `noinline` 函数导致多 TU 符号冲突；CCE 要求标量转 `float` 前先显式转 `int32_t` | fallback 必须用 `static __aicore__ __attribute__((noinline))`；标量浮点转换显式经过 `int32_t` |

---

## 二、全部 RE（Runtime Error）边界（11 组实测，均表现为 Tests 1–5 PASS、隐藏点 6–50 RE）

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

### 2.2 Wave 16 隔离实验暴露的新 RE 边界（最关键新发现）

以下 3 次提交均为**严格单变量隔离实验**（相对 57.57 通过版 `H2` 仅改单一路径），本地 29,751 项回归与 11/11 dtype 全部 100% PASS，但在 CANNJudge 隐藏点 6–50 仍触发 RE：

| # | 实测版本 / 提交 ID | 相对 `H2` (57.57 PASS) 的唯一改动 | 实测结果 | 暴露出的隐蔽边界（待实机 ACL 错误码终审） |
|---|---|---|---|---|
| **RE-8** | `V716_M1_PURE_GRAIN` (ID `1989142`, 15:06:26) | **Kernel 0 字节差异**；Host 仅改 `MakePlan` `grain`（`8–16 KB → 2 KB`）+ `BatchGatherPlan`（放宽 `runBytes==16`、奇数行 `33..63`） | Tests 1–5 加速 (`4.86/3.91/3.96/4.24/4.05µs`)，**隐藏点 RE** | **纯 Host 调度参数改动也能触发隐藏点 RE！** 高概率疑点：① 降低 `grain` 让部分中等 `CTD_GRID` 形状每核工作量缩小，导致 `GridTranspose` 的 `g.depth` 从 `1` 翻成 `2`（双缓冲 `TPipe` 触碰 `176 KB` 临界）；② `BatchGatherPlan` 放宽后命中 `H2` 未覆盖过的 `runBytes==16` 或奇数行边界 |
| **RE-9** | `V716_N1_H2_OFF32_GRID` (ID `1990321`, 16:10:40) | **Host 0 字节差异**；仅改 `CTD_GRID` 分支 20 行（`GridTranspose` 在同分支内联两次 + `shiftBias` 512B 移位 `off32` 逻辑） | Tests 1–5 持平 (`4.89/3.80/4.10/4.45/4.38µs`)，**隐藏点 RE** | 高概率疑点：① `GridTranspose` 含重型 `TPipe` 局部对象，同分支两次内联导致 AIV 栈帧逼近/超过 32 KB 上限（`ACL 361001`）；② `off32` `shiftBias` 切片在隐藏测例的非 512B 对齐或尾部小分块下触发 `DataCopyPad` 参数边界 |
| **RE-10** | `V716_N2_H2_RAWNLAST` (ID `1990589`, 16:25:28) | **Host 0 字节差异、`CTD_GRID` 0 字节差异**；仅把 `CTD_NLAST`/`CTD_SPANS` 替换为零 `TPipe` 的 `RawNLast`（`dstGap==0`、UB `<= 160.25 KB`、`capacity <= 4095`、`GetBlockIdx() >= p.blockCount` 守卫） | Tests 1–5 持平 (`4.90/4.04/4.28/4.45/4.34µs`)，**隐藏点 RE** | **最核心发现：`RawNLast` 已绕开 `TPipe`、`TransDataTo5HD`、`dstGap!=0`、192 KB UB、`nBurst>4095` 五大已知雷区，仍触发隐藏点 RE！** 相对 `H2` 已通过的 Raw 内核（`RawRead`/`RawWrite`/`RawBatch`/`RawFlat`），唯一未经实机验证的底层原语差异仅剩 3 处：<br>① **`PIPE_MTE2 <-> PIPE_MTE3` 直接 `set_flag/wait_flag` 乒乓（无 `PIPE_V` 间隔）**；<br>② **`copy_gm_to_ubuf_align_b8` 传入 `uGap > 0`（`dstStride != 0`）或大 `lenBurst`（`80 KB / 128 KB`，而 `H2` 通过的 Raw 内核最大仅 `64 KB`）**；<br>③ **`copy_ubuf_to_gm_align_b8` 在 `dense==false`（`run < pitch`）下传 `nBurst = count > 1` 且 `lenBurst = run` 非 32B 对齐** |
| **RE-11** | `v7.15` (2026/12/12) | 早期历史版本 | 隐藏点 RE（未留存细粒度对照，已回退至 `v7.14` 基线） | 归档记录 |

---

## 三、Roofline 理论视角：从 57.57 分到 80.00 分的真实差距

基于 CANNJudge 实测得分、`roofline500.csv`（910B3 500 形状实测）及昇腾 910B 访存优化理论（HBM 理论峰值 ~1.6 TB/s）：

| 阶段 / 里程碑 | 50 测例总分 | 相对 TBest 倍数 (`100 / 分数`) | 相对上一阶段提速 | 距 80 分还需提速 |
|---|---:|---:|---:|---:|
| 基线期（`v7.x` 早期） | `50.62` | `1.98×` | — | `1.58×` |
| **当前最高（`V716_H2_ULTRA_BATCH`）** | **`57.57`** | **`1.74×`** | **`1.14×`**（+6.95 分） | **`1.39×`（整题）** |
| — 其中：公开 Tests 1–5 实测均分 | `77.03` | `1.30×` | 已接近 80 分线 | `1.04×` |
| — 其中：反推隐藏 Tests 6–50 均分 | `55.41` | `1.80×` | **主失分区** | **`1.44×`（隐藏大/中测例）** |
| **目标线** | **`80.00`** | **`1.25×`** | — | — |

### 910B3 实测带宽利用率拆解（`>= 1 MB` 张量，`roofline500.csv`）
- **Path R（连续/行搬运路径）**：当前中位 HBM 利用率 **`31.1%`（498 GB/s）**，距离 910B Roofline 优秀区间（`75%–90%`）有 **2.4×–2.9×** 理论空间。
- **Path T（矩阵转置路径 `CTD_GRID`）**：当前中位 HBM 利用率仅 **`16.9%`（270 GB/s）**，其中 `mat_512x512_dt0_off32` 仅 **`9.8%`（13.40 µs）**、`off0` 仅 **`16.0%`（8.17 µs）**，距离 Roofline 目标（`70%–83%`）有 **4×+** 理论空间。
- **结论**：小测例（Tests 1–5）已是 `77.03` 分，微调参数不可能把总分拉到 80；**真正的 22+ 分缺口几乎全部在隐藏测例 6–50 的大/中尺寸带宽利用率（Path T 转置 + Path R 大搬运）**。

---

## 四、后续工程铁律（避免继续盲试浪费 CANNJudge 次数）

1. **停止无实机 ACL 日志的盲写 Raw 原语**：`I/J/K/M1/N1/N2` 连续证明，本地 CPU 仿真器无法捕获 910B 硬件级异常（`ACL 361001` 栈溢、`copy_*_align_b8` 硬件位宽/对齐约束、`TPipe` 动态 UB 边界）。**后续任何新 Kernel 原语或 `CTD_GRID` 大改，必须先在 910B 实机上跑通全套 500 形状 + `msprof` 确认 0 ACL 报错后再打包提交。**
2. **双遍假设-RE 审查制**：每次交付提交包前，必须假定它会 RE，独立执行两遍对抗式审查（UB 峰值、栈帧内联、DMA 原语位宽、`TPipe` 单例、`GetBlockIdx` 越界、Host/Kernel 契约一致性）。
3. **单一可控变量**：在无实机环境、仅靠 CANNJudge 提交时，每次最多改 **1 个纯安全变量**（且先核对是否会隐式改变 `g.depth`、UB 档位或进入 `H2` 未覆盖的分支）。
