# Ascend 910B3 三题实测复盘、源码审计与交付记录

日期：2026-12-19。平台证据来自工作区既有的 Ascend 910B3 / CANN 9.1.0 实测文件；本轮运行环境是 Windows + MSYS2 `g++`，**没有接入 910B3**。下文严格区分历史实机证据、本轮静态与算术验证、尚未执行的门禁。`CODEX_910B3_PACKAGE_MANIFEST.json` 记录各新包的精确字节数、SHA-256 和结构检查结果。

## 1. 数据来源与判读边界

- 总清单：`PENDING_910B3_TESTS.md`、`待实测任务清单.md`。2323：`2323/910B3_REAL_BENCH_AND_NEXT_STEPS_2323.md` 与 `2323/wave4_v736_pending/SUMMARY_2323_WAVE4_910B3.json`。2326：`2326/910B3_REAL_BENCH_AND_NEXT_STEPS_2326.md`、`2326/wave4_v60_910b/SUMMARY_2326_WAVE4_910B3.json`、`LESSONS_AND_BREAKTHROUGH_2326.md`、`PITFALLS_CE_RE_WA_2326.md`。2327：`2327/910B3_REAL_BENCH_AND_NEXT_STEPS_2327.md` 与 `2327/wave5_v54_v55_pending/SUMMARY_2327_WAVE5_910B3.json`。
- 2323 Wave 4 汇总 JSON 包含 12 个单变量的逐例数据；V765/V766 合包的成绩记录在题目报告，但该 JSON 没有合包逐例 `median_us`。2326、2327 的 Wave JSON 同样没有最终合包的逐例数据。因此不能仅凭这些 JSON 精确列出 V765 的 12 个或 v56_01 的 3 个慢例，也不能把 B5a/B5b 的 6–7% 变化归因于单一补丁。需要原始合包逐例计时 CSV/JSON 才能做配对置信分析。
- 45 个单变量包和 7 个合包的历史通过状态以既有报告为准；本轮没有重新运行这些 52 包的实机测试。微秒级变化接近噪声时只当作待验证假设。

## 2. 2323 ConfusionTransposeD

历史 910B3：V765 相对 V736 的 all500 几何平均 `1.0298×`、grid608 `1.0172×`，对应 `>5%` 慢例 12 / 2，4 类设备 sanitizer 0 ERR；V766 为 `1.0239×` / `1.0072×`，慢例 37 / 2。首选 V765。V758 的 Key 10 独立 `RawReorderByte` 对 public1..8 报告 `1.0358×`，V759 的 5HD 在 1024×2048 fp16 报告 `2.74×`，V753 的安全 bank pad 在 1024×1024 fp32 报告 `2.43×`。这些是历史实机数字，不能归给本轮重新打包。

### 源码与包审计

- 原 V765/V766 压缩包各有 **39 文件**，多出 `code/op_kernel/confusion_transpose_d.cpp.orig`。新包仅删除该残留，保留其余 38 文件逐字节内容；因此内核与已实测版本相同。均保留 `code/` 根目录且没有 CRLF。
- `HalfGrid` / `RawHalfGrid` 的 `c += 16` 分支由 `run==2 && span%16==0 && width%16==0` 门控。虽 `active` 可非 16 倍数，`c<active<=width` 且 width 是 16 倍数，故 `c+15<width`；写到 `outSize=width*span*2` 的 UB 范围内，最终 GM 写回仅使用 `active` 行。输入 `DataCopyPad` 的读宽为 `active*2`；读取至下一 32B 边界仍在 `pitch=width*2` 内。历史 initcheck 0 ERR 也支持该边界无设备异常。本轮算术脚本覆盖 19,796 组代表边界，但不能替代设备检查。
- `usePad` 带 `!useHalf5HD` 且 `!IsByteRun`，5HD 与 bank pad 不会同时启用；V765 预算使用 `min(GridBudget(p),172KB)`，V766 的 RawGrid 使用 `min(tileBytes*slots,172KB)`。`RawNonLast` 对 `!axisCount` 单独走直接搬运，`slots` 上限 4；`canBatchCols` 要求 `d!=0`、源列步长不小于 run 且不大于末轴步长，并在 `cols>rows` 时才进入列批量路径。`RawReorderByte` 仅在隔离的 Key 10 调用，完整向量与 tail 用不同长度 Gather。此处未发现可由当前证据证明的新越界。
- 仍需关注 32 位长度乘积依赖 host tiling 的合法范围，且 5HD 残行读补零语义依赖 `DataCopyPad`；当前资料不能证明所有隐藏 shape。对 Key 2/6/7/10 和 public1..5 的下一步是采集 V765 合包逐例耗时再精确门控。V742 外部 `TPipe*` 的历史 all500 收益约 `+0.76%`，但合入 V765 后的交互未测，**本轮不生成叠加包**。

## 3. 2326 LayerNormV3

历史 910B3：V61A `GM 1.0782×`、31/31 精度 PASS，`>5%` 慢例 0；V61B `1.0580×`，慢例 4，虽 M5 从 `9.58→8.13 µs`、M7 从 `7.61→6.94 µs`，H18 却从 V61A `6.22→6.87 µs`。H18 宽 700，不满足 V60B 的 `tail==0` 门控；因此该退化不能从源码归因于 V60B 执行路径，更可能与编译布局或测量波动有关，须重新配对实测。首选 V61A。

### 审计及待测窄门控

- V61A 四项分别是 `V58C dirGroups>=4`、`V53D 1MB`、`V60C BF16 2KB`、`V58B BRS192`；V61B 只多 `VecRowSum` 中 512–1024 宽的块归约路径。`stepR=(rawStep/8)*8` 是 32B UB 偏移对齐修复。新 V61C 候选把 V61B 该分支门控收窄为 `width==768`，仅保留 M5/M7 所在宽度；本轮只验证了源码静态检查及 width=768 的 `stepR=8`、UB work `<=1024` 浮点数和 32B 偏移。**V61C 未经 84 门严格精度、ASan/UBSan/Fuzz 或 910B3 实测，不可直接提交。**收窄门控也不能保证零性能回归。
- 历史 V61A 的 initcheck 266 处与基线一致，文档指向既有 16B 对齐尾块读。当前没有设备访问报告的具体地址与调用栈，无法证明其完全安全，也不能在“零开销”前提下提出可证实的修复。memcheck / synccheck / racecheck 历史 0 ERR，initcheck 应仍视为待分析残留。
- `09_V60G` 实际补丁是把 `if (plan->bf16)` 改为 `if (false && plan->bf16)`，强制绕过宽行 BF16 顺序路径。历史 W3 由 `225.60→5.97 µs`，但本地严格门只过 81/84。工作区没有这三个失败用例的逐例日志，故**不能精确命名**。数学原因可确定为路径改变了 BF16 每步舍入的求和/方差次序；浮点加法非结合，FP32 向量归约再一次 BF16 舍入不等于逐元素 `Round(total+x[i])`，近取消、方差及 epsilon 会放大差异。不能承诺“100% 通过”或用 shape 门控推断隐藏用例安全，本轮排除该探针。
- T1/T2/T4 已有 `V60D` 对 T4 的局部收益，但历史综合 `0.9990×`；`V60E` 也为 `0.9965×`。T3/T5 BF16 必须保留逐步 BF16 舍入和现有 MTE2 标量参数加载。没有新的已验证零回归优化可合入首选包。

## 4. 2327 MultilabelMarginLoss

历史 910B3：v56_01 的 33 例 GM `1.1798×`，正反均 `1.1806×`，T/B/R/M 为 `1.029/1.031/1.716/1.215`，慢例 3；v56_03 `1.1749×`、慢例 4；v55_01 clean 复测 `1.1633×`、慢例 1。优先 v56_01，强调 v55_01 的一行 host 门控是回归更少的保守备选。`v54_06` 单变量 B 桶 `1.049×`，但合包 B5a/B5b 的变化缺少逐例原始记录，不足以证明 BF16/C=256 精准门控会减少慢例，故未做未验证的性能补丁。

### 缓冲区与 host 审计

- v56_01 `SmallTinyLoss` Branch A (`C<16`) 把 counts、x、labels、output 四段 32B 向上取整后一次 `InitBuffer(workBuf)`；每段起点与总长度均 32B 对齐。按源码路由约束 `N*C<=2048`、`N*K<=2048`，本轮枚举的最大占用 **32,768 B**。
- Branch B (`16<=C<=256`、`N<=64`、`N*C<=2048`、`N*K<=2048`) 的七段 `cnt/x/x32/labels/work/brc/output` 均为 32B 整数倍；`offL/offW/offBrc/offOut` 是前缀和，`rowSumVec` 和 `finSumVec` 位于 `wBytes` 之内。枚举 10,420 个 N/C/dtype 组合，最坏 **119,360 B**（N=62、C=33、2B dtype、stride=48），低于文档 140KB 限额。`brcBytes=(rowsPad*16+64*rowsPad*2)*4` 的起点和终点 32B 对齐。这里是静态算术证明，不是设备 UBSan。
- v55_01 host 将 intra-row 限在 `uc<=4096`，`uc>4096` 且 `un<cores` 时在 `effRowUnit==1` 下启用 `subWorkers`；sort workspace 对 `4096<C<=16384` 按 `sortWriters*ceil(C/4096)*32768` 预留，其他输出/计数 slot 由 workers 计算。未找到针对任意大 64 位 `N*C` 乘法溢出的显式保护；需要题目 shape 上界才能声称全域无溢出。对合法已测 33 形态历史精度 PASS、`itDiff=0`。

## 5. 新包提交建议与本轮验证

下面所有新包均经 `python audit_910b3_packages.py` 创建/复核，精确 **38 文件、根目录 `code/`、0 CR、0 `.orig/.rej`**；C/C++/shell 缺末尾 LF 的原始模板文件补了终止 LF。2323 两包仅移除 `.orig`；2326/2327 新包的有效源码与原实测 zip 相同（只补模板末尾 LF）。原 zip 均未覆盖。各包的完整哈希和字节数见下一表及 manifest。

| 类别 | 新包（均在对应 `历史压缩包/`） | 字节 | SHA-256 | 判定 |
|---|---|---:|---|---|
| 实测源码洁净首选 | `2323/ConfusionTransposeD_2323_V765_V736_COMBO_SAFE_CODEX_CLEAN38.zip` | 64,409 | `158397df579c238e711da399de8e602daef4171d8c6ee1bc5e3f47ff1d5b4342` | 仅删 `.orig`；历史 500/608 与 4 sanitizer 通过 |
| 实测源码洁净备选 | `2323/ConfusionTransposeD_2323_V766_V736_COMBO_RAWGRID_CODEX_CLEAN38.zip` | 66,111 | `6981395fecfe0497e1565b0cacaf71d0a992a77c46281668c074198ae7dd3891` | 仅删 `.orig`；历史 500/608 与 4 sanitizer 通过 |
| 实测源码洁净首选 | `2326/LayerNormV3_2326_V61A_SAFE_4PATCH_CODEX_CLEAN38.zip` | 61,444 | `3d26b4ee80bac0952f13779806f62db62016dfbc049cf6ce70995b77ba10ecee` | 历史 31/31；缺本轮 84 门复跑 |
| 实测源码洁净备选 | `2326/LayerNormV3_2326_V61B_SAFE_5PATCH_W768_CODEX_CLEAN38.zip` | 61,642 | `40a9427b194e81ce8d96915dd8003c1d0f0303147a0557a215070d233e816c35` | 历史 31/31；4 慢例 |
| **待下轮实机** | `2326/LayerNormV3_2326_V61C_W768_ONLY_PENDING_910B3_CODEX_CLEAN38.zip` | 61,643 | `3d70e41290ef8d0c8d63e05920d14f725d523a38f6a010c0d3a41168a0ab43bf` | 仅 width=768 新门控；**不可直接提交** |
| 实测源码洁净首选 | `2327/MultilabelMarginLoss_2327_v56_01_NO_INTRAROW_B12_SBUF_CODEX_CLEAN38.zip` | 79,110 | `31e02e12b5d53d001befdab9650d8236329d4801bf7ff961d0a3dcfb9f1bd46c` | 历史 33/33；GM +17.98% |
| 实测源码洁净备选 | `2327/MultilabelMarginLoss_2327_v56_03_NO_INTRAROW_B12_OVERLAP_CODEX_CLEAN38.zip` | 78,951 | `a3ba431f384b82626b260acb2b42e87c2dea464a5f89d28b4c6673555d499578` | 历史 33/33；GM +17.49% |
| 实测源码洁净保守备选 | `2327/MultilabelMarginLoss_2327_v55_01_NO_INTRAROW_C4096_CODEX_CLEAN38.zip` | 78,934 | `6ed036e663d15b0b9de563db56f13c0f7b0ff5576edced59e2828b4010477a86` | 历史 33/33；GM +16.33% |

**本轮实际命令与输出摘要**：

1. `python audit_910b3_packages.py`：8/8 新包结构与字节复读一致，38/38、CR=0、残留=0，输出 manifest 中精确尺寸/哈希。
2. `python 2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py .audit_910b3_clean/p0/code ... .audit_910b3_clean/p7/code`：8/8 `PASS BiSheng CCE pre-flight`、0 error。这是静态 linter，**不是 CANN 编译**。
3. `python audit_910b3_invariants.py`：2323 HalfGrid 19,796 组边界 PASS；2327 Branch A 最大 32,768 B、Branch B 最大 119,360 B（10,420 组合）；2326 V61C width768 `stepR=8`、工作区及 32B 偏移断言 PASS。

**本轮没有执行**：2323 候选内核的 CPU 等价运行、真实 BiSheng CCE 编译；2326 O2 84/84、ASan/UBSan 84/88、Fuzz 120、设备 32B UB 断言；2327 300/300 与 5,670/5,670 双门禁及 ASan/UBSan。工作区检索没有找到这些门禁要求的 `test_harness.cpp`、`test_v45_newpaths.cpp`、`stress_fuzz_v41.cpp` 或 2327 双门禁可执行源码；本机也无 CANN 910B3 环境。历史 README 记录的通过结果只支持原候选来源，**不能冒充本轮新包的完整验收**。若验收规则要求新包逐一重跑上述门禁，应先取得测试套件与设备再提交；当前可审阅的新包和明确待测包已经分开。

## 6. 修改文件清单与下一轮最小测试

新增 `audit_910b3_packages.py`、`audit_910b3_invariants.py`、`CODEX_910B3_PACKAGE_MANIFEST.json`、本报告及上表 8 个新 zip。没有修改 `2323/code/`、`2326/code/`、`2327/code/`、`ICT/rotate_turn.py`；没有覆盖旧 zip、执行 git commit/push/reset。

下一轮先对三个洁净首选包做完整本地门禁及重新计算哈希，再在同一 910B3 上只 A/B 测 V61C 与 V61A/V61B 的 M5、M7、H18 和全部 31 例。2323 收集 V765 合包 500+608 的逐例原始计时；2327 收集 v56_01 的 33 例逐例计时，并对 B5a/B5b 与 M3/M4 做多轮交错配对。宽行 BF16 探针只有在三个失败用例可复现且 84/84 与对抗测试全过后才重新考虑。
