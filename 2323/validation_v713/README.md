# 2323 ConfusionTransposeD V7.13：裁剪热核与碎片读取微核

2026-12-11，Asia/Shanghai。已应用到 `2323/code/`，真实 CANN 编译及回归通过；CANNJudge **Pass / 53.06**（用户文字结果；附图为旧V7.11 RE页面）。仅修改2323及共享优化日志。

## 最终改动

相对已通过Judge的V7.12，修改6个既有文件：

- `op_host/confusion_transpose_d_tiling.cpp`
- `op_kernel/confusion_transpose_d.cpp`
- `op_kernel/confusion_transpose_d.h`
- `op_kernel/confusion_transpose_d_tiling_key.h`
- `tests/ut/op_host/test_confusion_transpose_d_tiling.cpp`
- `tests/ut/op_kernel/test_confusion_transpose_d.cpp`

1. **按DTYPE_X的存储字节数裁剪不可达分支**：4/8 B载荷不再携带字节/16位搬运分支，其他dtype也消除不可能的Byte路径。所有数据均按原始比特搬运；没有对FP载荷做加零或数值转换。
2. **Grid的Compact回退设为内部static noinline**：保留V7.12密集Rect tail及未对齐回退，只把冷分支从Grid入口隔离。没有直接恢复V7.9的慢回退；FATBIN链接通过。
3. **独立raw Gather微核（key13）**：只替换原SmallPlan的8–16 KiB、runBytes=32、至少12次碎片读取、非连续且源步长不为512 B倍数的场景；Flat/Byte/Batch和已有SmallGather优先级不变。一次连续GM读、8个整数LUT种子＋向量倍增、uint32位模式Gather、一次连续GM写。显式S/V/MTE2/MTE3事件，不构造TPipe；固定UB最高地址49408 B。新key12保留高层对照实现，正式Host只选择key13。

UI_LIST的数值表示实际按**列表下标**编码，故0..13连续排列，并与REGISTER_TILING字面key一致。没有新增元数据结构：CTDCompact64/CTDSmall32/CTDFlat296/CTDGrid104不变。

38个基线模板文件、LF及末尾LF；现有队列模板容量1、单TPipe、Gather<=8192、DMA blockCount<=4095、512 B写出所有权均保留。新路径只用单核，因此未对齐GM不会引入跨核写出冲突。无WordTile或uint16/uint32 TransDataTo5HD。既有全路径峰值UB192512 B；新路径受184 KiB及8 KiB保留预算约束。

## 消融结果：按实测取舍

所有数字来自本轮同一台 **Ascend910B2 / CANN9.1.0**；不能与先前B4数据拼接。当前用户提供的连接实际不是B3板卡。

| 尝试 | 相对V7.12的500形状几何加速 | 结论 |
| --- | ---: | --- |
| P0：统一收紧Flat/Row/Batch门槛 | 未上板 | 仅本地消融；没有作为已测结论合入 |
| P1：直接恢复V7.9头文件 | 0.9007× | 放弃；512×512 FP32偏移32 B，15.49→115.63 µs |
| P2：精简Grid/Compact，另设tail key | 0.9694× | 放弃；同一未对齐矩阵约116.24 µs，Host无法预知GM偏移 |
| P3：仅dtype裁剪 | 1.0133× | 保留 |
| 内部static noinline回退 | 约1.0179×（早期一轮） | 与dtype组合保留；最终结果见下 |
| 高层TinyGather、宽泛raw微核、run64扩展 | 小形状并非普遍获益 | 排除连续读取、512 B源步长和run64；没有全量替换小DMA |
| Row words>32改为>256 | 约0.9981× | 放弃，保留V7.12门槛 |
| **最终组合** | **1.0166167×** | 冻结后重新完整验证 |

此前分析的5个宽特征例子，在V7.10/V7.12中实际key、核数及全部tiling字节相同；它们不能证明Host抢占。Batch上限盲目改64 KiB也会删除71680 B INT64批量的既有收益。详见 [route-facts.json](route-facts.json)。没有把代码体积或自建集几何平均当作Judge分数预测。

## 本地精度

`g++ -O3 -std=c++17`：18632主回归＋10080扩展＋528分层形状＋1287个dtype专门编译用例＝**30527/30527 PASS**，另5个空闲核保护和1310720次商校验通过。覆盖11种存储dtype、两种transpose_first、32 KiB UB、511 B/元素尾部偏移、高维及DMA/Gather边界。输入不变、输出逐字节一致、GM哨兵完整；最大UB192512 B、DMA blockCount4095。

raw路径在软件mock中运行其高层等价实现，只检查Host/LUT及语义；实际raw指令和同步由下述真机及官方二进制模型验证。没有运行官方GTest，不将mock耗时字段视为NPU性能。完整本地日志及 [regression-suite.zip](regression-suite.zip) 已保存。

## 真机与B3模型验证

最终源文件与板卡38文件SHA逐项相等。原生 `bash build.sh -j4` PASS。**4436次配置执行，0失败**（重复轮次计执行次数，不是4436个唯一形状）：

| 套件 | 配置执行数 |
| --- | ---: |
| 11 dtype、独立输入/输出偏移 | 297 |
| 3轮×28形状、每形状128次调用 | 84 |
| 两轮主基准 | 1000 |
| 独立随机holdout | 400 |
| 宽特征/Rect/Batch分层 | 528 |
| 小张量立方体 | 510 |
| 压力/偏移/Gather边界/短行 | 480 / 40 / 34 / 60 |
| Byte / Batch专项 | 328 / 675 |

11 dtype套件每配置改变输入5次、重新毒化输出，每次调用后检查字节、输入及GM保护，避免只检查最后一次掩盖同步问题。全部通过。

另在官方 **Ascend910B3 simulator** 跑通3例：raw FP32对齐、raw INT8输出偏移511 B、512×512 FP32输出偏移32 B；复制后删除旧输出，再检查新文件时间和golden字节。详见 [b3-model-check.json](b3-model-check.json)。这是B3模型验证，未声称B3实体板实测。

原生PipeUtilization采集4次均报 `Profiling channel start failed`，无有效PMU数据；CLI最终exit0不代表采集成功。完整日志保留，没有据此推导流水占比或断言I-cache stall下降。

## A/B耗时

V7.9/V7.12/V7.13交错两轮；每轮15次，去前5次，合并20个样本取中位数。500共同形状相对V7.12 **1.0166167026×**，相对V7.9 **1.3701166890×**；独立holdout400单轮中位10样本相对V7.12 **1.0420529226×**。

| B2本轮用例 | V7.12 µs | V7.13 µs |
| --- | ---: | ---: |
| 512×512 FP32，对齐（两轮中位20） | 9.05 | 8.46 |
| 512×512 FP32，偏移32 B（两轮中位20） | 15.66 | 14.88 |
| 本地public1 FP32样例（不是Judge复现） | 2.76 | 2.85 |
| 本地public8 FP32样例 | 3.18 | 3.08 |
| raw目标 `[4,16,4,8]` FP32，对齐，128序列末50中位 | 2.74 | 1.88 |
| 同raw目标偏移32 B，末50中位 | 2.76 | 1.94 |
| `[2,7,11,8]` FP32，末50中位 | 1.64 | 1.64 |
| 32×32 FP32，末50中位 | 2.04 | 2.00 |

raw目标对齐的前40次均值4.9608→3.6857 µs；512×512对齐前40次8.8332→7.9400 µs。每形状重复128次、共3轮。保留调用顺序和全部样本；前缀窗口不等同严格冷缓存测量，不能据此宣称固定每核冷启动开销。

性能并非无回退：500集330快/158慢/12相同，未见超过10%变慢；如public5 FP16 1.93→2.10 µs、C48 p2 FP32 3.38→3.64 µs。holdout400中8例超过10%变慢，最差2.09→2.36 µs；部分仅0.2–0.3 µs，仍完整保留，不归零或删除。它们不都经过raw新路由。与V7.9相比仍有3例超过10%退化。逐例样本和最差项见 [hardware-summary.json](hardware-summary.json)。

## ELF事实

11 dtype均保存入口大小与哈希，实际FP32 `.o` 在证据归档中。FP32 key2入口18740→12868 B；key6入口24536→3876 B，但**其后另有12664 B未归入函数符号的代码区间**，到下一入口总16540 B，不能声称整个回退消失。FP32整段.text 103204→77996 B（含新增key12/13）；raw key13入口1080 B。原始符号、段及 [elf-layout.json](elf-layout.json) 可复核；静态体积变化与计时相关，不等于已测出I-cache停顿原因。

## 提交包与证据

- [ConfusionTransposeD_2323_v7.13.zip](../ConfusionTransposeD_2323_v7.13.zip)：**57362 B**，严格38个基线常规文件、无目录项、LF/末尾LF、testzip()为None。
- ZIP SHA-256：`05a57c29916ec67e5d5c50090e63045019de1a9fd381676e955e0534fe7c6201`。
- 本地/ZIP/板卡源码指纹：`de8acabe333be658630858da9c71dff48e74ea0a9aff3410fa4e077a9cb29801`。
- [hardware-evidence.tar.xz](hardware-evidence.tar.xz)：520360 B，SHA-256 `14007e1235899aad7beea9e9ce62862f40ff8ca072af7eedc94a3f3b0fa80989`。170个文件及逐文件校验清单，含原始样本、消融数据、构建日志、真实FP32对象、B3检查及脚本，不含SSH凭据。
- [final-v712.patch](final-v712.patch)、[package.json](package.json)、[local-summary.json](local-summary.json)、[elf-comparison.json](elf-comparison.json)；软件回归及被拒绝候选patch单独保留。远端原始目录 `/workspace/ctd_v713_hw/`。

V7.9/V7.10/V7.12正式ZIP哈希均保持原样。共享Scoreboard保留V7.12 51.50 PASS、V7.9 53.78 PASS；V7.13按用户文字结果记为Pass/53.06，较V7.12增加1.56分，较V7.9低0.72分；未取得V7.13截图、排名或时间戳。

## 下一轮

先提交这个精确ZIP取得Judge隐藏集反馈。继续用不同几何和独立偏移校验raw路由收益，run64不能直接放宽；对500/holdout的退化形状做重复交错测量，再决定是否调整具体分界。若恢复可用PMU，分别采raw、Grid对齐与未对齐回退，验证等待/标量/向量占比。对未知Test3输入只保留假设，避免按本地public编号推断Judge形状。
