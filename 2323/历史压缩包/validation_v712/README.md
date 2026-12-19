# 2323 V7.12：V7.11 RE 修复与批量转置优化

2026-12-11，Asia/Shanghai。仅修改 2323 和共享优化日志。

## 当前状态

**本地回归、最终原生 CANN 编译与真机复测均通过，正式 ZIP 已生成；用户提供的CANNJudge截图确认50/50 Pass、51.50分、Rank274（2026/12/11 14:53:07）。** 现有 V7.9、V7.10、V7.11 ZIP 均保留且哈希未变。

提交包：[ConfusionTransposeD_2323_v7.12.zip](../ConfusionTransposeD_2323_v7.12.zip)，**55878 B**，38个常规文件，LF及末尾LF检查通过，`testzip() is None`。SHA-256：`e8aeba48360416cd1c4b13d337b6ad74f7d89cfef1960c9f2861d8f9b7a359da`。

用户报告 V7.11（提交 ID 1891051）前五点通过，耗时 5.03 / 4.02 / 6.14 / 4.49 / 4.57 μs，隐藏点 RE。现有证据不能确定隐藏测试的确切形状或证明只有一个触发原因。

## 修复依据

V7.11 的 BatchGather 在未对齐输出且整张量 Flat 需要分块时，会循环调用 SmallGather，每次重新构造 TPipe。[官方说明要求一个 kernel 内初始化一个 TPipe](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_00148.html)。新增的严格生命周期检查在原版 `[7,20,64]` INT64、32 B 偏移用例中实际抛出 `multiple TPipe constructions in one kernel`。这证明原代码违反约束，并非已经复现 Judge 的同一条隐藏 RE。

本次没有照搬分析中的事件释放建议：[FetchEventID 不占用事件资源](https://www.hiascend.com/doc_center/source/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0116.html)，[ReleaseEventID 与 AllocEventID 配对](https://www.hiascend.com/doc_center/source/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0115.html)。给 FetchEventID 直接加 ReleaseEventID 缺少依据。

## 已实现的改动

- `op_kernel/confusion_transpose_d.cpp`：BatchGather 只构造一个 TPipe，跨批组复用输入、输出和 LUT；增加 `id >= batches` 的提前返回。对齐输出仍每批一核，未对齐输出由 core0 独占；LUT 只构造一次，末批使用有效前缀。
- 批量 Gather 使用紧凑输入、输出、索引，不再为每个输出短行填充到 32 B。种子用嵌套递推生成，避免内层除法；既有 Gather 的 8192 元素分段继续保留。
- `op_host/confusion_transpose_d_tiling.cpp`：精确核算每批 `2*batchBytes + batchBytes/wordBytes*4` 的 UB；新批量路径和新增整数路由采用最多 184 KiB、至少保留 8 KiB 的预算。既有 V7.10 路径仍维持原预算。
- `op_kernel/confusion_transpose_d_tiling_data.h`：删除 CTDBatch328，key11 复用 CTDSmall32；不把整套 Flat 回退内联到批量 kernel。最终原生 ELF 中 FP32 key11 从 **18080 B 降到 3532 B**；11 种 dtype 的旧 key0–10 均与 V7.11 逐字节一致。
- 更新两个已有 Host/Kernel UT 文件。相对 V7.11 共改 **5 个文件**；CTDCompact64、队列模板容量1、512 B 所有权、禁止 WordTile 与 uint16/uint32 TransDataTo5HD 的约束继续保持。

## 本地最终回归

使用 `C:/msys64/ucrt64/bin/g++.exe -O3 -std=c++17` 编译实际 Host/Kernel 源码与严格 AscendC 软件 mock，**不是官方 Ascend 指令模拟器**。其启发式 `sim910b_us` 不作为真实硬件耗时。

- 主回归 **18632/18632**；扩展几何回归 **10080/10080**；合计 **28712 个字节精确用例**。
- 扩展覆盖所有满足批量几何限制的 rows16–31 / cols32–256，40/48 核上限、2/21/48/49 批次、32 KiB UB、0/32/元素尾部偏移。最终路由其中 1494 次选择 key11。
- 另有 **5 个空闲核提前返回检查**、**1310720 次向量商精确性检查**通过。
- 覆盖 11 种存储 dtype、两种 transpose_first、最高25维、511 B 偏移、Gather 分段与 DMA4095 边界；检查输入不变和 GM 哨兵。
- 实测全路径最大 UB **192512 B**，DMA blockCount **4095**；新批量路径每例另断言 UB <= **188416 B（184 KiB）**、每核调用 TPipe 构造次数 <=1。
- `2323/code/` 已检查为 v6A 的 **38 个常规文件路径**，纯 LF、文件末尾 LF。

## 最终真机结果与已剔除的回退

实例实际为 **Ascend 910B4 / CANN9.1.0**。最终 `selected/code` 的真实 `bash build.sh -j4` 通过；最终源版本通过 **4117 次**执行：两轮500 +675批量 +600宽特征 +480压力 +40偏移 +34Gather边界 +60短行 +328字节 +两轮450扩展批量，零失败。每例检查输出字节、输入不变和 GM 哨兵。另在 **Ascend910B3 官方模拟模型**通过3例，并核对输出是本轮模拟后新写入的数据，不等于 B3 实板测试。最终本地/设备/ZIP的38文件逐一哈希一致。

V7.10 / V7.11 / 最终V7.12各两轮交错500-case，每轮15次调用、丢弃前5次，合并20个样本取中位数。最终几何加速 **1.060816× vs V7.10**、**1.011421× vs V7.11**。扩展450-case在最终源版本上执行两次，另补一次V7.11新鲜对照；最后同轮比较采用各10个有效样本的中位数，几何加速 **1.165456×**。完整规则和逐例数据见 `hardware-summary.json`。

| `[7,20,64]` 用例 | V7.11 μs | V7.12 μs |
| --- | ---: | ---: |
| FP16 对齐 | 4.7800 | 2.3200 |
| FP16 偏移32 B | 5.1600 | 3.5400 |
| FP32 对齐 | 4.5400 | 2.5200 |
| FP32 偏移32 B | 6.5605 | 4.9200 |
| INT64 对齐 | 5.2000 | 2.8500 |
| INT64 偏移32 B | 14.7700 | 8.1300 |

**拒绝大张量的单核回退扩展。** 早期原型通过3667次精度执行，但450-case扩展集的速度整体只有0.857019×：例如40批、31×256 FP16、未对齐输出，V7.11约12.41 μs，原型206.424 μs。原型移除了原先Flat可用性约束，令 >128 KiB 张量在未对齐时转入core0串行批组。最终版本新增 `totalBytes <= 131072` 限制，大张量保留原有并行512 B所有权路径。该例最终同轮为 **12.2800→11.9505 μs**，并已重跑上述全部本地及最终真机验证。原型次数没有混入最终4117次。

部分旧用例仍有回退，例如public8 FP32的V7.10约2.85 μs、V7.11约3.30 μs，最终V7.12约3.32 μs；512×512 FP32为V7.10 9.1705、V7.11 8.0505、V7.12 7.9100 μs。没有证据把public8归因为key11，也不预测Judge分数或保证所有隐藏RE已消除。

## 归档与后续

原始证据已取回：[hardware-evidence.zip](hardware-evidence.zip)，**294906 B**，SHA-256 `aef4c2245edabcc9946c0b9961277c93dc024c0eff172999efd4053eceb3bef7`，CRC通过。包括原始采样、各版基线、编译/执行日志、最终ELF对照、真实FP32 `.o` 和可重跑脚本；不含连接凭据。根目录已单独提取汇总JSON和编译日志。

远端 `/workspace/ctd_v712_hw/selected/` 保留最终源码、构建和各例目录。源码指纹（38文件哈希映射，UTF-8紧凑排序JSON的SHA-256）：`6e29a9bfba852181c95f306b6ce7bcab07f1c98103f479716e08c513df9b4145`。两个已有UT文件随元数据更新；本轮实际执行的是归档中的严格g++软件mock回归及上述CANN真机/模型套件，没有把它们冒充成已跑完的官方GTest UT。

该精确ZIP已通过Judge50/50；本轮组合修复通过这套隐藏集，但不能据此分离三个防护各自的因果贡献。后续优化优先核查public8的实际Host路由和LUT初始化成本；继续评估大批次未对齐输出的并行512 B分工，避免重新引入core0长串行。保留Gather分段和单TPipe检查。

本地证据：`package.json`、`status.json`、`hardware-summary.json`、`elf-compare.json`、`b3-model-check.json`、`local-summary.json`、`local-final*.log`、`repro-old.log`、`changes-vs-v711.patch`、本地/设备manifest和`regression-suite.zip`。临时工作目录在冻结证据后清理。
