# 2323 V7.9 验证记录

只涉及 ConfusionTransposeD。源码 38 文件清单、LF、TQue/TQueBind 模板容量 1 和 CTDCompact 的 64 B ABI 均保留。没有 WordTile 或 uint16/uint32 TransDataTo5HD。

## 已复现的 V7.8 缺陷

FP32 输入 `[2]*12`，12 轴逆序转置，输入 16,384 B。V7.8 行紧凑路径的输出 UB 为 65,536 B，单次 Gather 为 16,384 元素，对应 256 个 64-lane repeats。原始板上结果有 **16,310 个错误字节**。

仅把原 Gather 分成每次 8,192 元素，保持原分派、输入与 UB 分配不变，34 个补充用例全部恢复正确。此复现用例的 UB 总量为 144 KiB，并非靠降低 188 KiB 上限修复。它证明了一个新增路径上的真实边界缺陷；仅凭隐藏 RE 状态，不能证明 Judge 没有其他问题。

原错误结果耗时 44.641 μs，不计为有效性能基准；仅分段的正确版本为 47.451 μs，V7.9 正确版本为 **4.761 μs**。

## 最终实现

- Host 预选 Grid；十路 TilingKey 分开通用拷贝、小 DMA、小 Gather、Grid、连续特征、行紧凑、整数种子扩展和通用连续输出等路径。
- 所有 Reorder/Gather 限制为每次最多 8,192 个元素。
- 便宜且对齐的整数种子扩展，直接构建连续输出 LUT；长行保留整数行紧凑路径；其余布局使用分块向量索引，输出连续写回。
- 向量索引使用 `floor((i+0.5)*rounded_reciprocal)`。在索引小于 65,536 的限定范围内有明确舍入裕量；Host 还检查所有中间整数偏移的 int32 范围。对 20 个代表性除数逐一检查 65,536 个索引，共 1,310,720 次精确商验证。
- 连续特征路径仅在 run 与 512 B 边界整除时采用更细的 2 KiB 分核，其他情形保留原粒度，避免过多首尾碎片。
- Rect 扩展到 16–31 行；字节类型复用现有 uint8 硬件转置，2/4/8 B 使用分段 Gather。补齐行和原有 512 B 输出所有权规则保留。

## 验证结果

- `g++ -O3 -std=c++17`：**11,560 个字节精确用例通过**，覆盖 6–13 维、带单维轴的 25 维、非 2 次幂高维、极端连续特征、511 B 字节指针偏移、32 KiB UB 和 DMA 边界。Gather 模型增加了源偏移边界及 repeat 上限检查。最大 UB 192,512 B，最大 DMA blockCount 4,095。
- 真实 **Ascend 910B4 / CANN 9.1.0**：编译通过；两轮各 500 例，加 480 压力、40 偏移、34 边界复现、60 宽矩阵短行用例，合计 **1,614 次用例执行全部通过**，输出精确、输入不变、GM guard 完整。
- 另在 **Ascend910B3 仿真模型**上验证 rank12、20×64 UINT8 和批量 7×20×64 FP32 三例，输出精确、输入不变。这不是 B3 真机验证。
- 500 个共同形状相对 V7.8 的几何平均加速 **1.251×**。两版本各两轮，每轮 15 次调用去掉前 5 次，取剩余 20 个样本的中位数。完整逐形状结果见 [hardware-summary.json](hardware-summary.json)。

`local-results.txt` 中遗留的 BENCH host_us / sim910b_us 是软件模拟时间或估算，不用于上述板上性能结论；真实耗时以 hardware-summary.json 为准。

| 用例 | V7.8 μs | V7.9 μs |
| --- | ---: | ---: |
| 20×64 UINT8 | 89.951 | 3.360 |
| 批量 [7,20,64] UINT8 | 391.698 | 9.180 |
| 批量 [7,20,64] FP32 | 107.742 | 6.520 |
| [2,3,4,5,7] INT64，高维置换 | 6.370 | 4.290 |
| 5×820 FP16，DMA 边界邻点 | 190.194 | 6.620 |
| 32×32 FP32 | 2.940 | 2.690 |
| 512×512 FP32 | 8.300 | 8.470 |

不是所有形状都更快。最明显的剩余回退之一为 `nhwc_c80_p2_dt4_off32`，3.400 → 4.780 μs；Grid 选块前移本轮也没有改善 512×512 的端到端耗时。CANNJudge Test 2/4 的准确私有输入仍未知。

## 复用与交付

[regression-suite.zip](regression-suite.zip) 保存完整回归程序和严格模拟头。将其解到 ASCII 临时路径，在同目录放入当前 `code/`，使用：

```text
C:/msys64/ucrt64/bin/g++.exe -O3 -std=c++17 -I. -Imock_inc -Icode -Icode/op_kernel regression.cpp -o regression.exe
```

运行时将 `C:/msys64/ucrt64/bin` 加入 PATH。源目录本身不放测试临时文件。

最终提交包 `ConfusionTransposeD_2323_v7.9.zip`：**52,446 B、38 个条目、CRC 通过、全部 LF**。SHA-256：

```text
07403a47519f748d3824fd61466b35f2a36dd89a93eb829386078cb64c1a4959
```

本地源码、ZIP 和实际板上验证源码的清单指纹一致：`2c2c998d20618deafbda49ed52441c1211c15f2837534317924e9f3f55fb14ce`。详见 [package.json](package.json)。

板上完整原始记录位于 `/workspace/ctd_v78_hw/v79final/`，构建日志为 `/workspace/ctd_v78_hw/v79final-build.log`。V7.8 的 Judge RE 已记录；V7.9 的 Judge 状态为 **Pending**，没有将本地或板上通过当作 50/50 判题通过。
