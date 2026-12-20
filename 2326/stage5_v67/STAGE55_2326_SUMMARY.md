# 2326 Stage-5.5 打回重做记录

日期：2026-12-20。本轮只形成 **S5C V2 的部分实现**；未形成满足规格的 S5D。不能把两包标记为全部验收通过。

## S5C V2

`2326_S5C_CLEAN_SAFE_PB_V2_CLEAN38.zip` **直接以 S3A zip 为基底**，只移入 S4A 中两个 FP32 Tiny 类的 `ColdTiny noinline` 路径、3 行 Host 回滚后的 tiling、独立 FP32 key 11；四处 `EVENT_ID0` 改为 `pipe.FetchEventID(event)`。BF16 Tiny 与 `WideTiledBf16` 均保留 S3A 顺序 BF16 源码。包内 `TransDataTo5HD=0`、`PackColumns=0`、`EVENT_ID0=0`。**要求的 WideTiledBf16 32-bit 成对读取和无分支 RNE 尚未实现。**

- 64,257 B；SHA-256 `b6e2e4e773779a25da4115d87ea62397691a01ae5c9e695f0878bd0e613ff7b5`。
- `python 2326/stage5_v67/verify_stage55.py`：8,762 cases、12,684,184 values、`mismatch=0`、`byte_diff=0`，峰值 UB 181,056 B = 176.81 KiB。
- `python 2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py 2326/stage5_v67/V2/code`：PASS。
- 38 文件、纯 LF、CRC 正常、唯一 `REGISTER_TILING_DEFAULT`；包内无硬写事件 ID。`FoldColumns` 并未加入 V2；头文件类定义之前无非成员 `noinline` 符号。

## S5D 与性能推断

S5D 未生成。S3B `RawFold` 的源码有逐元素 UB 标量访问、`TinyRound`、`TinyInvStd` 的 24 轮整数开平方和除法；线上 `32.34 µs` 说明整条路径慢，但没有逐指令周期证据可把总时间精确分摊。替换为硬件向量 `Sqrt`/`Div` 时必须保持 V57A 的 FP32 sqrt、倒数与 BF16 输出舍入顺序；目前没有实现并通过 8,762 例的四行寄存器交错路径，不能承诺 0-bit 或 4–5 µs。

用户提供的 S5A 线上 `118/192` WA 排除了纯 FP32 `WholeReduceSum` BF16 方案。单次无分支 RNE 位运算不能单独证明 NaN payload、Inf、subnormal、奇宽成对读取和混精路径均与 V57A 一致。只有完整实现并运行同一对照与 910B3 CCE/sanitizer 后才可发布 S5D。

先前 `2326_S5C_CLEAN_SAFE_PB_CLEAN38.zip` 来自 S4A，含禁用指令，**作废，不可提交**。本轮未执行 910B3 性能测试、真实 CANN 编译或设备 sanitizer。未修改 `2323/code`、`2326/code`、`2327/code`、`ICT/rotate_turn.py` 或 `历史压缩包`。
