# 2326 Stage 5
S3A 派生。A 恢复 V57A 拆核阈值，保留混精、ColdTiny 和独立 FP32 split key 11。BF16 Tiny 放宽到 512，沿用 WRS/BRS 模板，Batches、RowVarying、Wide 使用 FP32 两遍方差，仅输出转回 BF16。BF16 不派发 SplitD。B 在单核宽度不大于 64 且为 16 倍数时用 TinyRead/Write。两包均无 Gather、OrderedStep、硬编码事件和 5HD。

运行 python -B -X utf8 build.py --publish、ub.py、verify.py。两包各 38 文件，CRC/LF/注册/noinline/CCE 预检通过。每包 8800 例 13243684 值，分块 FP32 参考 BF16 逐位零差异，A/B 输出相同。线性 FP32 参考容差通过，前 8794 例有 3217 个 BF16 输出位型差异。4×48 BF16 模拟 16 次屏障。模拟 UB 164672 B，宽度 1..65536 分配上界 176128 B。模拟不覆盖真机并发 SplitD、编译和线上判分。建议先交 A，排行榜不能证明 FP32 精度口径。
