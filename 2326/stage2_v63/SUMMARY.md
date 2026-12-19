# 2326 LayerNormV3 阶段 2

母包为 LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip。三个候选均保留 TinyFast 宽度上限 512 和 BlockReduceSum。

| 候选 | 增量 | 字节 | SHA-256 |
|---|---|---:|---|
| S2A | FP32 混精权重直读、宽 BF16 单行及多行向量顺序归约、通用广播冷数据修复 | 61967 | 1698dcd2ab895e72f6e569a6e8c0bb304e05339fec94e979170b027ba57ba00c |
| S2B | OrderedStep 使用 AddImpl、CastImpl 和 PIPE_V 屏障，保留 CPU 分支 | 62124 | bb9972466699d894d9305ed43e88982f09931a3572306814384c6bec32f88903 |
| S2C | 沿用约定文件名。每次 Tiny 调用保留一个 TPipe 和一次 InitBuffer，使用 TinyRead、TinyWrite、EVENT_ID0。BF16 在行数不超过 16 且宽度为 16 的倍数时使用 TinyTranspose，其余走 Gather | 62639 | 69167481c0a3ed2544459fc858f1e50eedf240b56f09c89e7dd6421078477d7d |

## 广播与校验

对 x=[4,6,8]、权重 [4,1,8]，参数周期为零，通用索引需要 shape 和 [8,0,1] 步长。V57A 的 Host 写入和设备读取条件漏掉此路径，可能使用未初始化的冷数据。现两端均包含不规则广播，删除固定形状特化。CPU 测试手工设置真实步长，执行 Row、ColdFold、ParamIndex 和 Affine，覆盖同精度和 FP32 权重。Host 选路条件另做静态检查。实机 507035 是否消失仍需复测。

运行 python -X utf8 build.py --publish、python -X utf8 verify_bf16_exact.py、python -X utf8 build.py。每个成品 ZIP 独立通过 34 例、3,224,928 个输出值，0 mismatch。测试范围内 UB 峰值 177,984 B，距 190 KiB 上限余 16,576 B。三个包均通过 check_bisheng_cce.py、38 文件、code/ 根、0 CR、唯一注册和 CRC 检查。

BF16 用独立 RNE 位级模型按列从左至右逐步舍入，对 y、mean、rstd 逐位比较。FP32、FP16 分别按 1e-4、1e-3 乘以 (1+|参考值|) 验收。本机缺少 ml_dtypes，未直接调用该库。CPU 模拟不覆盖 CANN 编译、工作区跨核同步或实机时延。建议先测 S2A 广播及宽行，再测 S2B 顺序归约，最后对照 S2C 的 T1–T5 与宽度 128/256/512。
