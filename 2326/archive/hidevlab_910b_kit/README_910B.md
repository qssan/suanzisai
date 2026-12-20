# 2326 LayerNormV3 — HiDevLab 910B 实机压测与 `msprof` 采数套件

## 1. 一键编译 + 全量 31 用例实板测速 & 非对齐排雷
```bash
bash run_910b_bench.sh /path/to/code
```
包含：
- **T1–T5 公开形状**（`4×6×8` FP32/FP16/BF16/scalar，同步打印 BF16 相对串行参考 & FP32 参考误差）
- **网格体检揪出的 4 个 `LOW_CORES` 异常点**（`16×2048 FP32`、`32×1024 FP32`、`32×2048 FP16`、`64×1024 FP16`，目前 V50 仅跑 2–4 核）
- **奇数/非对齐宽与中等隐藏形状**（`255/300/500/199/700/768`）
- **宽行与 `SplitReductionD` 形状**（`4×4096`、`16×65536`、`48×40000`）
- **5 个非 32B 对齐 GM 指针偏移压力用例**（`+2B/+4B/+32B`，0 ACL 报错即安全）

## 2. 一键抓 `msprof` 流水剖面（定位 Scalar / MTE2 / MTE3 / Vector 占比）
```bash
# 抓 T1（看首个 MTE2 前 Scalar 占比，验证 V53H 收益）
bash run_910b_bench.sh /path/to/code T1 --msprof

# 抓 T3 / T5（看 BF16 310 次 PipeBarrier 占比）
bash run_910b_bench.sh /path/to/code T3 --msprof

# 抓非对齐奇数宽 H18（看 MTE2/MTE3 DataCopyPad 占比）
bash run_910b_bench.sh /path/to/code H18 --msprof
```

## 3. 交错 A/B 测速纪律（参考 2323 实板经验）
- 对候选版与 V50 基线各跑 2 轮交错执行（`V50 → Cand → Cand → V50`），每次 5 次热身 + 20 次中位数，避免单窗口 I-cache 冷热噪声误判。
