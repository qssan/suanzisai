# 2326 (`LayerNormV3`) HiDevLab 910B3 实机测速与排雷包（对齐历史 `910B3_REAL_BENCH` + `xray_910b3`）

用于在 HiDevLab 实机（Ascend 910B3 / CANN 9.1.0）零提交额度执行 35 点全量精度校验、RE/TLE 排雷与正反向配对测速。

## 35 个代表性测试点（完全对齐仓库历史实机规范）
- **T1–T5 精确明面点**（沿用 `xray_910b3/bench_2326_xray.cpp`：`4×6×8` fp32/fp16/bf16 full + fp32/bf16 scalar）
- **HT1–HT3 Hunter 点**（`4×6×8` fp16/bf16 mixed + `no_stats`）
- **A1–A4 中宽分流点**（`16×2048`、`32×1024`、`32×2048`、`64×1024`）
- **H3/H5、M5–M6、B1–B5 多批 `Batches` 点**（含曾触发 `507035` 的 `M5_512x768_fp16` 及 `G5B` 提前预取主战场）
- **W1–W3 + TR1–TR4 宽行 BF16 点**（`4×4096`、`512×768`、`512×4096` 纯/混合，直接复现/排除 `G5A` TLE）
- **SR1–SR2 & WT1–WT3 超宽点**（`16×65536 fp16`、`4×32768 fp32`、`48×40000 fp32/fp16`、`48×16384 bf16`）
- **U1–U2 非 32B 对齐地址压测**（`+4B` / `+2B` 偏移）

## 三步快速使用（正反向配对消抖）
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run_bench.sh /path/to/2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip g3b 0 '' --paired
bash run_bench.sh /path/to/2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip g5b 0 '' --paired
python3 compare_bench.py results_g3b_fwd.csv+results_g3b_rev.csv results_g5b_fwd.csv+results_g5b_rev.csv
```

## 定位 G5A TLE 或抓取 T3 `msprof`
```bash
# 只跑宽 BF16 用例定位 G5A 超时触发点（内置 240s timeout）
bash run_bench.sh /path/to/2326_G5A_SWPIPE_BATCHES_WIDEBF16_CLEAN38.zip g5a 0 TR

# 抓取 T3 (4x6x8 BF16) 真实硬件 Task Duration 与指令热点
bash run_bench.sh /path/to/2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip g3b 0 T3 --msprof
```
