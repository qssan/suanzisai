# Ascend 910B3 Wave 4 (V60) — 全单变量隔离实测套件（Problem 2326，14 变体全覆盖）

所有未实测优化（含 Wave 3/4 新方向 + 之前积压的 5 项 V53 单变量优化）均严格基于 Wave 2 实机冠军 `07_V57A_TINY_W512_BRS` 做**单变量隔离**（不合包、无混杂变量），并通过 5 门 + **32B UB 对齐强断言**校验。

## 一键实机运行（910B3）

```bash
git pull
cd 2326/wave4_v60_910b
bash run_all_910b.sh --msprof
```

- 仅跑 P0 高优项：`bash run_all_910b.sh 01_V57A 02_V58A 03_V58B 04_V58C 05_V60B 06_V60C 07_V60D 08_V60E`
- 仅跑 P1 积压项：`bash run_all_910b.sh 01_V57A 10_V53B 11_V53D 12_V53E 13_V53G 14_V53I`
- 导出 14 个独立 `.zip`：`python3 generate_variants.py --zip`

## 14 个单变量隔离实测包清单

| 优先级 | 变体 | 相对 `01_V57A_BASE` 的单一改动 | 实机验证目标 | 5 门 + 32B UB 校验 |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | `01_V57A_BASE` | 无（Wave 2 实机冠军基准） | 对照基准 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `02_V58A_V57G_ONLY` | 仅 `V57G`（Host 预计算 `base/extra`，省 `RunTiny` 前置除法） | 多核小 shape 启动开销 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `03_V58B_BRS192_ONLY` | 仅 `useBrs` 阈值 `128 -> 192` | `width=128` 是否回暖 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `04_V58C_DIRGROUPS4_ONLY` | 仅 `dirGroups>=4 && totalBytes<=131072` 直连多核 | `A2/A4` 去 `SyncAll` 净收益 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `05_V60B_W768_ALIGN_ONLY` | 仅 32B 对齐修复版 `512<width<1024` `VecRowSum` | 修复 `12_V57F` 的 `ACL_507035` 后的真实加速 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `06_V60C_BF16_MC2K_ONLY` | 仅 BF16 专属 2KB 多核阈值 | 小 BF16（`64x48`/`16x128`）多核收益 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `07_V60D_TINY_FLOOR_ONLY` | 仅 `RunTiny<T>` 提前 MTE2 + GM 直读标量 `g0/b0` + `g0` 折入 `rstd32` | 专打 `T1/T2/T4` 小张量底噪 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P0** | `08_V60E_EARLY_MTE3_ONLY` | 仅 `RunTiny<T>` 提前重叠 `mean`/`rstd` 的 `MTE3` 写回 | 测试 `MTE3` 与 `PIPE_V` 重叠收益 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P1** | `10_V53B_CAP20K_ONLY` | 仅放宽 `Batches` UB 上限（FP32 `19456->20224`，FP16 `->15360`） | 减少大 batch 轮次 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P1** | `11_V53D_H18_1MB_ONLY` | 仅 `dirGroupsFb>=16` 直连阈值 `262KB -> 1MB` | `H18` 类中等偏大 shape 去 `SyncAll` | 84/84 + ASan/32B + Fuzz 120/120 |
| **P1** | `12_V53E_WIDETILED_ONLY` | 仅 `WideTiled` `maxCacheW=32768` + `wtTile=10240` + `PIPE_V` epilogue | 宽行消除 `V_S->S_V` 乒乓 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P1** | `13_V53G_RV_CAP_ONLY` | 仅 `RowVaryingVec` UB 上限 `10240/7680` + 首批 `LoadRvBatch` 重叠 | RowVarying 路径加速 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P1** | `14_V53I_ALIGNED_DATACOPY_ONLY` | 仅全路径 32B 对齐快速 `DataCopy`/`Write1DAl`/`Load1DAl` | 跳过 `DataCopyPad` 降低写回开销 | 84/84 + ASan/32B + Fuzz 120/120 |
| **P2 (探针)** | `09_V60G_WT_BF16_VEC_PROBE` | 仅宽行 BF16（`width>2048`）向量化 Shifted One-Pass | 探针：宽行 BF16 实机绝对加速与精度 | 0 ASan/UBSan/32B 错误（探针 81/84） |
