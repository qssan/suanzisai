# Ascend 910B3 Wave 4 (V60) — 全单变量隔离实测套件（Problem 2326）

所有未实测优化均严格基于 Wave 2 实机冠军 `07_V57A_TINY_W512_BRS` 做**单变量隔离**（不合包、无混杂变量），每个优化生成独立实测包，全部通过 5 门 + **32B UB 对齐强断言**校验。

## 一键实机运行（910B3）

```bash
git pull
cd 2326/wave4_v60_910b
bash run_all_910b.sh --msprof
```

- 首次运行会自动调用 `python3 generate_variants.py`，从仓库已有的 `../LayerNormV3_2326_910B_AllInOne_14Variants_Suite.zip` 提取 `07_V57A_TINY_W512_BRS` 基准并生成 **9 个独立的 38 文件单变量实测工程**（`variants/<name>/code/`）。
- 如需同时为每个变体各自导出独立 `.zip`（不合成一个包），可运行：
  ```bash
  python3 generate_variants.py --zip
  ```
- 如需只跑其中几个变体，可传前缀参数：
  ```bash
  bash run_all_910b.sh 01_V57A 07_V60D 08_V60E
  ```

## 9 个单变量隔离实测包清单

| 变体 | 相对 `01_V57A_BASE` 的单一改动 | 实机验证目标 | 5 门 + 32B UB 校验 |
| :--- | :--- | :--- | :--- |
| `01_V57A_BASE` | 无（Wave 2 实机冠军基准） | 实机对照基准 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `02_V58A_V57G_ONLY` | 仅 `V57G`（Host 预计算 `base/extra`，消除 `RunTiny` 前置除法） | 多核小 shape 启动开销 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `03_V58B_BRS192_ONLY` | 仅 `useBrs` 阈值 `128 -> 192` | `width=128` 是否回暖 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `04_V58C_DIRGROUPS4_ONLY` | 仅 `dirGroups>=4 && totalBytes<=131072` 直连多核 | `A2/A4` 去 `SyncAll` 净收益 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `05_V60B_W768_ALIGN_ONLY` | 仅 32B 对齐修复版 `512<width<1024` `VecRowSum` | 修复 `12_V57F` 的 `ACL_507035` 后的真实加速 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `06_V60C_BF16_MC2K_ONLY` | 仅 BF16 专属 2KB 多核阈值 | 小 BF16（`64x48`/`16x128`）多核收益 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `07_V60D_TINY_FLOOR_ONLY` | 仅 `RunTiny<T>` 提前 MTE2 + GM 直读标量 `g0/b0`（省 `Load1D`+`Sync<MTE2_S>`）+ `g0` 折入 `rstd32` | 专打 `T1/T2/T4` 小张量底噪（保留高精度 `Div` 与 FP16 `mean` 舍入） | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `08_V60E_EARLY_MTE3_ONLY` | 仅 `RunTiny<T>` 提前重叠 `mean`/`rstd` 的 `MTE3` 写回 | 测试 `MTE3` 与 `PIPE_V` 重叠收益 | O2 84/84 + ASan/UB/32B 84/84 + Fuzz 120/120 |
| `09_V60G_WT_BF16_VEC_PROBE` | 仅宽行 BF16（`width>2048`）向量化 Shifted One-Pass（探针） | 测宽行 BF16 实机绝对加速与精度（非安全提交版） | 0 ASan/UBSan/32B-UB 错误（探针 81/84） |
