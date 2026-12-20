# 2323 (`ConfusionTransposeD`) — Ascend 910B3 Wave 5 实机测试方案（基于 `G5A` 基线）

> **对齐历史实机规范**：`2323/archive/910B3_REAL_BENCH_AND_NEXT_STEPS_2323.md` 与 `2323/OPTIMIZATION_LOG_AND_ROADMAP_2323.md`
> - **平台**：Atlas A2 / Ascend 910B3，CANN 9.1.0
> - **基线**：`2323/code` 当前为线上 PB **`G2A` (`55.14 PASS`)**；本 Wave 5 以 **`G5A`**（`G2A` Host + `G3B` `HalfTile` Kernel，已由四点消融实证 `+1.47`）为对照基线。
> - **测量规范**：正反向配对 `msprof` 真实设备耗时（`Task Duration(us)`，每轮 5 warmup + 10 samples，正反双轮取 20 次中位数），外加 `--cce-enable-sanitizer` 真插桩 4 工具（`memcheck / synccheck / racecheck / initcheck`）串行验证，0 ERR 才准入。

## 一、一键在 910B3 生成全部 5 个洁净测试包

```bash
python3 2323/wave5_g5/build_wave5_zips.py
# 输出至 2323/wave5_g5/zips/（全部 38 文件纯 LF、CCE 静态门禁自动校验）
```

## 二、5 个单变量测试包矩阵

| 包名 | 优先级 | 相对 `G5A` 的唯一改动 | 必跑套件与重点观测桶 | 历史实机风险对照 |
|---|---|---|---|---|
| **`2323_G5A_G2A_HOST_PLUS_HALF5HD_CLEAN38.zip`** | 基线（明天第 1 发） | `G2A (55.14 PB)` Host + `G3B` `HalfTile`（保留原 `indexBytes = 2*size`） | `all500` + `grid608` + Stage-3 16 核心桶 + 4 模式 `mssanitizer` | 与 `G2A/G3B` 均已线上 50/50 PASS，零 RE 风险 |
| **`2323_W5_1_HALF5HD_NOPB_CLEAN38.zip`** | P0 | `HalfGrid` 与 `HalfTile` 将 `PipeBarrier<PIPE_V>()` 移出 16 列循环（各迭代写互不重叠的目的行） | 优先 4 模式 `mssanitizer`（重点 `racecheck / synccheck`）；`grid5HD` / `batch5HD_3d` / `CTD_COMPACT fp16` | 避开 `V743` 教训：仅移出写地址严格互不相交的 5HD 循环，循环尾仍保留 `PipeBarrier<PIPE_V>()` |
| **`2323_W5_2_GRID_NONPOW2_STEP_CLEAN38.zip`** | P0 | `SelectGridHost` `span` 扩展为 `{8,16,32,48,64,96,128,160,192,256,320,384,512}`，解锁 `step = 384/640/768/1280` 走 `wholeRow + ownerUnit` 进入 `CTD_GRID` 5HD | `all500` + `grid608` + 新增 ViT 非 2 幂专项（`256x192`, `512x192`, `768x384`, `1024x384`, `512x320`, `256x640` `fp16/fp32`） | `wholeRow` 已由 `ownerUnit = perLine` 保证 512B 核间互斥；仍须过 `mssanitizer` 与 0 ULP |
| **`2323_W5_3_FLAT_CAP32K_4D_CLEAN38.zip`** | P1 | `FlatPlan` 4D+ 张量单核上限从 `128 KiB` 降至 `32 KiB`（不触碰 2D/3D） | `all500` + Stage-3 `T1..T5`（防回归）+ `32–128 KiB` 4D/5D/6D 专项 | 仅改 4D+ 阈值，不影响 2D/3D 已验证小包路径 |
| **`2323_W5_4_GRID_5HD_W256_CLEAN38.zip`** | P1 | 仅对 `fp16` `HalfGrid` 5HD（无 LUT、UB 富余）放宽 `width` 上限 `128 → 256`，仍受 `2 * depth * size <= 172 KiB` 硬守卫 | `grid608`（重点盯 `i2_1024x2048_fp16`, `i3_run*`, `256x256/512x512`）+ 4 模式 `mssanitizer` | **历史警示**：`V745` 证明无 bank-pad 的通用 `W=256` 会因 Gather bank 冲突回退 `-0.58%`；本包严格限定到不走 Gather 的 `HalfGrid` 5HD，须实机验证无回归 |

## 三、910B3 实机必测核心桶（承接 Stage-3 画像）

- **全量回归**：`all500`（500 例）+ `grid608`（608 例），统计正反配对 GM、`>5%` 变慢例数。
- **Stage-3 16 个核心画像桶**：`RE_fp16_65568`、`T1..T5`、`grid5HD`、`batch5HD_3d`、`batch5HD_4d`、`grid_{1024x512,256x1024,512x512}_{aligned,off32}`、`NLAST`、`unit_fp32_131072`。
- **Wave 5 新增专项桶**：
  - ViT/LLM 非 2 幂 `step`：`[256,192]`, `[512,192]`, `[768,384]`, `[1024,384]`, `[512,320]`, `[256,640]`（`fp16/fp32`，`aligned` & `off32`）。
  - 4D/5D `32–128 KiB`：`[4,8,16,32]`, `[2,16,32,64]`, `[2,4,8,16,32]`（`fp16/fp32`）。

## 四、历史已证伪禁区汇总（Wave 5 严禁重复触碰）

- Wave 1–4 证伪：`K10A`（`-3.66%`）、`K4A/K4B` 二次 Gather、全局 `TQue<2>`（`V746 -1.69%`）、纯 `TQue<1/2>`（`V754 0.9961×`）、无 bank-pad 通用 `W=256`（`V745 -0.58%`）、`V760` 三段跨 tile 预取、`V763` Compact bank-pad（`0.9906×`）、硬编码 `180KB` `usePad`（线上 RE）。
- 12/20 线上消融证伪：`MakePlan` `grain = 4096`（`G4B -1.57`）、`ConfigureRect` `indexBytes = size/8`（`G4A ~-3.7`）、`ClipBand` 放宽至 `step < 512 / n1 > 1 / CTD_STRIDED`（`G3A -0.66`）。
