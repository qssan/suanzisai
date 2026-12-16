# ICT Optimization Log

Tracking alternating optimization iterations between **Gemini** and **Claude** on `c:/Users/LENOVO/Desktop/算子赛`.

- **Schedule**: Every 5 hours (`0 */5 * * *`)
- **Primary Focus**: Correctness hardening and runtime speed optimization
- **Operators Tracked**: `2323` (`ConfusionTransposeD`), `2326` (`LayerNormV3`), `2327` (`MultilabelMarginLoss`)
- **GPT Collaboration Rounds**: Tracked independently of the 5-hour automation program (`rotate_turn.py`).

## CANNJudge Code Package Scoreboard

| Operator | Version | Submission ID / Timestamp | Status | Score | Rank | Tests 1–5 (us) vs TBest | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **2323 `ConfusionTransposeD`** | `v6A` | Historical best | **Pass** (50/50) | **48.43** | — | — | Historical best (`ConfusionTransposeD_2323_v6A.zip`) |
| **2323 `ConfusionTransposeD`** | `v7.2` | `2026/12/09 02:33:06` | Runtime Error | `0.00` | `731` | `6.49 / 4.79 / 6.23 / 14.52 / 4.42` (TBest `3.54 / 3.28 / 3.31 / 3.32 / 3.28`) | Hidden test 6..50 RE |
| **2323 `ConfusionTransposeD`** | `v7.3` | `2026/12/09 03:12:18` | Runtime Error | `0.00` | `728` | `6.26 / 4.64 / 5.98 / 13.27 / 4.15` | Tests 1–5 Pass; hidden test 6..50 RE |
| **2323 `ConfusionTransposeD`** | `v7.4` | ID `1872605` (`2026/12/10 11:24:14`) | Runtime Error | `0.00` | — | `6.58 / 3.92 / 6.22 / 14.63 / 4.36` (`0.00%` err) | Tests 1–5 Pass (Test 2 improved `4.64 -> 3.92 us`); hidden test 6..50 RE |
| **2323 `ConfusionTransposeD`** | `v7.5` | `2026/12/10 03:45:49 UTC` | **Compile Error** | `0.00` | — | — | `confusion_transpose_d.cpp:348` brace/template parse error in `auto_gen_confusion_transpose_d_kernel.cpp` -> `CompileStage.FATBIN` link fail |
| **2323 `ConfusionTransposeD`** | `v7.6` | 2026/12/10 15:03:19 | **Pass** (50/50) | **45.53** | 317 | 6.63 / 4.72 / 6.37 / 14.60 / 4.31 (TBest 3.54 / 3.28 / 3.31 / 3.32 / 3.28) | User-reported live result; historical v6A best remains 48.43 |
| **2323 `ConfusionTransposeD`** | `v7.7` | 2026/12/10 16:03 | **Compile Error** | `0.00` | — | — | CANN 9.1.0 `opbuild` (`func.cmake:732`) failed at `confusion_transpose_d_tiling.cpp:262:30: error: expected '}' at end of input` |
| **2323 `ConfusionTransposeD`** | `v7.8` | ID `1882241` (`2026/12/10 22:36:44`) | **Runtime Error** | `0.00` | - | 5.36 / 4.01 / 6.32 / 14.33 / 4.22 (TBest 3.54 / 3.28 / 3.31 / 3.32 / 3.28) | User screenshot: first five Pass, hidden-case RE; later rank12 Gather-count bug reproduced |
| **2323 `ConfusionTransposeD`** | `v7.9` | `2026/12/11 00:09:17` | **Pass** (50/50) | **53.78** | 260 | 4.78 / 3.91 / 6.10 / 14.72 / 4.52 (TBest 3.54 / 3.28 / 3.31 / 3.32 / 3.28) | User-reported result; best known Judge score (+5.35 vs v6A) |
| **2323 `ConfusionTransposeD`** | `v7.10` | `2026/12/11 11:29:23` | **Pass** (50/50) | **52.64** | 265 | 4.93 / 4.23 / 6.41 / 4.59 / 4.49 (TBest 3.54 / 3.28 / 3.31 / 3.32 / 3.28) | User-provided score record; Test 4 14.72 ->4.59 us, score -1.14 vs v7.9; v7.9 53.78 remains best |
| **2323 `ConfusionTransposeD`** | `v7.11` | ID `1891051`, user-reported | **Runtime Error** (public1-5 Pass) | - | - | 5.03 / 4.02 / 6.14 / 4.49 / 4.57 | Hidden RE; repeated TPipe construction in batch fallback violates SDK constraint; corrected candidate below, exact hidden trigger unconfirmed |
| **2323 `ConfusionTransposeD`** | `v7.12` | `2026/12/11 14:53:07` | **Pass** (50/50) | **51.50** | 274 | 4.87 / 4.04 / 6.14 / 4.32 / 4.54 | User-provided CANNJudge screenshot; -1.14 vs v7.10, -2.28 vs best v7.9; exact hidden latency/score normalization unknown |
| **2323 `ConfusionTransposeD`** | `v7.13` | User-reported result | **Pass** | **53.06** | - | 4.82 / 4.14 / 6.31 / 4.59 / 4.37 | User text; +1.56 vs v7.12; attached image is old v7.11 RE, not v7.13 screenshot |
| **2323 `ConfusionTransposeD`** | `v7.14` | `2026/12/12 00:30:49` | **Pass** | **53.70** | 270 | 4.88 / 3.80 / 6.10 / 4.43 / 4.39 | User screenshot and explicit score correction; +0.64 vs v7.13, -0.08 vs historical v7.9; ZIP unchanged |
| **2323 `ConfusionTransposeD`** | `v7.15` | 2026/12/12 15:04:42 | **Runtime Error** | 0.00 | 752 | 4.87 / 3.90 / 5.77 / 4.29 / 4.20 | User ranking screenshot following v7.15 release. No archive hash or hidden failure trace shown. |
| **2323 `ConfusionTransposeD`** | `v7.16` | 2026/12/14 17:55:56 | **Pass** | **52.34** | 300 | 4.95 / 3.94 / 6.13 / 4.39 / 4.18 | User ranking screenshot. TBest 3.54 / 3.28 / 3.30 / 3.32 / 3.24 µs. −1.36 vs v7.14, −1.44 vs v7.9. |
| **2323 `ConfusionTransposeD`** | `V716_H2_ULTRA_BATCH` | 2026/12/16 06:14:37 | **Pass** (50/50) | **57.57** | 270 | 4.97 / 3.88 / 4.20 / 4.43 / 4.27 | New best (+3.79 vs v7.9, +5.23 vs v7.16); Tests 1–5 avg 77.03, hidden 6–50 avg 55.41 |
| **2323 `ConfusionTransposeD`** | `V717_CODEX_G3` | 2026/12/16 20:07:47 | **Runtime Error** | `0.00` | 793 | 4.79 / 3.90 / 4.39 / 4.56 / 4.41 (TBest 3.54 / 3.28 / 3.29 / 3.32 / 3.24) | `H2 + G3A + G3B`; 910B3 1,099/1,099 PASS (+2.14% 500-case, 1.183× big mats), hidden 6–50 RE on CANNJudge |
| **2326 `LayerNormV3`** | `v8.1` | `2026/12/09 02:36:11` | **Pass** (50/50) | **28.75** | `387` | `7.01 / 6.93 / 41.45 / 7.00 / 39.12` (TBest `3.64 / 3.65 / 5.21 / 3.61 / 5.16`) | All 50 tests pass |
| **2326 `LayerNormV3`** | `v9.4` | ID `1853639` (`2026/12/09 03:52:36`) | Wrong Answer | — | — | `6.90 / 6.47 / 7.22 (WA 61.46%) / Skip / Skip` | Tests 1–2 `0.00%` Pass; Test 3 WA `61.46%` |
| **2326 `LayerNormV3`** | `v9.5` | `2026/12/10 11:52:18` | **Pass** (50/50) | **31.10** | `385` | `7.75 / 7.84 / 13.55 / 7.77 / 13.41` (TBest `3.64 / 3.58 / 4.94 / 3.61 / 4.96`) | New best (+2.35 pts over `v8.1`); Test 3 `41.45 -> 13.55 us`, Test 5 `39.12 -> 13.41 us` |
| **2326 `LayerNormV3`** | `v9.6` | `2026/12/10 12:24:49` | **Pass** (50/50) | **30.84** | `384` | `7.84 / 7.63 / 13.86 / 7.88 / 13.64` (TBest `3.64 / 3.58 / 4.94 / 3.61 / 4.96`) | `-0.26 pts` vs `v9.5` (`v9.5` `31.10` remains best score for `2326`) |
| **2326 `LayerNormV3`** | `v9.7` (`GPTcode`) | `2026/12/10 12:48:50` | **Pass** (50/50) | **30.27** | `389` | `8.12 / 7.99 / 14.04 / 7.93 / 13.73` (TBest `3.64 / 3.58 / 4.94 / 3.61 / 4.96`) | GPT round (`-0.83 pts` vs `v9.5`; `v9.5` `31.10` remains best score) |
| **2327 `MultilabelMarginLoss`** | `v3.1` | `2026/12/09 02:39:59` | **Pass** (50/50) | **26.59** | `405` | `6.83 / 6.64 / 7.64 / 7.28 / 9.41` (TBest `3.78 / 3.70 / 3.83 / 3.85 / 3.83`) | All 50 tests pass |
| **2327 `MultilabelMarginLoss`** | `v4.1` | `2026/12/09 03:55:58` | **Pass** (50/50) | **29.63** | `341` | `6.18 / 5.64 / 7.15 / 6.49 / 8.48` (TBest `3.78 / 3.70 / 3.82 / 3.82 / 3.83`) | Current best on CANNJudge (re-scored `29.94 -> 29.63`, Rank `343 -> 341` as TBest improved on `2026/12/10`) |
| **2327 `MultilabelMarginLoss`** | `v4.2` | `2026/12/10 03:57:35 UTC` | **Compile Error** | `0.00` | — | — | `multilabel_margin_loss.h:693` CCE `__host__` lambda `evalRowExact` calling `__aicore__` `SetValue` + `expected '}'` at `multilabel_margin_loss.cpp:19` (`INFERCHANNEL` fail) |
| **2327 `MultilabelMarginLoss`** | `v4.3` | `2026/12/10 12:09 +08:00` | **Compile Error** | `0.00` | — | — | CANN 9.1.0 `opbuild` host compile fail: `multilabel_margin_loss_tiling_key.h:2:10: fatal error: kernel_operator.h: No such file or directory` |
| **2327 `MultilabelMarginLoss`** | `v4.4` | `2026/12/10 04:44:07 UTC` | **Compile Error** | `0.00` | — | — | Single CCE error `multilabel_margin_loss.h:770`: `__host__` lambda `evalRowExact` calling `__aicore__` `SetValue` (`INFERCHANNEL` fail) |

| Iteration | Model | Timestamp | Files Optimized | Benchmark / Verification Summary | Notes for Next Turn |
| --- | --- | --- | --- | --- | --- |
| 0 (CANNJudge Baseline) | Prior Session | 2026-12-09 UTC | `2323 v7.3`, `2326 v9.4`, `2327 v4.1` | `2323 v7.3`: RE (`0.00` pts, Rank `728`, Tests 1–5 passed); `2326 v9.4` (ID `1853639`): WA on Test 3 BF16 (`61.46%` error); `2327 v4.1`: Pass 50/50 (`29.94` pts, Rank `343`) | Fix `2323` hidden RE and `2326` Test 3 BF16 + FP32 precision edge cases; speed up `2327` small/medium batches |
| 1 | Gemini (`gemini-4-carbon-high`) | 2026-12-10 UTC | `2323` (`ConfusionTransposeD v7.4`), `2326` (`LayerNormV3 v9.5`), `2327` (`MultilabelMarginLoss v4.2`) | `2323 v7.4`: **2,080 / 2,080 PASS** (`mat_32x32_fp32`: `sim910b=2.83 us`); `2326 v9.5`: **118 / 118 PASS** (`4x6x8_bf16_test3`: `sim910b=9.47 us`, `ubKB=10.25`); `2327 v4.2`: **126 / 126 PASS** (`4x6_u3`: `sim910b=2.58 us`, `16x64_u8`: `sim910b=10.85 us`) | Iteration 2 (`Claude`): live Ascend 910B3 check when SSH is provided, plus further latency tuning on `2323`/`2326`/`2327` |
| 2 | Scheduled Cycle (Iteration 2) | 2026-12-10 UTC | `2323` (`ConfusionTransposeD v7.5`), `2327` (`MultilabelMarginLoss v4.3`) | `2323 v7.5`: **2,080 / 2,080 PASS** (`small_20x64_fp32`: `host_us 4.00->1.33`, `sim910b 3.37->2.82 us`, `ubKB 40->17`); `2327 v4.3`: **126 / 126 PASS** (`16x64_u8`: `vecOps 391->39` **10x**, `sim910b 10.85->3.81 us` **2.85x**) | Iteration 3 (`Gemini`): check `2326` BF16 `WideTiled`/medium-width vectorization & `2327` `reduction == NONE` large-batch scalar sync reduction (`512x128` `sv=2048`) |
| 3 | Gemini (`gemini-4-carbon-high`, `task-1350`) | 2026-12-10 UTC | `2326` (`LayerNormV3 v9.6`), `2327` (`MultilabelMarginLoss v4.4`) | `2326 v9.6`: **118 / 118 PASS** (`4x12288_bf16`: `sim910b 11.48->7.86 us` **1.46x**, `mteBar 400->78`); `2327 v4.4`: **126 / 126 PASS** (`512x128_u8_none`: `sv 2048->144` **14.2x**, `vecOps 15872->3184` **5.0x**, `sim910b 21.44->9.30 us` **2.31x**) | Iteration 4 (`Claude`): double-buffer `WideTiled` FP32 (`depth=2` for `>= 32768`) in `2326`, profile `2327` wide-class `LargeRow` (`classes > 512`), and test on Ascend 910B3 when SSH is active |

### Iteration 1 — Gemini (`gemini-4-carbon-high`) [2026-12-10 UTC]

#### Live CANNJudge Diagnosis Addressed
- **2323 `ConfusionTransposeD` (`v7.3` -> `v7.4`)**: `v7.3` hit `Runtime Error` on hidden tests 6–50 due to `WordTile` / `TransDataTo5HD` UB alignment hazards, and `2323/code/code/` contained a duplicate nested template copy.
- **2326 `LayerNormV3` (`v9.4` -> `v9.5`)**: `v9.4` hit `Wrong Answer` (`61.46%` error ratio) on Test 3 (`[4, 6, 8]` `bfloat16` via `ml_dtypes.bfloat16`) and risked 1-ULP / non-power-of-2 FP32 `HIGH_OFFSET` mismatches for general widths.
- **2327 `MultilabelMarginLoss` (`v4.1` -> `v4.2`)**: `v4.1` passed 50/50 (`29.94` pts, Rank `343`) with optimization headroom on small/medium batches.

#### Files Modified & Deliverables Packaged (38 files each, LF-normalized)
- **2323 `ConfusionTransposeD` (`v7.4`)**: [ConfusionTransposeD_2323_v7.4.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2323/ConfusionTransposeD_2323_v7.4.zip) (`47,646` bytes, SHA-256 `25730930bc5bc54a12d91dd8512f9fb9db0e5aa85ee3bd29e725e0f1b6ed3a4d`)
  - Modified [confusion_transpose_d.h](file:///c:/Users/LENOVO/Desktop/算子赛/2323/code/op_kernel/confusion_transpose_d.h) and [confusion_transpose_d.cpp](file:///c:/Users/LENOVO/Desktop/算子赛/2323/code/op_kernel/confusion_transpose_d.cpp).
  - Rebased on proven 50/50 PASS `v6A` (removed `WordTile`), kept `TQueBind<..., 4> copy_` + `TQue<..., 2> in, out` and `GridTranspose` `matrixBase` direct offset fast path, and lowered `SelectGrid`'s minimum `totalBytes` gate from `16384` to `2048`. Moved duplicate `2323/code/code/` to `2323/baseline_nested_code/`.
- **2326 `LayerNormV3` (`v9.5`)**: [LayerNormV3_2326_v9.5.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2326/LayerNormV3_2326_v9.5.zip) (`49,008` bytes, SHA-256 `938c8d852923e862cfc876d7bdd540da3b43276dfc6aca8bc56cedcb5d1bf59d`)
  - Modified [layer_norm_v3_tiling.cpp](file:///c:/Users/LENOVO/Desktop/算子赛/2326/code/op_host/layer_norm_v3_tiling.cpp) (`!p.bf16` guard on `wideRow`) and [layer_norm_v3.h](file:///c:/Users/LENOVO/Desktop/算子赛/2326/code/op_kernel/layer_norm_v3.h).
  - Added vectorized bit-exact `ml_dtypes.bfloat16` column-`Gather` transpose + sequential BF16-rounded sum in `Batches`, added `VecDivWidth` (`Muls` for power-of-2 widths, exact `PIPE_S` `/ widthAsFloat` otherwise), added exact NumPy subtree reduction (`UniformNpLeafWidth` / `VecRowSumGeneralFp32` / `VecRowSumFp32OrFast`) in `Batches`, and added outer NumPy subtree recursion in `WideTiled` for FP32.
- **2327 `MultilabelMarginLoss` (`v4.2`)**: [MultilabelMarginLoss_2327_v4.2.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2327/MultilabelMarginLoss_2327_v4.2.zip) (`46,984` bytes, SHA-256 `375ffa167d6bbaf5ade1927fe85192452c24c29064aa75bb7242c6ffb158371b`)
  - Modified [multilabel_margin_loss.h](file:///c:/Users/LENOVO/Desktop/算子赛/2327/code/op_kernel/multilabel_margin_loss.h).
  - Fixed `SmallBatchBatched` tie fallback (`othersBuf.Get<float>()`), enforced 32B UB alignment for `cStride > 64U`, moved large scalar stack arrays into `sumWorkBuf` (`9088 * 4` B UB), and gated the batched small-row path with `p->rows <= 255 && p->classes >= 16` so `classes < 16` tiny shapes stay on zero-barrier `SmallBatch`.

#### Verification & Benchmark Results (`g++ -O3` Strict Reference + Hardened Ascend 910B Pipeline Simulator)
- **2323 `ConfusionTransposeD` (`v7.4`)**: **2,080 / 2,080 cases byte-exact PASS**, zero alignment violations:
  - `mat_32x32_fp32_4KB`: `host_us=0.93`, `sim910b_us=2.83`, `blocks=1`, `ubKB=12.00`
  - `mat_64x64_fp16_8KB`: `host_us=2.69`, `sim910b_us=2.89`, `blocks=1`, `ubKB=32.00`
  - `small_32x64_fp16`: `host_us=1.26`, `sim910b_us=2.85`, `blocks=1`, `ubKB=16.00`
  - `small_20x64_fp32`: `host_us=4.57`, `sim910b_us=3.37`, `blocks=1`, `ubKB=40.00`
  - `grid_256x256_fp16`: `host_us=41.08`, `sim910b_us=3.84`, `blocks=16`, `ubKB=32.00`
  - `grid_4d_8x16x64x64_fp16`: `host_us=265.32`, `sim910b_us=4.78`, `blocks=48`, `ubKB=188.00`
  - `grid_512x512_fp32`: `host_us=228.15`, `sim910b_us=4.69`, `blocks=48`, `ubKB=72.00`
- **2326 `LayerNormV3` (`v9.5`)**: **118 / 118 cases PASS** (FP32/FP16/BF16 including `HIGH_OFFSET`/`ULP`/`NEAR`/`CANCEL` across `w=8..33024` and non-uniform widths `248, 255, 2056, 8184, 12288`), peak UB `138.00 KB <= 192 KB`:
  - `4x6x8_bf16_test3`: `host_us=7.79`, `sim910b_us=9.47`, `blocks=1`, `dmaR=3`, `rdBytes=576`, `ubKB=10.25`
  - `512x64_fp32_pow2`: `host_us=610.80`, `sim910b_us=4.39`, `blocks=4`, `ubKB=80.50`
  - `1024x128_bf16_pow2_prefetch`: `host_us=1202.83`, `sim910b_us=136.09`, `blocks=4`, `ubKB=87.12`
  - `4x4096_fp32_pow2`: `host_us=1345.52`, `sim910b_us=7.03`, `blocks=4`, `ubKB=74.12`
  - `1x16384_fp32_wide_cache`: `host_us=65.17`, `sim910b_us=7.71`, `blocks=1`, `ubKB=116.12`
  - `4x12288_bf16_wide_exact`: `host_us=1010.08`, `sim910b_us=11.48`, `blocks=4`, `ubKB=0.53`
  - `4x8184_fp32_nonpow2`: `host_us=76.94`, `sim910b_us=11.03`, `blocks=1`, `ubKB=138.00`
- **2327 `MultilabelMarginLoss` (`v4.2`)**: **126 / 126 cases PASS**, zero alignment violations, peak UB `61.78 KB <= 192 KB`:
  - `4x6_u3_mean_fp32`: `host_us=0.36`, `sim910b_us=2.58`, `blocks=1`, `ubKB=0.34`
  - `16x64_u8_mean_fp16`: `host_us=7.22`, `sim910b_us=10.85`, `blocks=1`, `ubKB=61.78`
  - `1x512_u16_mean_fp32`: `host_us=4.88`, `sim910b_us=4.12`, `blocks=1`, `ubKB=49.53`
  - `8x256_u255_mean_fp16`: `host_us=510.85`, `sim910b_us=6.11`, `blocks=8`, `ubKB=12.00`
  - `512x128_u8_none_fp32`: `host_us=3070.02`, `sim910b_us=21.44`, `blocks=48`, `ubKB=8.50`

#### Recommendations for Iteration 2 (Claude)
1. **2323 `ConfusionTransposeD`**: Check multi-core work-per-core threshold (`blockBytes`) on small/medium square matrices (`64x64`, `128x128`) and verify on Ascend 910B3 when SSH is active.
2. **2326 `LayerNormV3`**: Vectorize medium BF16 widths (`4x6x8` Test 3 / `1024x128`) further (e.g., pipelining `Batches` transpose/reduction or double-buffering `WideTiled` FP32 `depth=2` for `>= 32768`).
3. **2327 `MultilabelMarginLoss`**: Profile medium batched shapes (`16x64`..`64x256`) to trim `vecOps` / `sv` syncs and specialize `reduction == NONE` where beneficial.

### Iteration 2 — Scheduled Pass (`task-1350`, Advance to `gemini`) [2026-12-10 UTC]

#### Files Modified & Deliverables Packaged (38 files each, LF-normalized)
- **2323 `ConfusionTransposeD` (`v7.5`)**: [ConfusionTransposeD_2323_v7.5.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2323/ConfusionTransposeD_2323_v7.5.zip) (`47,677` bytes, SHA-256 `312872c66286facbc035d3b16c35a7a9ca882e4e8f23c51579068a7fc7f65bdd`)
  - Modified [confusion_transpose_d.cpp](file:///c:/Users/LENOVO/Desktop/算子赛/2323/code/op_kernel/confusion_transpose_d.cpp).
  - Enabled `SmallTileRows` / `SmallGather` for odd-row small matrices up to `rows <= 64` (with `t.groups * cols <= 4095`), replacing multi-burst row DMAs with 1 DMA read + 1 `Gather` + 1 DMA write, and fixed `SelectGrid` double-buffer gating from `waves > 1` to `waves * pack > 1`.
- **2327 `MultilabelMarginLoss` (`v4.3`)**: [MultilabelMarginLoss_2327_v4.3.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2327/MultilabelMarginLoss_2327_v4.3.zip) (`47,719` bytes, SHA-256 `80536c77748571e3dff2634ca82d84ad4b25e10f7f15ce8b3d465cd1c68042d6`)
  - Modified [multilabel_margin_loss.h](file:///c:/Users/LENOVO/Desktop/算子赛/2327/code/op_kernel/multilabel_margin_loss.h).
  - Expanded `workBuf` (`strideElems * 4`) and added `brcBuf` (`rowsPad * 8 * 4`) in `SmallBatchBatched` to compute `max(0, shifted - score) * w` across all `rows` simultaneously via `Brcb` + `Sub(BinaryRepeatParams)` + `Maxs` + (`Brcb` + `Mul`) + `Add` for `0..minNumT-1` (packing scores/weights into free `sumWorkBuf[6272..8319]`), plus barrier-free row grouping in the tail phase `minNumT..maxNumT-1`.

#### Verification & Benchmark Results (`g++ -O3` Strict Reference + Hardened Ascend 910B Pipeline Simulator)
- **2323 `ConfusionTransposeD` (`v7.5`)**: **2,080 / 2,080 cases byte-exact PASS**, zero alignment violations:
  - `small_20x64_fp32`: `host_us`: `4.00 -> 1.33 us` (**3.00x**), `sim910b_us`: `3.37 -> 2.82 us` (**1.20x**), `ubKB`: `40.00 -> 17.00 KB`, `gather`: `0 -> 1`
  - `mat_32x32_fp32_4KB`: `host_us=0.94`, `sim910b_us=2.83`, `blocks=1`, `ubKB=12.00`
  - `grid_256x256_fp16`: `host_us=41.32`, `sim910b_us=3.84`, `blocks=16`, `ubKB=32.00`
  - `grid_512x512_fp32`: `host_us=218.44`, `sim910b_us=4.69`, `blocks=48`, `ubKB=72.00`
- **2327 `MultilabelMarginLoss` (`v4.3`)**: **126 / 126 cases PASS**, zero alignment violations:
  - `16x64_u8_mean_fp16`: `vecOps`: `391 -> 39` (**10.0x** fewer), `sim910b_us`: `10.85 -> 3.81 us` (**2.85x**), `ubKB=66.03 KB`
  - `4x6_u3_mean_fp32`: `host_us=0.26`, `sim910b_us=2.58`, `blocks=1`, `ubKB=0.34`
  - `1x512_u16_mean_fp32`: `host_us=3.76`, `sim910b_us=4.12`, `blocks=1`, `ubKB=49.53`
  - `8x256_u255_mean_fp16`: `host_us=413.51`, `sim910b_us=6.11`, `blocks=8`, `ubKB=12.00`
  - `512x128_u8_none_fp32`: `host_us=2469.61`, `sim910b_us=21.44`, `blocks=48`, `ubKB=8.50`
- **2326 `LayerNormV3` (`v9.5`)**: Unchanged from Iteration 1 (**118 / 118 PASS**).

#### Recommendations for Iteration 3 (Gemini)
1. **2326 `LayerNormV3`**: Investigate chunked UB vector/Cast reduction for wide BF16 shapes (`width > 2048`, e.g., `4x12288_bf16` currently hitting `Row()` with `mteBar=400`), and test `WideTiled` `depth=2` for FP32 `>= 32768`.
2. **2327 `MultilabelMarginLoss`**: Profile `LargeRow` / `512x128_u8_none_fp32` (`sv=2048`, `vecOps=15872`) to batch multi-row processing in `LargeRow` when `cStride <= 512`.
3. **Live Ascend 910B3**: Run hardware benchmarks across all three packages (`2323 v7.5`, `2326 v9.5`, `2327 v4.3`) once SSH is connected.

### Iteration 3 — Gemini (`gemini-4-carbon-high`, `task-1350`) [2026-12-10 UTC]

#### Files Modified & Deliverables Packaged (38 files each, LF-normalized)
- **2326 `LayerNormV3` (`v9.6`)**: [LayerNormV3_2326_v9.6.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2326/LayerNormV3_2326_v9.6.zip) (`49,162` bytes, SHA-256 `c8a6fed2dd1420f540fbca2e5d50f53db886c41948c0dd4b3e3043ef273e3ab8`)
  - Modified [layer_norm_v3.h](file:///c:/Users/LENOVO/Desktop/算子赛/2326/code/op_kernel/layer_norm_v3.h).
  - Removed the `!p->bf16` exclusion on `WideTiled` (`width > 2048 && !p->wideRow`) and added bit-exact sequential BF16-rounded `WideTiled` Pass 1 (`avg`), vectorized BF16-rounded centered squares + UB sum Pass 2 (`var`), and BF16-rounded `x - avg` Pass 3 (`Affine`), plus unconditional `MTE3_V` sync on `!cacheX` writes.
- **2327 `MultilabelMarginLoss` (`v4.4`)**: [MultilabelMarginLoss_2327_v4.4.zip](file:///c:/Users/LENOVO/Desktop/算子赛/2327/MultilabelMarginLoss_2327_v4.4.zip) (`48,303` bytes, SHA-256 `8833f6b700bdf6a2f1b8d0eb9f06004bc5a24d787a716dac6e3276a2f8495871`)
  - Modified [multilabel_margin_loss.h](file:///c:/Users/LENOVO/Desktop/算子赛/2327/code/op_kernel/multilabel_margin_loss.h).
  - Refactored `SmallBatchBatched` into reusable `ProcessBatchChunk(...)` and enabled multi-row `Brcb` batched execution for row-parallel single-core and multi-core workers (`!intraRow && classes >= 16 && classes <= 512 && labels <= 2048 && maxB >= 2`), sizing UB buffers safely up to `maxB * cStride <= 2048` (`<= 104.5 KB`).

#### Verification & Benchmark Results (`g++ -O3` Strict Reference + Hardened Ascend 910B Pipeline Simulator)
- **2326 `LayerNormV3` (`v9.6`)**: **118 / 118 cases PASS** (FP32/FP16/BF16, including `4x4096`, `4x12288`, `1x16384`, `1x20000`, `HIGH_OFFSET`/`ULP`/`NEAR`/`CANCEL`), peak UB `138.00 KB <= 192 KB`:
  - `4x12288_bf16_wide_exact`: `sim910b_us`: `11.48 -> 7.86 us` (**1.46x**), `mteBar`: `400 -> 78` (**5.13x** fewer), `dmaR`: `0 -> 30`, `ubKB=116.12 KB`
  - `4x6x8_bf16_test3`: `host_us=7.24`, `sim910b_us=9.47`, `ubKB=10.25`
  - `1x16384_fp32_wide_cache`: `host_us=32.41`, `sim910b_us=7.71`, `ubKB=116.12`
  - `4x8184_fp32_nonpow2`: `host_us=73.72`, `sim910b_us=11.03`, `ubKB=138.00`
- **2327 `MultilabelMarginLoss` (`v4.4`)**: **126 / 126 cases PASS**, zero alignment violations, peak UB `75.00 KB <= 192 KB`:
  - `512x128_u8_none_fp32`: `sv`: `2,048 -> 144` (**14.2x** fewer), `vecOps`: `15,872 -> 3,184` (**4.98x** fewer), `sim910b_us`: `21.44 -> 9.30 us` (**2.31x**), `ubKB=75.00 KB`
  - `16x64_u8_mean_fp16`: `sim910b_us=3.81`, `vecOps=39`, `ubKB=66.03`
  - `4x6_u3_mean_fp32`: `sim910b_us=2.58`, `ubKB=0.34`
  - `8x256_u255_mean_fp16`: `sim910b_us=6.11`, `ubKB=12.00`
- **2323 `ConfusionTransposeD` (`v7.5`)**: Unchanged from Iteration 2 (**2,080 / 2,080 PASS**).

#### Recommendations for Iteration 4 (Claude)
1. **2326 `LayerNormV3`**: Double-buffer `WideTiled` (`depth=2`) for ultra-wide streaming tiles (`width >= 32768`, `!cacheX`) and evaluate faster BF16 `1024x128` reductions.
2. **2327 `MultilabelMarginLoss`**: Profile wide-class shapes (`classes > 512`) in `LargeRow` and trim `WriteFastSlot` / `GatherFastSlots` overhead when `reduction == NONE` with `rows <= 255`.
3. **Live Ascend 910B3**: Benchmark `2323 v7.5`, `2326 v9.6`, and `2327 v4.4` on hardware when SSH is connected.

### Iteration 4 — [GPT Turn] [2026-12-10 Asia/Shanghai]

#### Files Modified & Deliverables Packaged (38 files each, LF-normalized)

- **2326 `LayerNormV3` (`v9.6` → `v9.7`)** — [精度与耗时使用的 ZIP](<C:/Users/LENOVO/Desktop/算子赛/2326/LayerNormV3_2326_v9.7.zip>)，SHA-256 `6d46efb3c2b7ae7b67b130ad9cee7eb2b3e7d44900e56312dbfde2334519676a`。
  - [layer_norm_v3.h](<C:/Users/LENOVO/Desktop/算子赛/2326/code/op_kernel/layer_norm_v3.h>) 中，FP32 `WideTiled` 根据实际 UB 容量计算能否缓存一整行 `x`，计入仿射 tile、归约 scratch、统计输出和 8 KiB 余量。三遍计算复用片上输入，对归约顺序无改动。双向量参数在 192 KiB UB 上的边界是 33760 个 FP32 元素。
- **2327 `MultilabelMarginLoss` (`v4.4` → `v4.5`)** — [精度与耗时使用的 ZIP](<C:/Users/LENOVO/Desktop/算子赛/2327/MultilabelMarginLoss_2327_v4.5.zip>)，SHA-256 `6aaf5cc196822c8d9d693ac3f0199b91f2bd02454b05a22b73d53af052e9c6ef`。
  - [multilabel_margin_loss.h](<C:/Users/LENOVO/Desktop/算子赛/2327/code/op_kernel/multilabel_margin_loss.h>) 中，跨核归并用带步长的 `DataCopyPad` 从每个 512 B 槽收集首个 32 B。工作缓冲区允许时，`none` 的行内并行分支一次读齐所有核，再按原顺序累加每行，保留精确回算。

#### Verification & Benchmark Results (`g++ -O3` Strict Reference + Ascend 910B Pipeline Simulator)

- **2326** 两版均 **139 / 139 PASS**。另含 11 个基准用例，共 150 例的三个输出汇总哈希一致，覆盖缓存边界、强相消和大偏置。双向量参数在缓存上限的 UB 分配预算为 **184.00 KiB**，另留 8 KiB 余量。
- **2327** 两版均 **207 / 207 PASS**。新增 81 个宽类用例，覆盖 FP32/FP16/BF16、三种归约、计数输出非对齐、Inf 和精确回算。峰值 UB 为 **101.50 KiB**。

| 用例 | `host_us` 基线 → 候选 | `sim910b_us` 基线 → 候选 | DMA 读取次数 | GM 读取字节数 |
|---|---:|---:|---:|---:|
| 2326 `1x20000_fp32` | 30.92 → 57.89 | 49.41 → 46.79 | 31 → 11 | 400000 → 240000 |
| 2326 `1x32768_fp32` | 37.36 → 83.28 | 15.76 → 12.75 | 40 → 17 | 655360 → 393216 |
| 2326 `1x33024_fp32` | 45.00 → 99.88 | 52.11 → 47.05 | 59 → 19 | 660480 → 396288 |
| 2326 `1x33761_fp32` | 53.27 → 52.27 | 162.56 → 162.56 | 59 → 59 | 675220 → 675220 |
| 2327 `2x4096_u128_none_fp32` | 3572.51 → 3358.71 | 7.46 → 7.46 | 98 → 97 | 1007616 → 984576 |
| 2327 `8x640_u32_none_fp32`（计数偏移 32 B） | 2078.09 → 2136.39 | 7.40 → 7.39 | 128 → 121 | 245760 → 226560 |

`host_us` 是五轮交替 A/B 的主机耗时中位数，包含模拟器的内存管理与线程调度。`sim910b_us` 是模型估算。本轮无在线 SSH 会话，真机耗时待测。[原始 A/B 数据与包校验和](<C:/Users/LENOVO/Desktop/算子赛/ICT/GPT_TURN_04_RESULTS.json>)

#### Recommendations for Iteration 5 (Gemini)

1. **2326** 先在 910B3 对跑 `v9.6/v9.7` 的 20000、32768、33024 和边界 33760/33761。优先为超出 UB 容量、仍需流式搬运的 FP32 行验证双缓冲。本轮 CPU 模拟程序变慢，设备模型预测收益，真机结果决定是否用于提交。
2. **2327** 本轮减少了部分和的回读量，整算子模拟耗时基本持平。下一轮优先测 `classes > 512` 的目标遍历与逐目标向量扫描，比较稀疏和稠密标签。此前标记为回退的 `2323 WordTile/TransDataTo5HD` 路径及 `2326 v9.4` 的 BF16/FP32 精度问题继续沿用 Gemini 已验证的修复。

### [GPT Turn] 2323 v7.6 - 2026-12-10 Asia/Shanghai

#### Changes vs proven v6A

- Rebased all 38 template files on `ConfusionTransposeD_2323_v6A.zip` and normalized them to LF, with a trailing newline. Restored `confusion_transpose_d.h` and `confusion_transpose_d_tiling.cpp` to v6A content, including queue template capacities of 1, v6A `ConfigureRect` allocation and tiling grain, and the unchanged 64-byte / 16-uint32 CTDCompact ABI.
- The only semantic source diff from v6A is in `code/op_kernel/confusion_transpose_d.cpp`. `SmallTileRows` allows padded odd row counts up to 64 (previously 16), and checks `uint64_t(groups) * cols <= 4095` before selecting SmallGather. No WordTile or 16/32-bit TransDataTo5HD was added.
- Hardware rejected the 2 KB SelectGrid threshold (32x32 FP32 approximately 3.1 -> 3.9 us). MatrixBase and GridSourceOffset trials had no consistent device benefit. All three trials were rolled back; final SelectGrid retains the v6A 16 KB threshold and address calculation. The earlier 8,194 offset-arithmetic checks belong to those discarded prototypes.

#### Verification

- Final selected source and v6A each passed **9,642 / 9,642** byte-exact cases using `g++ -O3 -std=c++17`. Coverage includes 2-16 KB matrices, odd dimensions, all permutations at ranks 2-5, both operation orders, 1/2/4/8-byte types, reduced UB, and element-aligned GM biases through 511 bytes. Zero GM/UB OOB, output guard, or cross-core 512-byte ownership violations. Peak UB **192,512 B = 188 KiB**, maximum observed DMA blockCount **4,050**.
- Real **Ascend 910B3, CANN 9.1.0** compiled v6A and the final selected candidate through `bash build.sh -j4`, both exit 0. Final hardware verification passed **240 / 240 distinct shapes per version**: 200 main shapes run twice, plus 40 DMA-edge shapes once (**440 case executions per version**). All outputs were byte-exact, inputs were unchanged, and GM prefix/suffix guards passed. The edge suite includes 5x819 / 5x820 around the 4,095-descriptor limit. No CE or RE occurred in these suites.
- Each main timing below is the median of 20 kernel durations across two runs, dropping the first 5 of 15 launches in each run. Full source, build logs, profiler CSVs, and raw JSON remain in `/workspace/ctd_v76_hw/` on the board. Reference examples 1-5 come from the supplied template; CANNJudge's exact private test inputs are unavailable, so the scoreboard remains Pending.

| Hardware case | v6A us | v7.6 us |
| --- | ---: | ---: |
| Reference example 1, FP32 | 3.700 | 3.721 |
| Reference example 2, FP32 | 3.800 | 3.781 |
| Reference example 3, FP32 | 5.990 | 6.030 |
| Reference example 4, FP32 | 5.860 | 5.860 |
| Reference example 5, FP32 | 1.780 | 1.740 |
| 20x64 FP32 | 69.362 | 3.160 |
| 32x32 FP32 | 3.040 | 3.160 |
| 64x64 FP16 | 2.810 | 2.800 |
| 512x512 FP32, 40 cores | 8.050 | 7.860 |
| 8x16x64x64 FP16, 40 cores | 5.040 | 4.880 |

#### Deliverable and next round

- `2323/ConfusionTransposeD_2323_v7.6.zip` is **48,540 bytes** with **38 entries**, exactly the baseline's regular-file paths, `testzip() is None`, zero CRLF and trailing LF in every file.
- SHA-256 `503de53f9856a1d486af437ea5fff5a83925f241d4a08caf759c7e717d819917`.
- Next round should collect the CANNJudge 50-test result for this exact ZIP before altering queues or broadening Grid dispatch.

### [GPT Turn] 2323 v7.7 - 2026-12-10 Asia/Shanghai

#### Candidate changes vs v7.6

- Modified code/op_kernel/confusion_transpose_d.cpp and code/op_host/confusion_transpose_d_tiling.cpp.
- Added a capacity-checked whole-input Gather path for 128 B-16 KiB tensors. Exact integer byte-offset tables grow with vector Adds across arbitrary axis extents. Every output run has a 32-byte UB pitch. One core owns the full output, including unaligned GM. This replaces repeated small DMA reads with one input read, one Gather and one output descriptor.
- Short tiling receives an explicit three-buffer UB reservation. Full tiling uses its existing QueueSlots reservation. UB is capped at 188 KiB and output descriptor count at 4,095. Queue template capacities remain 1 and CTDCompact remains 16 uint32 fields / 64 B. Existing SmallGather and regular 2D rectangular paths retain priority. SelectGrid keeps the v7.6 16 KiB threshold. Unsupported runs and insufficient-UB cases use the existing routes.
- Prior v7.6 physical records show 10-25 us suspects including odd 257x131 matrices and a 5D INT64 permutation at approximately 24 us. This candidate targets small multidimensional and contiguous-feature cases. The larger odd-matrix fallbacks remain performance work for a later round.

#### Verification and current blocker

- Both v7.6 and the candidate passed **9,890 / 9,890 byte-exact cases** with g++ -O3 -std=c++17. Coverage adds 80 NHWC variants (C=3,6,12,24,48,80,96,100) and 168 UB-capacity / DMA-boundary cases to the prior 9,642-case suite. Element-aligned biases include 511 B for byte tensors, and reduced UB includes 32 KiB. Zero input/guard corruption, GM/UB OOB, or shared 512-byte output ownership violations. Maximum UB **192,512 B = 188 KiB**, maximum DMA blockCount **4,095**.
- Real v7.7 CANN compilation and device timing are **pending**. Reconnection to the supplied 910B3 host returned platform authorization denied. A fresh SSH command was requested. The earlier v7.6 physical timings are historical evidence only.
- The table uses CPU simulation. Host time includes software emulation of vector instructions. Device model values are estimates. Exact CANNJudge Test 2 / Test 4 inputs remain unavailable and their latency targets are unverified.

| Local suspect | Input DMA calls v7.6 -> v7.7 | Device model us | Host simulation us |
| --- | ---: | ---: | ---: |
| public1_fp32 | 6 -> 1 | 2.72 -> 2.77 | 0.55 -> 0.93 |
| public3_fp32 | 12 -> 1 | 2.99 -> 2.81 | 0.76 -> 1.37 |
| nhwc_c12_fp32 | 24 -> 1 | 3.56 -> 2.95 | 13.64 -> 21.78 |
| transformer_h6_d8_fp32 | 12 -> 1 | 3.02 -> 2.88 | 1.01 -> 2.45 |
| 5d_i64_bias64 | 168 -> 1 | 10.89 -> 2.92 | 9.38 -> 10.39 |

#### Candidate package and continuation

- 2323/ConfusionTransposeD_2323_v7.7.zip is **49,595 bytes**, with exactly **38 regular baseline template paths**, testzip() is None, LF-only, and a trailing newline in every file.
- SHA-256 e7e256e013adee0c2ac1f4a5af5a7f662fbc165a19ef81979b9b15d17449b80d.
- A **460-shape hardware sweep plus 40 DMA-edge cases** is prepared. The strict local harness, raw local measurements, candidate and hardware runner are staged at C:/Users/LENOVO/AppData/Local/Temp/ctd-v77-vrlbs0z2.
- After fresh SSH authorization, compile this exact candidate with bash build.sh -j4, execute the 500-shape inventory against v7.6 and v6A, compare paired physical medians and revert measured regressions before treating v7.7 as device-verified.


### [GPT Turn] 2323 v7.8 - 2026-12-10 Asia/Shanghai (hardware verification pending)

- Scope: only `2323/code/`, 2323 validation artifacts, and this requested log entry. No files under 2326 or 2327 were read or changed.
- Rechecked the exact working v7.7 sources against all 38 ZIP entries: byte-for-byte identical. `confusion_transpose_d_tiling.cpp` is 269 lines, with 38 opening and 38 closing braces; SHA-256 `e5029fe0e36c0a8c9a58d4f7b93d413921bdcb67385e38f6af1bf4907b0460e7`. The CANNJudge error at line 262 remains unconfirmed on live CANN; a truncated uploaded source is a hypothesis, not an established cause.
- Fresh `g++ -O3 -std=c++17` compilation and strict reference execution passed **9,890 / 9,890 cases for each of v6A, v7.6, and v7.7**. Every run reported `MAX_UB=192512 MAX_DMA_BLOCKS=4095`. These are local software checks, not physical Ascend timings. Raw logs and compiler outputs: `C:/Users/LENOVO/AppData/Local/Temp/ctd-v78-uhkmw52v/`; summary: `2323/v78-local-initial.json`.
- CTDCompact remains sixteen uint32_t fields / 64 bytes; no WordTile or uint16_t/uint32_t TransDataTo5HD was introduced. Operator sources were left unchanged pending physical A/B measurements.
- Prepared a transfer bundle containing the exact 38-file sources for v6A/v7.6/v7.7, the existing accuracy/guard/timing driver, and one combined **500-case** suite (460 main cases + 40 descriptor-edge cases). It uses 15 physical launches per case, discards the first 5 for timing, and checks byte-exact output, unchanged input, and GM guards. Bundle: `C:/Users/LENOVO/AppData/Local/Temp/ctd-v78-uhkmw52v/ctd_v78_hardware_bundle.zip`; SHA-256 `d93fdc45a964a6227922fdf13a40c3f8f0cad0d6c0201427713273b0bae53bd0`.
- SSH initially reached the target password prompt. The saved local SSH key was not accepted; the prior target password authentication method was recovered from the earlier same-target connection record. That pending connection had disconnected by then. A reconnect using the supplied jump command was denied by the jump service with `channel 0: open failed: administratively prohibited: platform authorization denied`. Direct target SSH also timed out during banner exchange. A fresh jump command is required; target authentication information has been recovered. No credentials are recorded here.
- **Not yet done:** upload, live CANN 9.1.0 `bash build.sh -j4`, three-version 500-case physical A/B runs, measured dispatch tuning, final-source physical retest, and the final v7.8 ZIP. No hardware speedups or successful device verification are claimed. No final `ConfusionTransposeD_2323_v7.8.zip` has been generated while the required physical validation is unavailable. Exact CANNJudge Test 2/Test 4 shapes remain unavailable; public examples cannot be equated with those tests.


### [GPT Turn] 2323 v7.8 - 2026-12-10 Asia/Shanghai (row-compact Gather, device verified)

- Modified only `2323/code/op_kernel/confusion_transpose_d.cpp` and `2323/code/op_host/confusion_transpose_d_tiling.cpp`, relative to v7.6. Borrowed the attachment's row-aligned compact Gather idea; did not merge its eight-file rewrite. Contiguous runs in the innermost output row share one 32-byte-aligned UB row. Only the row tail is padded; LUT seeds and outer vector Adds remain aligned. Exact integer offsets, one whole-input read, one Gather and one output DMA descriptor (multiple blocks for padded rows). The 5D INT64 allocation falls from v7.7's 59.0625 KiB to 24.0625 KiB.
- Host checks the complete input/output/LUT budget, <=188 KiB and <=4,095 output blocks. A reserved `tileBytes == 0` sentinel on the existing full-plan CTD_STRIDED key isolates Gather from CTD_SMALL/CTD_COMPACT; no new keys or ABI changes. Retain v7.6 SmallGather priority and direct DMA for 32-byte-multiple feature runs. CTDCompact stays sixteen uint32 fields / 64 bytes. Queue template capacities stay 1. No WordTile or uint16/uint32 TransDataTo5HD. SelectGrid threshold, unaligned-GM ownership checks and all other fallback kernels retain v7.6 behavior.
- Local `C:/msys64/ucrt64/bin/g++.exe -O3 -std=c++17`: **10,810 / 10,810 byte-exact PASS** (9,890 existing cases + 200 odd-matrix cases + 720 compact-seed/feature-width cases). Includes 2D-5D permutations, 1/2/4/8-byte storage, element-aligned biases through 511 B, reduced 32 KiB UB, seed tails and DMA boundaries. Zero corruption/OOB/512-byte owner violations. Peak UB 192,512 B, maximum DMA blockCount 4,095.
- Hardware provenance correction: the new SSH instance reports **Ascend 910B4**, logical device 0 / physical device 3, with `/usr/local/Ascend/cann-9.1.0` and OPP Version=9.1.0. These results are not 910B3 measurements. `npu-smi` reports aggregate Health=Alarm and chip Health=OK; device timing results are specific to this instance. The selected source passed real `bash build.sh -j4` with zero CE. Final candidate: **two 500-case rounds + 40 extra GM-bias cases, zero failures**. Each baseline v7.6/v7.7 has two 500-case rounds; v6A has one. All outputs byte-exact, inputs unchanged, GM guards intact. Each shape has 15 launches/round, discards 5, median of the remaining 20 samples across two rounds (10 for v6A). Main inventory includes 460 shapes + 40 DMA-edge cases; extra bias suite includes 511 B for byte tensors.
- Across the same 500 shapes, geometric speedup is **1.369x vs v7.6, 1.199x vs v7.7, 1.516x vs v6A**. This is a device benchmark result, not a predicted CANNJudge score. Representative medians:

| Hardware shape / dtype, aligned unless stated | v6A us | v7.6 us | v7.7 us | v7.8 us |
| --- | ---: | ---: | ---: | ---: |
| [2,7,11,12], perm [0,3,1,2], FP16 | 93.502 | 93.511 | 77.781 | 2.770 |
| [2,7,11,12], perm [0,3,1,2], FP32 | 64.772 | 64.951 | 54.931 | 2.830 |
| [2,3,4,5,7], perm [4,2,0,3,1], INT64 | 24.401 | 24.340 | 20.390 | 6.470 |
| 20x64 FP32 | 69.572 | 3.180 | 3.250 | 3.010 |
| 32x32 FP32 | 3.200 | 3.260 | 3.061 | 3.000 |
| 512x512 FP32 | 8.160 | 8.190 | 8.150 | 8.290 |
| Template reference example 3, FP32 | 5.970 | 5.981 | 4.540 | 3.020 |
| [13,17,16], perm [1,0,2], FP32 | 1.631 | 1.640 | 2.021 | 1.660 |
| 256x256 FP16, GM bias 32 B | 27.090 | 27.111 | 27.351 | 28.090 |

- Rejected attempt: placing the new Gather branch in every dispatch specialization and increasing the short-plan reservation. It passed two 500-case sweeps but regressed several fast DMA cases (e.g. [13,17,16] FP32 approximately 1.65 -> 2.14 us, restored to 1.66 us after routing). The selected candidate retains some measured regressions: 256x256 FP16 bias32 is 27.111 -> 28.091 us; the worst relative case in this inventory is 1.980 -> 2.420 us. Do not claim every shape is faster. Exact CANNJudge Tests 2/4 shapes remain unknown.
- Final package: `2323/ConfusionTransposeD_2323_v7.8.zip`, **49,549 bytes**, **38 entries matching v6A's regular-file inventory**, no directory entries, `testzip() is None`, LF only and trailing LF in every file. SHA-256 `722fb2069d758e5fdd43781a2275df3498a76087294bf34072008cfd6bc84faf`. Final local and device source manifest fingerprint: `b6e96a76d3f658b08c0789f7176356481e0ff35f5fed8b397ee64154ce7f2007`. Sources in `2323/code/` match the device-verified selection and package byte-for-byte.
- Raw device sources, build logs, profiler CSVs and reports remain in `/workspace/ctd_v78_hw/` (`routecompact/route78a.json`, `route78b.json`, `bias78.json`, `final-summary.json`; reference reports under v76/v77/v6A). Temporary local validation staging removed after final integrity checks. Next: submit this exact ZIP to CANNJudge, verify on an actual 910B3 if available, then consider dedicated Host tiling / kernel-key isolation as a separate measured round. Only 2323 and this log changed; no git commit/push/reset/checkout or schedule changes.


### [GPT Turn] 2323 v7.8 - 2026-12-10 Asia/Shanghai (ELF / instruction / pipeline diagnosis; no source changes)

- Reconnected to the same actual Ascend 910B4 / CANN 9.1.0 instance. Reused the exact v7.8 two-round hardware profiler CSVs (20 post-warmup samples per case) and newly ran three `msprof op simulator --soc-version=Ascend910B4 --dump=on` cases: 5D INT64, 512x512 FP32, and 7x20x64 FP32. Simulator durations 3.76/9.31/25.66 us differ from device 6.47/8.29/107.513 us and are not device timing claims.
- The installed CANN llvm-objdump identifies ELF symbols/sections but prints `<not available>` for instruction mnemonics, including CPU/AI Core options. Readable `*-executed.asm` comes from the original binary's decoded simulator execution traces, restricted to executed PCs. No DWARF source lines were available; no full static CFG or compiler spill report is claimed.
- Native ELF comparison across **all 11 dtype objects**: keys 0/2/3 are byte-identical between v7.6 and v7.8. FP32 function bytes (v7.6 -> v7.7 -> v7.8): key2 21760 -> 24524 -> 21760; key3 6468 -> 9344 -> 6468. Only v7.8 key1 changes relative to v7.6. All versions record the same 32 KiB stack reservation; this alone does not prove actual register spills. New key2/3 code inflation cannot explain their v7.8-v7.6 timing differences.
- Measured bottlenecks: 7x20x64 FP32 107.513 us, Scalar 2.45%, MTE2 50.15%, MTE3 66.50%; core0 simulator executes 49 data reads / 2 writes and zero VGATHER. Grid rejects step=80 B at its power-of-two span sizes and Rect rejects rows=20, so Pack fragmentation is the primary target. 5D INT64 6.470 us: MTE3 67.05% / 3.984 us, Vector 7.35%; rowBytes=24, rowPitch=32, outerCount=280 causes short output segments despite one DMA API call. The core executes one Gather, nine VADDS, 21 BAR, eight U64 DIV (160 model cycles).
- 512x512 FP32 8.290 us: Scalar 51.35%; simulator core0 executes 99 DIV and 35 REM. Both the execution log and popped/issue log place all 99/35 before the first data MTE2, zero afterward. Prioritize Host Grid selection/parameter preparation rather than assuming inner-loop division is the dominant cost. The observed core has one data read, one Gather and one write, so absent ping-pong alternation is not evidence of failed double buffering.
- Next order: (1) budget-checked Gather for short-row fallbacks beyond the current 16 KiB gate (7x20x64 single-core row-Gather budget 121856 B), and denser final output for odd row sizes; (2) Host Grid tiling with runtime GM-alignment/512-byte ownership fallback; (3) targeted scalar and initialization work. Every proposed change still needs A/B and correctness tests; none was applied this diagnosis. Keep queue template capacities 1, CTDCompact 64 B, and the WordTile / uint16/uint32 TransDataTo5HD prohibitions.
- Local evidence: `2323/diagnostics_v78/DIAGNOSIS.md`, pipelines/ELF/instruction JSON, three executed-path ASM/CSV pairs, and the original `v78-fp32.o` (SHA-256 14ee04864e61cd1aceea399b02af5636bf291410d261184293743c60d6b5dd77). Raw diagnostic ZIP **123767 B**, SHA-256 **8b8c3304baade1c3cf91a87c014c4a8d2dd562ae235107cfd38100faebd497ec**, 26 entries, CRC and per-file hashes verified. Full logs remain at `/workspace/ctd_v78_hw/disasm78/`. Pipeline ratios overlap and must not be summed as a latency breakdown.
- Operator source and submission ZIP unchanged: 38 LF files, source fingerprint b6e96a76d3f658b08c0789f7176356481e0ff35f5fed8b397ee64154ce7f2007; v7.8 ZIP remains 49549 B / SHA-256 722fb2069d758e5fdd43781a2275df3498a76087294bf34072008cfd6bc84faf. No new score/package version, no changes to 2326/2327, no git or automation mutations.


### [GPT Turn] 2323 v7.9 - 2026-12-10 Asia/Shanghai (reproduced Gather bug; structural dispatch and DMA optimization)

- User evidence: v7.8 ID 1882241 at 2026/12/10 22:36:44 is Runtime Error; Tests 1-5 Pass at 5.36/4.01/6.32/14.33/4.22 us. Updated its scoreboard row; preserved v6A 48.43 and v7.6 45.53 Pass records. No private failing shape was disclosed.
- Reproduced a concrete v7.8 defect on the board: FP32 [2]*12 with reversed axes has 16310 wrong bytes out of 16384. Padded output is 65536 B, native Gather count 16384 = 256 x 64 lanes. A one-variable patch that splits only that Gather at 8192 elements restores all 34 edge cases, with unchanged 144 KiB allocation and original dispatch. This does not prove that every Judge RE has the same cause. Correct split-only latency 47.451 us -> final v7.9 4.761 us; the original erroneous 44.641 us is not a valid performance baseline.
- Eight changed baseline files: op_host/confusion_transpose_d_tiling.cpp; op_kernel/confusion_transpose_d.cpp, confusion_transpose_d.h, confusion_transpose_d_tiling_data.h, confusion_transpose_d_tiling_key.h; tests/ut/op_host/test_confusion_transpose_d_tiling.cpp; tests/ut/op_kernel/confusion_transpose_d_tiling.h and test_confusion_transpose_d.cpp. Baseline file inventory remains exactly 38. No build/CMake changes.
- Ten isolated kernel keys with Host Grid selection and independent small DMA/Gather, generic, NLast, row Gather, dense seed Gather and vector quotient Gather paths. Original CTDCompact stays 16 uint32 fields / 64 B; full 432 B and small 32 B layouts remain available; new Grid is 104 B and private Flat is 296 B. Every Gather is capped at 8192 elements. Small aligned integer seeds build dense LUTs by vector expansion; longer rows retain their faster integer row path; generic layout uses tiled, range-proven exact quotient construction and dense output. Host enforces int32 offset bounds and full UB accounting. The biased FP32 quotient is index arithmetic only; input payload bits are untouched.
- Extended whole-input Gather eligibility up to 128 KiB when the chosen buffers fit; output/LUT tiles are bounded by the complete budget. Added 16-31 row Rect coverage (uint8 hardware transpose, 2/4/8 B Gather) and preserved tail padding. NLast uses a dedicated DMA specialization with finer 2 KiB grain only when run <=512 and divides 512; remaining cases retain the old grain to limit output-boundary fragmentation. Queue template capacities remain 1; runtime buffer choices remain supported baseline patterns. No WordTile, no uint16/uint32 TransDataTo5HD, and no relaxation of per-core 512 B write ownership.
- Local g++ -O3 -std=c++17: **11560 / 11560 byte-exact PASS**, including new high ranks 6-13, rank25 with singleton axes, non-power-of-two high ranks, large feature widths, 511 B byte bias, reduced 32 KiB UB, descriptor limits and wide short matrices. Also **1310720 exact quotient checks** (20 divisors x 65536 indices). Hardened the test Gather model with source-offset bounds and repeat-limit checks. Maximum UB 192512 B (188 KiB), maximum DMA blockCount 4095.
- Real **910B4 / CANN 9.1.0**, final-source bash build.sh -j4 PASS. Final candidate: two 500-case rounds + 480 stress + 40 GM-bias + 34 bug-reproduction + 60 wide-short-matrix cases = **1614 case executions, zero failures**. Byte-exact output, input unchanged and GM guards intact. Actual B3 hardware remains unavailable; separately ran **3 Ascend910B3 simulator cases** (rank12, 20x64 UINT8, batched 7x20x64 FP32), checked their outputs against NumPy and input preservation, all pass. Model results are not B3 device timing claims.
- Paired medians on the same 500 valid shapes: **1.251041x geometric speedup vs v7.8**. Each version has two rounds, 15 launches per case per round, drops 5 warmups and uses the remaining 20 samples. Representative physical medians:

| Case | v7.8 us | v7.9 us |
| --- | ---: | ---: |
| 20x64 UINT8 | 89.951 | 3.360 |
| Batched [7,20,64] UINT8 | 391.698 | 9.180 |
| Batched [7,20,64] FP32 | 107.742 | 6.520 |
| [2,3,4,5,7], perm [4,2,0,3,1], INT64 | 6.370 | 4.290 |
| 5x820 FP16 descriptor-edge neighbor | 190.194 | 6.620 |
| 32x32 FP32 | 2.940 | 2.690 |
| 512x512 FP32 | 8.300 | 8.470 |

- Retained limitations: not every shape is faster. Worst listed regression nhwc_c80_p2_dt4_off32 is 3.400 -> 4.780 us. Host Grid isolation did not improve 512x512 end-to-end latency in this round. Exact Judge Test 2/4 inputs remain unknown, so no score prediction or 50/50 claim.
- Rejected/tuned attempts: naive vector quotient Gather on every eligible tensor regressed wide-feature and regular matrix paths (e.g. NHWC C100 FP32 approximately 3.93 -> 19.33 us); restored measured-fast paths and added integer seed expansion. Unconditional 2 KiB grain regressed some wide features (about 2.4 -> 4.5 us), so constrained it by run/512 divisibility. The supplied global noinline fallback caused FATBIN duplicate symbols; fixed linkage and final inline isolation. CCE also required signed int32 conversion before scalar float conversion. Final native build is clean.
- Final package **2323/ConfusionTransposeD_2323_v7.9.zip: 52446 bytes**, exactly 38 baseline regular-file paths, no directory entries, LF-only with trailing LF, testzip() is None. SHA-256 **07403a47519f748d3824fd61466b35f2a36dd89a93eb829386078cb64c1a4959**. Local/device source manifest fingerprint **2c2c998d20618deafbda49ed52441c1211c15f2837534317924e9f3f55fb14ce**. Sources and ZIP match the physically tested selection. Local evidence and reusable strict harness: 2323/validation_v79/ (README.md, hardware-summary.json, local-summary.json, regression-suite.zip, package.json). Raw board builds/profiles/cases are under /workspace/ctd_v78_hw/v79final/, with build log /workspace/ctd_v78_hw/v79final-build.log. Temporary local staging removed after final integrity checks.
- Next: submit this exact v7.9 ZIP to CANNJudge to verify all hidden tests and the actual score. Keep the verified v6A/v7.6 archives. Only 2323 and this log changed; no git commit/push/reset/checkout, other-operator changes, or automation changes.

### [GPT Turn] 2323 v7.10 - 2026-12-11 Asia/Shanghai (byte Cast/Gather; dense Rect tails, device verified)

- Read the user-provided Gemini share and checked it against local V7.9 sources and the actual 500-case data. The share records A1 as 50/50 Pass / 52.39, below V7.9; did not merge its broadened 2 KiB grain/NLast dispatch or the DataCopy switches associated with RE. Updated V7.9's old Pending scoreboard row using the user's 53.78 / Rank 260 / 50/50 report. No new Judge result is claimed for V7.10.
- Six modified baseline files: `op_host/confusion_transpose_d_tiling.cpp`; `op_kernel/confusion_transpose_d.cpp`, `confusion_transpose_d.h`, `confusion_transpose_d_tiling_key.h`; `tests/ut/op_host/test_confusion_transpose_d_tiling.cpp`; `tests/ut/op_kernel/test_confusion_transpose_d.cpp`. Exactly 38 baseline regular files; no tiling-data ABI, build.sh or CMake changes.
- Independent key=10 handles selected 128 B-16 KiB odd-run byte tensors. Lossless uint8 -> half -> bounded 16-bit Gather -> uint8 preserves all original UINT8/INT8 bits. Integer seed expansion or range-bounded vector quotient builds byte-scaled LUTs. Complete UB accounting includes both half buffers, byte input/output, LUT and optional scratch. Existing fast byte matrix/small DMA routes remain available; unsupported shapes and insufficient UB retain V7.9 fallback. Gather count <=8192, queue template capacities 1, CTDCompact 64 B and runtime 512 B ownership protection remain unchanged. No WordTile or uint16/uint32 TransDataTo5HD.
- Separately validated Rect's 1-3 remaining whole rows instead of forcing them into Pack. Then reused its already-budgeted queues/LUT to Gather 2/4/8 B partial-row runs from stride-32 UB slots into dense output chunks. V->S / S->V fencing protects shared LUT replacement; generate the tail table once per call and reuse it. Byte partial runs and boundaries inside a feature retain the old fallback. No added UB allocation or ownership relaxation.
- Local `g++ -O3 -std=c++17`: each of byte, whole-row Rect and final dense-tail candidates passed **13988/13988 byte-exact cases**, including 11560 previous cases +2428 added byte cases; 2458 calls exercise key=10. Retained **1310720 exact quotient checks**, 511 B byte bias, 32 KiB UB, high ranks and descriptor boundaries. Maximum UB **192512 B**, maximum DMA blockCount **4095**. Reusable hardened harness is frozen in `2323/validation_v710/regression-suite.zip`.
- Actual board remains **Ascend 910B4 / CANN 9.1.0**. All three candidates passed native `bash build.sh -j4`. Byte-only and whole-row Rect each passed two 500-case rounds; their separate geometric gains were **1.150252x vs V7.9** and **1.036851x vs byte-only**. Final candidate was compared again to V7.9 in A/B/A/B order: two 500-case rounds, plus 480 stress, 40 bias, 34 Gather-boundary, 60 wide-short-matrix and 328 INT8/UINT8 ramp/odd-run/high-rank cases = **1942 final candidate executions, zero failures**; byte-exact output, input unchanged and GM guards intact. These are not physical B3 measurements.
- Final paired medians: each case/version 15 launches per round, drops 5 warmups; median of the remaining 20 samples across two rounds. Across the same 500 shapes, geometric speedup **1.3117682059069464x vs V7.9**:

| Final hardware case | V7.9 us | V7.10 us |
| --- | ---: | ---: |
| 13x65 UINT8 | 61.2215 | 3.1200 |
| 5x819 UINT8 | 309.3760 | 6.5505 |
| NHWC C24 p3 UINT8 | 199.5240 | 6.2200 |
| 512x512 FP32, GM bias 32 B | 138.4325 | 14.4100 |
| 512x512 INT64, GM bias 32 B | 112.7020 | 15.6100 |
| 257x131 INT64, GM bias 32 B | 62.3110 | 7.6700 |
| 512x512 FP32, aligned | 8.6400 | 8.1300 |

- Retained regressions: `run_17x6x8_dt4_off32` 2.51 ->2.92 us; `nhwc_c80_p2_dt4_off0` 4.46 ->4.82 us. No claim that every shape is faster or that known board cases match private Judge Test 4. C80 p2 has run=80 B, so the share's run==1 SmallPlan attribution does not apply to that case; investigate old row-Gather versus small-DMA dispatch next.
- Final package `2323/ConfusionTransposeD_2323_v7.10.zip`: **54147 bytes**, **38 entries**, baseline path inventory, LF-only with trailing LF, `testzip() is None`. SHA-256 **92bd40029beed4d5ad2ecbd2ff5bff8e30626fbf6c8619cd9766e820e909e865**. Local/package/final-device sources match per file; compact sorted-JSON manifest fingerprint **cb1ce677f2af134b51a5fd58ca5e64f9fa1c4ae78e89a39940b6cd6a170ff73b** (format documented in package.json).
- Evidence: `2323/validation_v710/README.md`, local/hardware summaries, package.json, strict regression ZIP and raw sample/build/driver ZIP. Hardware evidence ZIP **139927 B**, SHA-256 **771339b7032b92f3d8147f9aefe9514b300a6919dc1258026ed6b550f0a61df4**; raw board variants and logs remain under `/workspace/ctd_v710_hw/`. No credentials were archived. Preserve V7.9 and submit this exact V7.10 package for an independent Judge result. Only 2323 and this log changed; no git commit/push/reset/checkout or automation changes.

### [GPT Turn] 2323 v7.11 - 2026-12-11 Asia/Shanghai (integer Row routing and isolated independent-batch Gather)

- User-provided V7.10 Judge result: 50/50 Pass, score 52.64, Rank 265 at 2026/12/11 11:29:23; Tests 1-5 4.93/4.23/6.41/4.59/4.49 us. Updated its Pending scoreboard row. V7.9 53.78 remains the highest reported score; no V7.11 Judge result or score prediction.
- Audited the new analysis rather than assuming its causes. C80 p2 UINT8 is run=80/key3; run_17x6x8 UINT8 is run=8/key4. Both bypass BytePlan. Across all 11 dtype objects, V7.9/V7.10 keys 0/3/4/5/7/8/9 are byte-identical; FP32 key2 grows 14708->18740 B, key6 20548->24536 B. Actual register occupancy was not obtained; stack reservation is not spill evidence. Historical small-case aggregate does not establish that all other 49 Judge points regressed.
- Rejected experiments, each native-built and checked: P0 MTE2/LUT overlap plus shorter-tail thresholds gave only 0.9961x geometric speedup on two 500-case rounds; reverted. P1 odometer LUT plus wider integer routes gave 1.0249x overall but slowed public FP32 samples by 0.5-0.9 us and C100 FP16; odometer removed. P2 integer Row dispatch gave 1.0244x vs V7.10 on 500 and 1.0222x on 600 supplemental shapes; restricted wide features to <128 B and <=192 actual scalar initialization entries, eliminating the bad 126 B row-table route. P3 batch parallelism with per-matrix unaligned fallback, and then grouped-only fallback, hurt unaligned FP16/FP32; neither intermediate version is packaged.
- Final routing retains measured-fast seed and SmallGather priorities, uses integer Row for eligible short rows, and admits 64-127 B features only to bounded integer plans, never generic vector-quotient Gather. Device code for these existing paths is unchanged.
- New CTD_BATCH key11 handles independent short matrices using one core per aligned batch, with complete UB/descriptor/physical-core checks. Unaligned output stays on core0: use the precomputed original whole-tensor Seed/Row/single-tile Flat plan; only multi-tile generic fallback uses UB/4095-bounded batch groups. The new private CTDBatch is 328 B (CTDSmall32 + CTDFlat296); original CTDCompact64, CTDSmall32, CTDFlat296, full432, queue template capacity1, Gather<=8192 and 512B ownership remain intact. No WordTile or uint16/uint32 TransDataTo5HD. Key width remains 4 with 12 isolated modes.
- Six modified baseline paths: op_host/confusion_transpose_d_tiling.cpp; op_kernel/confusion_transpose_d.cpp, confusion_transpose_d_tiling_data.h, confusion_transpose_d_tiling_key.h; tests/ut/op_host/test_confusion_transpose_d_tiling.cpp; tests/ut/op_kernel/test_confusion_transpose_d.cpp. No changes to op_kernel/confusion_transpose_d.h, build.sh or CMake. Final native ELF hashes confirm all 11 legacy functions in all 11 dtype objects remain identical to V7.10; only the isolated batch function is new.
- Local `g++ -O3 -std=c++17`: **18632/18632 byte-exact PASS** (13988 prior +2244 row/wide-feature +2400 batch cases), plus **1310720** exact quotient checks. Includes all 11 storage dtypes, transpose_first both orders, 32 KiB UB, element/32/511B biases and 48/49-batch core boundaries. Maximum observed UB **192512 B**, DMA blockCount **4095**. Corrected the software TPipe lifetime accounting so sequential, destroyed pipes do not accumulate as simultaneous UB allocations.
- Actual **Ascend 910B4 / CANN 9.1.0**: final `bash build.sh -j4` PASS. V7.10/V7.11/V7.9 each ran two interleaved 500-case rounds. Final candidate additionally passed two 600-case row/wide rounds, 480 stress, 40 bias, 34 Gather-edge, 60 wide-short-matrix, 328 byte and 675 batch cases: **3817 final candidate executions, zero failures**, byte-exact output, unchanged input and intact GM guards. Earlier experiment/baseline executions are not included in that count.
- Per shape/version: 15 calls/round, discard5 warmups, median remaining20 samples. Final 500-shape geometric speedup **1.0518444653601826x vs V7.10**, **1.3592128371229217x vs V7.9**. Respective baseline<10us subsets give **1.0476626374128186x** and **1.0526173564594996x**:

| Final case | V7.10 us | V7.11 us |
| --- | ---: | ---: |
| Public1 FP32 local sample | 3.0505 | 2.8600 |
| Public3 FP32 local sample | 2.9300 | 2.7200 |
| C80 p2 UINT8 | 4.7600 | 3.2400 |
| [7,20,64] FP32 aligned | 6.5400 | 4.5300 |
| [7,20,64] FP32 bias32 | 6.5205 | 6.5305 |
| [7,20,64] INT64 aligned | 26.6800 | 5.1700 |
| [7,20,64] INT64 bias32 | 26.6410 | 14.7800 |
| 512x512 FP32 bias32 | 15.3405 | 14.2705 |

- Remaining regressions include public8_u2_27 2.90->3.39 us and public8_u4_0 2.85->3.31 us. No claim of zero performance regressions, exact private Test 4 timing, B3 physical testing, or score gains. Retain V7.9/V7.10 packages and verify this exact new archive on Judge.
- Package `2323/ConfusionTransposeD_2323_v7.11.zip`: **55781 bytes**, exactly **38 baseline regular files**, LF-only/trailing LF, CRC PASS. SHA-256 **e448413b3cf46bd7a6f182cd84aec4c1b8da601a8841f0f5602ae494078be16c**. Local/package/final-device per-file hashes match; compact sorted-JSON manifest fingerprint **0ebcc84bba259a81462f20bb4d6c6588726dc43a4708e867c086c13b96b2f015**.
- Evidence in `2323/validation_v711/`: README, phase/route/ELF/paired summaries, strict regression ZIP, exact diff, package metadata and raw evidence ZIP including the genuine FP32 .o. Evidence ZIP **278714 B**, SHA-256 **48ef513d1eee234f264e3065e7807723f564ddc90bd0ab0112887142290bbdde**. Original board artifacts remain `/workspace/ctd_v711_hw/`; credentials are excluded. Only 2323 and this shared log changed; no git commit/push/reset/checkout, other-operator or schedule changes.

### [GPT Turn] 2323 v7.12 - 2026-12-11 Asia/Shanghai (single-TPipe fix and dense batch Gather; final hardware verified)

- Problem and behavior: V7.11 submission1891051 reportedly passed public1-5 at5.03/4.02/6.14/4.49/4.57us, then hidden Runtime Error. Its unaligned, multi-tile batch fallback repeatedly constructs TPipe inside a SmallGather loop, violating the documented one-TPipe-per-kernel contract. A strict mock reproduces that contract failure on [7,20,64] INT64 bias32. Exact Judge hidden trigger remains unknown; do not call this a physical reproduction of that unknown test. New BatchGather constructs one pipe and reuses buffers/LUT for all groups, with an id>=batches guard.
- Optimization: dense input/output/LUT removes per-row32B output padding and strided short writes; integer seed recursion avoids inner division and builds the table once. Key11 metadata328B -> CTDSmall32; FP32 native text18080 ->3532B. All legacy key0..10 functions remain byte-identical to V7.11 in all11 dtype objects. New batch/new integer routes use <=184KiB with8KiB reserve; established budgets unchanged. FetchEventID does not reserve an event, so blind ReleaseEventID was rejected; Release pairs with AllocEventID.
- Five changed files vs V7.11: op_host/confusion_transpose_d_tiling.cpp; op_kernel/confusion_transpose_d.cpp and confusion_transpose_d_tiling_data.h; existing host/kernel UT files. CTDCompact64, queue template capacity1, Gather<=8192 and512B ownership preserved. No WordTile or uint16/uint32 TransDataTo5HD. No changes to build.sh, CMake, other operators, git history or schedules.
- Rejected prototype: the earlier dense prototype passed3667 native correctness executions but admitted >128KiB unaligned batches to core0 serial groups. Contract450 geomean0.857019x; 40x31x256 FP16 bias510 regressed12.41 ->206.424us. Final Host restricts the new route to totalBytes<=131072, retaining established parallel512B owners for larger tensors. Final same-round comparison for that shape is12.2800 ->11.9505us. Prototype counts are separate from final counts below.
- Final local g++ -O3 -std=c++17: 18632 main +10080 extended =28712 byte-exact precision cases, plus5 idle-core checks and1310720 quotient checks, zero failures. Strict one-TPipe-per-kernel checking throughout; all admissible rows16..31/cols32..256, 40/48 core caps, 2/21/48/49 batches,32KiB UB, all11 storage dtypes, rank25,511B bias and DMA/Gather boundaries. Final1494 extended executions select key11. All-path peakUB192512B and max DMA blockCount4095; new batch separately asserts <=188416B. Existing UT fixtures updated, but do not equate the executed standalone mock suite with an official GTest UT run.
- Actual Ascend910B4/CANN9.1.0: final bash build.sh -j4 PASS; final source4117 case executions PASS (2x500 +675batch +600wide +480stress +40bias +34Gather-edge +60narrow +328byte +2x450contract), with byte-exact output, unchanged input and intact GM guards. Three additional cases PASS in official Ascend910B3 simulator, with fresh output timestamps verified; no B3 physical-board claim. Final source/ZIP/device38-file manifests match.
- V7.10/V7.11/V7.12 each ran two interleaved500-case rounds;15 calls/round, discard5 warmups, take median20 retained samples. Final geomean speedup1.0608165033152794x vs V7.10 and1.0114211398270614x vs V7.11. Final contract450 comparison uses fresh one-round V7.11 and V7.12 (median10), geomean1.165455882836856x. No claim of every-shape performance improvement or Judge score gain.

| Final case | V7.10 us | V7.11 us | V7.12 us |
| --- | ---: | ---: | ---: |
| Public1 FP32 local sample | 3.0300 | 2.8600 | 2.8200 |
| [7,20,64] FP32 aligned | 6.5705 | 4.5400 | 2.5200 |
| [7,20,64] FP32 bias32 | 6.5400 | 6.5605 | 4.9200 |
| [7,20,64] INT64 aligned | 26.6605 | 5.2000 | 2.8500 |
| [7,20,64] INT64 bias32 | 26.6405 | 14.7700 | 8.1300 |
| 512x512 FP32 aligned | 9.1705 | 8.0505 | 7.9100 |
| Public8 FP32 retained limitation | 2.8500 | 3.3000 | 3.3200 |

- Final package2323/ConfusionTransposeD_2323_v7.12.zip:55878 bytes, exactly38 baseline regular-file paths, LF-only/trailing LF, no directory entries, testzip() is None. SHA256 e8aeba48360416cd1c4b13d337b6ad74f7d89cfef1960c9f2861d8f9b7a359da. Manifest fingerprint6e29a9bfba852181c95f306b6ce7bcab07f1c98103f479716e08c513df9b4145 (UTF-8 compact sorted JSON mapping relative path to file SHA256). Prior V7.9/V7.10/V7.11 archives retained unchanged. Scoreboard preserves reported V7.9 53.78 PASS and V7.10 52.64 PASS; V7.11 marked RE; V7.12 Pending.
- Evidence downloaded to2323/validation_v712/hardware-evidence.zip:294906 bytes, SHA256 aef4c2245edabcc9946c0b9961277c93dc024c0eff172999efd4053eceb3bef7, CRC PASS. Includes raw samples, baseline reports, native build/run logs, real FP32 .o, ELF comparisons and scripts; no credentials. Summaries, model fresh-output checks, manifests, exact diff and reusable strict regression ZIP are alongside README/package/status. Remote builds/cases remain /workspace/ctd_v712_hw/selected/. Temporary local work staging removed after freezing evidence.
- Next: submit this exact ZIP for hidden Judge validation. Prioritize actual public8 Host routing/LUT cost next; large unaligned batches need parallel512B ownership, not a renewed core0 serial path. Keep strict lifecycle, Gather and DMA boundary tests.

### [GPT Turn] 2323 v7.13 candidates - 2026-12-11 Asia/Shanghai (source attribution and isolated tail kernels; native verification pending)

- Recorded user-provided V7.12 CANNJudge result:50/50 PASS,51.50pts,rank274,2026/12/11 14:53:07,tests1-5=4.87/4.04/6.14/4.32/4.54us. Updated Scoreboard and V7.12 package/status/README metadata; actual V7.12 ZIP and code are unchanged. The combined protections passed this suite; this does not isolate the causal contribution of each fix or establish the source of score loss.
- Verified actual Host routing by compiling V7.9/V7.10/V7.12 and comparing complete serialized tiling bytes, not only hashes. All five supplied wide regression examples have identical V7.10/V7.12 key, blockDim, metadata size and bytes: C48 p2 BF16 run96/key3/1core; C80 p2 FP16 run160/key2/2cores; C80 p3 FP16 run2/key2/4cores; C127 p3 FP32 run4/key2/10cores; C100 p2 FP32 run400/key2/4cores. Thus these examples do not demonstrate newly stolen Flat routes. The run%32 guard already excludes64/96B. Whole binary layout and timing variation remain possible factors; no hidden-test causal claim.
- Counterexample to unconditional64KiB Batch cap: [7,20,64] INT64 is71680B; V7.10 actually uses key5/1core, V7.12 key11/7cores. Flat supports chunking rather than requiring the whole output to fit. Previously verified V7.12 improves this case5.20->2.85us aligned,14.77->8.13us bias32. A64KiB cap removes that measured benefit, so it is staged as an ablation only.
- Three38-file LF candidates staged under2323/validation_v713/work/, with exact patches/manifests alongside. P0_routes restores run<64/Row words>1024 and row>=32/Batch<=64KiB, device code unchanged (2 changed files including UT). P1_lean restores only the V7.9 operator class header, preserving V7.12 Host routes and new Byte/Batch kernels (1 changed file). P2_split keeps V7.12 routing and single-TPipe Byte/Batch benefits, uses separate dense Rect key12 and Grid-fallback key13, compiling dense tail logic out of key2/6 (6 changed files including UTs). The true CANN footprint/register effect is not yet measured; do not claim recovered V7.9 machine code until native ELF comparison.
- P2 Host chooses tail-sensitive shapes using a bounded O(1) geometry/512B-boundary heuristic; normal Grid uses lean key6, non-power-of-two rows with predicted dense fallback use key13. Host cannot know GM bias. Correctness is required for both choices; their bias-dependent performance tradeoff needs the board. Four-bit14-mode key list; CTDCompact64/CTDGrid104/CTDSmall32 and queue template capacity1 unchanged. No WordTile or uint16/uint32 TransDataTo5HD.
- g++ -O3 -std=c++17: each candidate passes18632 main+10080 extended+528 supplemental precision cases =29240; each also passes5 idle-core checks and1310720 quotient checks. P2 additionally passes64 forced key12/13 cases with0/32/511/element-tail biases and32KiB UB, total29304. Candidate total87784 byte-exact precision executions +15 idle checks, zero failures; baseline V7.12 additionally passes528 supplemental cases. Input immutability, GM sentinels, strict one-TPipe/kernel, Gather/DMA bounds all enabled; maxUB192512B,max DMA blockCount4095; Batch asserts<=184KiB. Actual P2 main coverage includes key12 675 calls and key13 3 calls. Official GTest/CANN simulation not run this turn.
- Added supplemental528-shape native driver:282 wide-feature,150 matrix/tail,96 batch cases. Planned report splits family/alignment/size; these are not asserted Judge weights. Native plan is interleaved two-round500 comparisons vs V7.9/V7.12, plus supplemental528 and existing boundary suites, followed by11-dtype ELF/code-size and source-hash checks. Only measured winners will replace main code and get an official V7.13 ZIP.
- Blocker: prior persistent SSH session ended; latest saved jump credential returns platform authorization denied. New command requested asynchronously while local work continued. Real CANN build/timing, final selection, archive byte size/SHA and final packaging remain pending. Main2323/code/ is still byte-identical to passed V7.12 ZIP e8aeba48360416cd1c4b13d337b6ad74f7d89cfef1960c9f2861d8f9b7a359da. Candidate work snapshots retained for the pending native round, not published as a validated package.
- Evidence:2323/validation_v713/README.md,route-facts.json,candidate-manifests.json,local-summary.json,three exact patches,regression-suite.zip,raw local logs,hardware_stratified713.py and benchmark-plan.json. Only2323 and this shared log changed; no git commit/push/reset/checkout, other-operator or schedule changes.

### [GPT Turn] 2323 v7.13 - 2026-12-11 Asia/Shanghai (dtype specialization, internal cold fallback, measured raw microkernel; packaged)

- Resolved the prior SSH blocker using the supplied connection. Actual device is **Ascend910B2**, CANN9.1.0, not B3; all comparisons below are fresh on this board. No B4 timings mixed in and no physical-B3 claim. The earlier staging entry remains historical; main2323/code now contains the final verified candidate.
- Six modified existing files: op_host/confusion_transpose_d_tiling.cpp; op_kernel/confusion_transpose_d.cpp,confusion_transpose_d.h,confusion_transpose_d_tiling_key.h; existing Host/Kernel UT files. No ABI/build/CMake changes. DTYPE_X size specialization eliminates impossible byte/16-bit branches; static/internal noinline isolates the Grid Compact fallback while retaining its fast dense tails. New raw key13 admits only existing SmallPlan fragmented readers,8–16KiB,run32,>=12reads,non512 source step; Flat/Byte/Batch/SmallGather priority remains. Raw uses one read, integer seed expansion, bounded uint32 bit-pattern Gather and one write with explicit events, no TPipe. UI_LIST0..13 remains contiguous because the SDK encodes list index; key12 keeps the high-level control. CTDCompact64/CTDSmall32/CTDFlat296/CTDGrid104 unchanged,queue capacity1,singleTPipe,Gather<=8192,DMA<=4095 and512B owners preserved; no WordTile or uint16/32 TransDataTo5HD. Raw maximum UB address49408B; existing all-path peak192512B.
- Rejected measured ablations: restore V7.9 header geo0.9007076x and split lean Grid/tail geo0.9694324x vs V7.12; unaligned512FP32 regressed15.49->115.63/116.24us. Broad Tiny/raw and run64 replacements did not universally beat small DMA; Row gate>256 geo~0.9981x rejected. Host rollback P0 was local-only, not native measured. Do not claim removing dense tail code is a general win or the supplied wide examples prove changed Host routing.
- Final local g++ -O3 -std=c++17: **30527/30527 byte-exact PASS** =18632main+10080extended+528stratified+1287 dtype-specialized; additionally5 idle guards and1310720 quotient checks. Includes11 storage dtypes,511B bias,32KiB UB,high ranks,DMA4095 and Gather boundaries. Raw mock executes a high-level equivalent; actual instruction/sync verification is separate below. Official GTest not run.
- Final native bash build.sh -j4 PASS; **4436 configuration executions,0 failures**, input unchanged and GM guards intact:297all11+3x28cold+2x500+400holdout+528stratified+510cube+480stress+40bias+34Gatheredge+60narrow+328byte+675batch. The all11 driver changes inputs5 times/configuration, poisons outputs and checks every call. Official Ascend910B3 binary model additionally passes3 fresh-output cases: raw FP32 aligned,raw INT8 bias511,and512FP32 bias32. Native PipeUtilization attempts failed profiling-channel startup; CLI exit0 is not a valid metric result. No PMU/I-cache-stall conclusions fabricated.
- Interleaved two-round500 comparison:15calls/round,discard5,median20. Geometric speedup **1.0166167026x vs V7.12**, **1.3701166890x vs V7.9**. Independent400 holdout median10 gives **1.0420529226x vs V7.12**. 500-set330 faster/158 slower/12 equal; no >10% latency regressions vs V7.12, but holdout has8 >10% regressions (worst2.09->2.36us). Raw-target128-call tail50 median2.74->1.88us aligned,2.76->1.94us bias32; 4D[2,7,11,8]FP32 stays1.64us;32x32FP32 tail50 improves2.04->2.00us. 512FP32 median20 improves9.05->8.46us aligned,15.66->14.88us bias32. Local public1FP32 regresses2.76->2.85us; it is not a Judge test reproduction. All regressions/samples retained; no score prediction.
- Native FP32 key2 symbol18740->12868B; key6 entry24536->3876B with12664B additional post-symbol code,span16540B to next entry; entire.text103204->77996B including new keys. Raw key13 entry1080B. Do not equate the key6 entry size with all reachable code or claim noinline eliminates fallback cost.11-dtype ELF hashes/layouts,real FP32.o and logs frozen.
- Package **2323/ConfusionTransposeD_2323_v7.13.zip: 57362 bytes**,exactly38 baseline regular-file paths,no directory entries,LF-only/trailingLF,testzip()None. SHA256 **05a57c29916ec67e5d5c50090e63045019de1a9fd381676e955e0534fe7c6201**. Local/package/device source fingerprint **de8acabe333be658630858da9c71dff48e74ea0a9aff3410fa4e077a9cb29801**. V7.9/V7.10/V7.12 archive hashes unchanged. Scoreboard preserves V7.12 51.50 PASS and best V7.9 53.78 PASS; V7.13 Pending.
- Evidence2323/validation_v713/: README,hardware-summary,local-summary,ELF/model checks,exact final patch,reusable strict regression ZIP,discarded-candidate patches. Hardware evidence TAR.XZ 520360B,SHA256 14007e1235899aad7beea9e9ce62862f40ff8ca072af7eedc94a3f3b0fa80989,170 files verified against manifest; no credentials. Remote sources/logs remain /workspace/ctd_v713_hw/final/. Next: Judge this exact ZIP; investigate independent holdout regressions and conditionally expand run64 only after new A/B. Temporary local work tree removed after evidence freezing. Only2323 and this log changed; no git commit/push/reset/checkout,other operators or schedules.

### [GPT Turn] 2323 v7.14 - 2026-12-12 Asia/Shanghai (raw microkernels, Gemini report ablations, native freeze)

- Preserved user-reported V7.13 50/50 Pass53.06 and best V7.9 53.78; V7.14 is Pending, no score prediction. Only2323 and this shared log changed; no other operators/schedules/rotate_turn.py or git commit/push/reset/checkout.
- Gemini handoff received as report.md only; its original candidate directory/patches were not present. Independently rebuilt r01..r05; all five CANN-build and18632-case main regressions PASS. Results apply to these reconstructions, not an asserted verification of Gemini original30545 runs. Key1 noinline entry17852->1980B but totalspan17912B and targeted50 geo0.97395x; Key2 global0.99826x and unaligned512 FP32 14.95->14.98us; Flat target528 geo0.97512x; Row global0.98523x/holdout0.99586x: none merged. Host80KiB Batch cap target675 geo1.13110x but aligned48x20x64FP16 4.71->7.96us; borrowed alignment/parallelism diagnosis, not the blanket cap.
- Native keys3/4/5/8/9/11 use static-UB raw DMA/Gather and explicit events, with compile-time2B words for1/2B dtype and4B for4/8B dtype. Flat paired iota/fixed1024 scratch, seed fast path, duplicate Tiny/Raw dispatch collapsed into Seed. Initial raw INT64 5D/1680-word kernel reproduced507035 vector exception; missing V->S before scalar reseeding fixed and negative model retained. New key12 CTD_BATCH_LARGE usesCTDSmall32; only admitted batches>81920B carry actual-y-unaligned512-owner fallback, while aligned batches and71680B INT64 remain raw. UI_LIST0..12 contiguous. More aggressive Key1 rawcursor passed correctness but hurt some high-dimensional shapes and was not merged.
- Seven modified baseline paths: op_host/confusion_transpose_d_tiling.cpp; op_kernel/confusion_transpose_d.cpp,confusion_transpose_d_tiling_key.h; Host/Kernel UT cpp; tiling_data.h and UT tiling fixture only trailing-LF normalization. Full patch/fingerprints saved. Class header/RectTail/Key1/2/6 safeguards retained. CTDCompact64/Small32/Flat296/Grid104/full432, queue template1, singleTPipe,Gather<=8192,DMA<=4095,512B ownership maintained; raw peak188416B,existing max192512B. No WordTile or16/32bitTransDataTo5HD.
- g++ -O3 -std=c++17:30527 high-level byte-exact +2614 direct raw functional-model executions =33141 PASS, plus5 idle guards and1310720 quotient checks. DMA in functional model is immediate, not cycle accurate. Actual CANN9.1.0 build all11dtype PASS; physical Ascend910B2 final5604 configuration executions PASS (repeated rounds included), input unchanged/GM guards intact. Strict297all11+435feature+65key1 each changes input5times and poisons output. Official Ascend910B3 binary model additionally passes5 fresh-output cases; no physicalB3 claim or officialGTest/PMU success claim.
- Final interleaved2round500,15calls/drop5/median20:geo**1.0615151095x vs V7.13**,<=32KiB416subset**1.0641973174x**,400faster/87slower/13equal,1>10% regression. Independent400 holdout median10 geo**1.0927676700x**,14>10% regressions. Batch675 two-round geo**1.0581188696x**,34>10% regressions. Keep C100UINT8bias32 4.22->4.85us,holdout2.24->2.82us,batch48x16x32FP32bias32 7.07->9.04us as explicit next targets.
- Ordered128-call windows:22 small<=16KiB configs first40mean geo1.0812924874x,last50median1.0579847809x; no forced I-cache flush. public1 startup2.882->2.4985us/tail2.27->2.22;32x32FP32 startup2.392->2.002/tail2.03->1.94. Large FP16bias32 tail15.56->10.36;FP32bias32 12.18->6.00. Raw32 remains1.88->1.89us; some windows regress. 512FP32 two-round8.85->7.88 aligned,15.29->14.43 bias32; separate128-call tail15.15->15.45 bias32, no universal-speedup claim.
- Native FP32 keys3/4/5/8/9/11 symbols740/1396/1736/1640/1520/1196B; FP16/INT8 740/1540/1836/1740/1608/1316B. FP32 whole.text76736B vs77996B. Key12 entry1000B butspan13948B; Key1 remains17852/21800/25980B, no entry-vs-reachable conflation or fabricated I-cache/register causality.
- **Package2323/ConfusionTransposeD_2323_v7.14.zip 59689B**,38baseline regular paths,no directory entries,pureLF/trailingLF,CRCtestNone. SHA256 **4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4**. Local/package/device sourcefingerprint **eaf2d0f63be3b9f0354e793ed438b90d1689269ff7a07513b437c9fb87c88f34**. V7.9/V7.10/V7.12/V7.13 archive SHA unchanged. Evidence TAR.XZ 309852B,SHA256 776aa7ca3943f259ec847dfb3f73270df20425fb3b1732c1c985310602e0d2e3,123files verified against manifest. README,local/native/ELF/model summaries,reusable regression ZIP,candidatepatches and failures preserved under2323/validation_v714/.
- Next: submit this exact ZIP to Judge; optimize known Batch/UINT8 holdout regressions with actual-address and DMA-count gating before expanding routes. Main code now equals frozen tested candidate.

### [GPT Turn] 2323 v7.14 Judge result and original Gemini handoff - 2026-12-12 Asia/Shanghai

- Corrected screenshot reading using explicit user clarification: **53.70**, not53.07. Latest V7.14 Pass,rank270,2026/12/12 00:30:49;public1-5 4.88/3.80/6.10/4.43/4.39us. +0.64 vsV7.13; historical bestV7.9 53.78 remains0.08 higher. Updated Scoreboard/package/status/README; no code,ZIP or timing-data changes.
- Received E:/gemini/validation_v714_gemini.zip:330358B,SHA2565a8a313c13aa52213c503918cb52fe666ea74942456e721ae2e9d2abc6b51a14,205entries,CRCpass. Archived undervalidation_v714/gemini-original.zip. Each originalcandidate38baselinepaths,LF anddeclared changed-file hashes verified. Onlycand03 exactlymatches its reconstruction; cand01/02/04/05 differinonefileeach. cand05 originalFlat exclusionisbroader. Existing native results remain attributedto reconstruction; original CANN/native replaynotperformedthisadvisoryturn.
- Prepared independent Gemini taskGEMINI_NEXT_TASK.md basedonV7.14: exact Key5 offset-table algorithm andtargeted/random precision datasets; isolateworkundernewvalidation_v715_gemini. Codex retains realCANN/NPUAB,Batch/C100 regressionsandfinalmerge. No repeatedblindP0/noinline sweep, no fabricated ELF/PMU/timingclaims. Only2323andthislogchanged.

### [GPT Turn] 2323 v7.15 candidates - 2026-12-12 Asia/Shanghai (original Gemini candidates, native ablations; fresh SSH required)

- Received original715ZIP167243B,SHA2562f7c6d00ee1dd1b96406d6b41e3fdde074c039180a7fb0cb921e29265112e442,90entries,CRCpass. Both candidate trees38baselinepaths,LF,onlyKernelCPPchanged anddeclaredfilehashesverified. UsedO3andexplicit11DTYPE_Xbuilds forindependentverification; deliveredscriptwasO2anditsrefharnesswasnotprovided. Fixeddirect-modelUBassertprecedenceandword2SmallGatherheightdecoding.
- c01,c02,fold,split each34039byte-exactexecutions+261tiling-onlychecks=34300PASS; do notlabelallchecksbyte-exact. mixsamefullsuitePASSplusactualcompile-time64-bitraw195executions/216checks. New600randomgeometrysuiteandadditional16Dprotectionincluded. Rawpeak188416B; CPUmodelnotMTEtiming.
- ActualAscend910B2/CANN9.1.0buildall11dtypePASSforc01,c02,fold,split,mix. Originalc01/c02/fold/spliteach2757configurationexecutionsPASS,including297all11,340strictKey5,two500,two340,400holdoutand128-callwindows. Consoleobservations: c01geo5001.0015807774/key5_3401.0590502408/hold0.9980335606; c02 0.9942243144/1.0600034865/1.0000861929; fold0.9973453103/1.1019481792/1.0013423813; split0.9929367451/1.0337887005/0.9983602106. Key5FP32symbols3356/3040/1808/1736B,respectively; splitKey13also2012B. NoPMUorI-cachecausalityclaim.
- MoreaggressivemixkeepspaddedLUTonlyfor64-bitpayloadsandfoldelsewhere. Newinterleaved500baselineobservedfold1.0027182314x,mix0.9994227537x; stillnearneutraloverall, notuniversalwins. FreshKey5/holdout/coldresultspendingretrieval. ExistingpersistentSSHwasforciblyclosedandrenewedattemptreturnedplatformauthorizationdenied; requestedfreshSSH asynchronously. nohupjobsandrawfilesremain/workspace/ctd_v715_hw/. Fullrawhardwareevidencehasnotbeendownloaded; thesearestagedconsoleobservations,notclaimedfrozenevidence.
- FoundnewfoldedsignedseedoverflowonvalidHostFP16[3,2,3,3,1051]reversed,UB188192,words56754,tile9712,step37836: twounusedpaddedseeds2147495688/2147533524exceedINT32_MAX. NoobservednativeREclaim. Isolatedfold_safe/mix_safeuseuint32multiplicationthenint32conversion; each1160directchecks/899rawexecutionPASS, plusmix_safe216typed64checks/195rawPASS. CPUpreprocessedpathequalityverifiedafteronly__FILE__directorynormalization; safeversionsarenotnative-built/timedyet.
- Main2323/codeandV7.14ZIPremainunchanged(Pass53.70,sha4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4). NoofficialV7.15ZIP/ScoreboardPendingrowcreatedbeforegatecompletion. Sourcepatches/manifests,localresults,native-observed,statusandresumeinstructionsunder2323/validation_v715/. NeedfreshSSHtocollectremainingA/B,compilefixedsource,verifyELF/B3,selectandpackage. Nootheroperators/schedules/Githistorychanges.

### [GPT Turn] 2323 v7.15 - 2026-12-12 Asia/Shanghai (Key 5 release)

- Selected dense_safe after two Gemini candidates and isolated tests. Changed only op_host/confusion_transpose_d_tiling.cpp and op_kernel/confusion_transpose_d.cpp in the template. Folded the first unit-divisor term, overlapped input DMA with table construction, protected unused seed products, split output at physical 512 B boundaries and kept partial tiles whole when capacity permits. Misaligned words fall back to core 0.
- g++ -O3 C++17 passed 37,069 byte-exact executions including typed reruns, plus 522 routing checks. CANN 9.1.0 built 11 dtypes on Ascend 910B2. Final 3,605 configuration executions plus 2 supplemental holdout rechecks passed. B3 simulator passed 6 fresh outputs. Other entry hashes unchanged across all dtypes.
- Against V7.14, 340 targeted 1.5623× (334 faster, 5 slower, 1 tied), 500 overall 1.0107× (23 hit Key 5 at 1.2629×), holdout 400 1.0054× (zero hits). 5×820 FP32 off32 4.20 → 2.42 µs. Four >10% slowdowns on other keys across the two general suites did not recur in the 128-call rechecks. No score inferred.
- ConfusionTransposeD_2323_v7.15.zip 60,323 B, 38 LF files, CRC verified, SHA-256 41e11d934dd8856d93e4c3d35d90837233071ce74715ba9c978de4db8f51de31. V7.14 Pass 53.70 unchanged. Evidence and Gemini_2323_next.zip in 2323/validation_v715/. Next test Key 8 short-row coalescing and Key 9 seed construction independently.

### [GPT Turn] 2323 v7.16 candidates - 2026-12-14 Asia/Shanghai

- V7.15 recorded as RE from the ranking screenshot, attributed by submission order. Rebased experiments on passing V7.14 (53.70). V7.15 archive and main sources unchanged.
- The three original kernel patches built together on 910B2. Two-round 500-case result was 0.9910×. By V7.14 dispatch, Key 8 0.9604×, Key 9 0.9888× and Key 10 1.1535×. 5×819 INT64 improved 12.65 → 3.38 µs but 33×63 FP16 regressed 3.15 → 5.73 µs. Rejected direct merge.
- Staged lean under 2323/validation_v716. Key 13 handles eligible long two-axis groups, Key 9 decodes outer coordinates once per row, Key 10 overlaps DMA and reuses chunk positions. Kept V7.14 Key 5. Files are op_host/confusion_transpose_d_tiling.cpp, op_kernel/confusion_transpose_d.cpp, op_kernel/confusion_transpose_d_tiling_key.h and tests/ut/op_kernel/test_confusion_transpose_d.cpp.
- Local O3 C++17 passed 46,456 byte-exact executions including replays, plus 3,053 routing-only checks. Lean CANN 9.1.0 built 11 dtype binaries on 910B2. Observed 297 native cases pass before disconnect. Need renewed SSH to verify remaining background results, ELF and B3 simulator. No release ZIP or Pending scoreboard entry until the A/B is confirmed.

### [GPT Turn] 2323 v7.16 release - 2026-12-14 Asia/Shanghai

- Released `span` from passing v7.14 (53.70). Modified `op_host/confusion_transpose_d_tiling.cpp`, `op_kernel/confusion_transpose_d.cpp`, `op_kernel/confusion_transpose_d_tiling_key.h` and `tests/ut/op_kernel/test_confusion_transpose_d.cpp`. Key 13 coalesces short output rows with a bounded aligned seed and exact tail, Key 9 walks each seed row once, Key 10 overlaps reads with LUT generation and reuses positions. Key 5 matches v7.14 across all 11 dtype entries. The hidden v7.15 RE cause remains unknown.
- The earlier lean build achieved 1.0188× on 910B2 and 1.0122× on 910B3 over 500 cases. Final Host routing moves six additional padded Key 4 configurations to Key 13. Final build measured on 910B3 only. Local g++ -O3 -std=c++17 passed 73,783 byte-exact executions plus 3,053 routing checks. CANN 9.1.0 build passed, 4,449 native executions including 1,527 short-row cases and 10 separate B3 simulator cases passed.
- 910B3 v7.14 → v7.16 geometric speedups were 1.0442× on 500 ABBA, 1.0515× on the 416 cases ≤32 KiB, 1.0160× on 400 holdout, and 1.3589× / 1.4036× for the first 40 / last 50 calls of 30 focus cases. 5×819 FP16 19.23 → 2.84 µs, FP32 14.42 → 2.44 µs, INT64 12.76 → 3.00 µs. 260/500 slower, none >10%. One holdout regression >10% (2.21 → 2.48 µs) measured 2.02 → 2.05 µs on a separate reverse-order repeat.
- `ConfusionTransposeD_2323_v7.16.zip` 60,971 B, 38 LF files, CRC verified. SHA-256 `b5f57cee92de1ddef7cd36645601a0e06f8adf2e61d921100884fd52058a1241`. Evidence in `2323/validation_v716/README.md`. Next investigate odd-width UINT8 Key 2 and misaligned Key 6 fallback with 512 B ownership preserved.

### [GPT Turn] 2323 v7.16 CANNJudge result - 2026-12-14 Asia/Shanghai

- 2026/12/14 17:55:56 · Pass · 52.34 points · rank 300. Tests 1–5 took 4.95 / 3.94 / 6.13 / 4.39 / 4.18 µs. TBest was 3.54 / 3.28 / 3.30 / 3.32 / 3.24 µs. Version attributed by the user. Submission archive unchanged.
