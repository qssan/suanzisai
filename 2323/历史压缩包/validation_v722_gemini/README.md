# 2323 ConfusionTransposeD — Atlas A2 (910B) CANNJudge A/B Campaign (2026-12-15)

## Summary

- **Target Hardware**: Atlas A2 (Ascend 910B / `dav_c220`, CANN 9.1.0, CANNJudge 50 tests).
- **Historical Best Preserved**: `v7.9` (**53.78**, Rank 260, 25 KB kernel, Tests 1–5: `4.78 / 3.91 / 6.10 / 14.72 / 4.52 µs`).
- **Unrecorded Releases Synced**: Includes `v7.15` (RE) and `v7.16` (**52.34**, Rank 300, Tests 1–5: `4.95 / 3.94 / 6.13 / 4.39 / 4.18 µs`) plus all 10 live CANNJudge A/B submissions executed on 2026-12-15.

## Live CANNJudge Scoreboard (v7.15 – 2026-12-15)

| Version | Base | Timestamp (Asia/Shanghai) | Status | Score | Rank | Tests 1–5 (µs) | Delta vs v7.9 | Key Variables / Notes |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `v7.9` | — | `2026/12/11 00:09:17` | **Pass** (50/50) | **53.78** | 260 | `4.78 / 3.91 / 6.10 / 14.72 / 4.52` | `0.00` | Historical best (25 KB, 9 keys) |
| `v7.14` | `v7.13` | `2026/12/12 00:30:49` | **Pass** (50/50) | **53.70** | 270 | `4.88 / 3.80 / 6.10 / 4.43 / 4.39` | `-0.08` | Raw microkernels + byte Gather |
| `v7.15` | `v7.14` | `2026/12/12 15:04:42` | Runtime Error | `0.00` | 752 | `4.87 / 3.90 / 5.77 / 4.29 / 4.20` | — | Hidden-test RE |
| `v7.16` | `v7.14` | `2026/12/14 17:55:56` | **Pass** (50/50) | **52.34** | 300 | `4.95 / 3.94 / 6.13 / 4.39 / 4.18` | `-1.44` | Key 13 span + Key 9/10; 50.5 KB kernel |
| `V23_ARCH3_v1` | `v7.16` | `2026/12/15` | Compile Error | `0.00` | — | — | — | BiSheng CCE compiled C++11 lambdas inside `__aicore__` as `__host__` |
| `V23_ARCH3_v2` | `v7.16` | `2026/12/15 14:35:38` | **Pass** (50/50) | **51.35** | 307 | `5.07 / 4.13 / 6.06 / 4.57 / 4.37` | `-2.43` | Zero-lambda fix + 16-bit 5HD + PP on `v7.16` |
| `V79_ARCH1_5HD16_32` | `v7.9` | `2026/12/15 15:22:49` | **Pass** (50/50) | **52.20** | 305 | `4.79 / 3.84 / 6.22 / 14.46 / 4.35` | `-1.58` | Pure 16/32-bit `TransDataTo5HD` in `Band`/`GridTranspose` |
| `V79_ARCH2_5HD16_32_PP` | `v7.9` | `2026/12/15 15:29:00` | **Pass** (50/50) | **53.30** | 298 | `4.87 / 3.99 / 6.28 / 14.65 / 4.36` | `-0.48` | `V79_ARCH1` + `Band`/`GridTranspose` `TQue<..., 2>` PP (**`+1.10` vs `ARCH1`**) |
| `V79_B1_PURE_PP` | `v7.9` | `2026/12/15 15:44:52` | **Pass** (50/50) | **52.28** | 302 | `4.78 / 3.99 / 6.24 / 14.61 / 4.59` | `-1.50` | `Band`/`GridTranspose` PP + `CopySpan` `TQueBind<..., 2>` PP (no 5HD) |
| `V79_B2_PP_PACK_FULLUB` | `v7.9` | `2026/12/15 15:49:51` | Runtime Error | `0.00` | — | `4.84 / 4.19 / 6.11 / 13.48 / 4.42` | — | ID `1969359`; `kMaxTile=96KB` exhausted 192 KB physical UB |
| `V79_C1_BLOCK32_2D` | `v7.9` | `2026/12/15 16:17:00` | Runtime Error | `0.00` | — | `4.68 / 3.88 / 6.01 / 14.49 / 4.35` | — | ID `1969848`; GM↔UB `DataCopy` caused hidden-test RE |
| `V79_C2_BLOCK32_2D_MULTICORE` | `v7.9` | `2026/12/15 16:22:37` | Runtime Error | `0.00` | — | `4.68 / 4.25 / 6.01 / 13.51 / 4.53` | — | ID `1969961`; same GM↔UB `DataCopy` RE |
| `V79_C2_MULTICORE_ONLY` | `v7.9` | `2026/12/15 16:45:01` | **Pass** (50/50) | **52.09** | 305 | `4.79 / 4.06 / 6.44 / 14.56 / 4.57` | `-1.69` | Host-only `FlatPlan 128→32 KB` + `grain 2048/4096` (kernel identical to `v7.9`) |
| `V79_C1_FIX_PAD` | `v7.9` | `2026/12/15 16:55:14` | **Pass** (50/50) | **50.54** | 316 | `4.74 / 4.05 / 6.00 / 13.62 / 4.64` | `-3.24` | GM↔UB restored to `DataCopyPad` (RE fixed); UB↔UB `DataCopy` 2D transpose |

*(Reference TBest on Tests 1–5: `3.54 / 3.28 / 3.30 / 3.32 / 3.24 µs`)*

## Verified Atlas A2 (910B / CANN 9.1.0) Hardware & Compiler Redlines

1. **Zero C++11 lambdas in `op_kernel/`**: BiSheng CCE compiles lambdas inside `__aicore__` functions as `__host__`. Enforced via `check_bisheng_cce.py` (0 CE across all 9 post-gate submissions).
2. **NEVER use `DataCopy` for GM↔UB**: Causes hidden-test RE on 910B CANN 9.1.0 (`V79_C1`/`C2` RE → `V79_C1_FIX_PAD` 50/50 Pass once GM↔UB reverted to `DataCopyPad`). Always use `DataCopyPad` for GM↔UB.
3. **NEVER raise `kMaxTile` above `64 KB`**: With `slots=2`, `96 KB` allocates `192,512 B` UB, leaving only 4 KB on 192 KB physical UB for `TPipe`/compiler spills → RE (`V79_B2`).

## Controlled A/B Factor Attribution (vs `v7.9` `53.78`)

- **Positive**: `Band` + `GridTranspose` `TQue<..., 2>` Ping-Pong gained **`+1.10` pts** (`52.20 → 53.30` on `V79_ARCH1 → ARCH2`).
- **Negative (Ruled Out)**:
  - 16/32-bit `TransDataTo5HD` (`-1.58` pts): scalar `srcList`/`dstList` loops + `PipeBarrier` lose to single-instruction `Gather`.
  - `CopySpan` `TQueBind<..., 2>` Ping-Pong (`-1.50` pts): regressed compared to `Band`/`GridTranspose`-only Ping-Pong.
  - Host `FlatPlan 128 KB → 32 KB` + smaller `grain` (`-1.69` pts): single-core UB `FlatGather` beats multi-core 512B-split `Pack` on 32–128 KB odd-run tensors.
  - `runBytes >= 32` UB↔UB 2D transpose `Block32Band` (`-3.24` pts): extra `MTE2→V→MTE3` UB copy stage loses to `v7.9` `CTD_NLAST` direct L2-cached `Pack` `DataCopyPad`.

## Next-Round Roadmap (Breaking `53.78` → `65–85`)

1. **Pure `v7.9` + `Band`/`GridTranspose` Ping-Pong ONLY** (no 5HD, no `CopySpan` PP) to immediately surpass `53.78`.
2. **Eliminate the non-power-of-2 / odd-dimension `SelectGridHost` cliff**: Shapes failing `step % block == 0` or `inner % n2 == 0` currently fall back to element-by-element `Pack`; add vectorized gather/tile handling + zero-bloat byte Gather for Test 4 (`14.72 → ~4.3 µs`).
3. **Raw static-UB small kernels (`<= 16 KB`)**: Strip `TPipe`/`TQue` launch overhead to push Tests 1–5 (`3.91–6.10 µs`) toward the `3.24–3.54 µs` TBest floor.
