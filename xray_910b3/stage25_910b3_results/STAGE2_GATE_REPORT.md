# Stage-2 910B3 Hardware & mssanitizer Gate Report

Run: `stage2-20261219-190443-63572`

## Operator 2323 (PB Baseline: `2323_V736`)

| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2323_V736 | 65/65 | — | 17 | 1.000x | 1.000x | 0.0% | **BASELINE** |
| 2323_S2D | 65/65 | PASS (14) | 17 | 1.008x | 1.103x | +2.5% (T3) | **CHECK-REG** |

### 2323 Per-Case Device Time (µs) vs `2323_V736`

| Case | Bucket | 2323_V736 | 2323_S2D |
| --- | --- | --- | --- |
| NLAST | NLAST | 7.10 | 7.10 (+0.0%) |
| RE_fp16_65568 | RE | 2.24 | 2.20 (-1.7%) |
| T1 | public_proxy | 4.54 | 4.62 (+1.8%) |
| T2 | public_proxy | 4.60 | 4.44 (-3.5%) |
| T3 | public_proxy | 4.80 | 4.92 (+2.5%) |
| T4 | public_proxy | 4.90 | 4.74 (-3.2%) |
| T5 | public_proxy | 4.66 | 4.62 (-0.9%) |
| batch5HD_3d | 5HD | 11.72 | 9.10 (-22.4%) |
| batch5HD_4d | 5HD | 5.54 | 4.66 (-15.9%) |
| grid5HD | 5HD | 25.70 | 9.46 (-63.2%) |
| grid_1024x512_aligned | alignment | 7.96 | 8.08 (+1.5%) |
| grid_1024x512_off32 | alignment | 20.06 | 19.90 (-0.8%) |
| grid_256x1024_aligned | alignment | 8.14 | 6.60 (-18.9%) |
| grid_256x1024_off32 | alignment | 11.70 | 11.72 (+0.2%) |
| grid_512x512_aligned | alignment | 7.14 | 7.28 (+2.0%) |
| grid_512x512_off32 | alignment | 12.42 | 12.32 (-0.8%) |
| unit_fp32_131072 | RE_unit | 3.88 | 3.90 (+0.5%) |

## Operator 2326 (PB Baseline: `2326_V57A`)

| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2326_V57A | 38/42 | — | 15 | 1.000x | 1.000x | 0.0% | **BASELINE** |
| 2326_S2D | 40/42 | PASS (14) | 15 | 1.002x | 1.057x | +62.8% (wide_fp16_8192) | **FAIL** |

### 2326 Per-Case Device Time (µs) vs `2326_V57A`

| Case | Bucket | 2326_V57A | 2326_S2D |
| --- | --- | --- | --- |
| T1 | public | 5.14 | 5.12 (-0.4%) |
| T2 | public | 5.08 | 5.32 (+4.7%) |
| T3 | public | 9.42 | 9.60 (+1.9%) |
| T4 | public | 5.68 | 5.50 (-3.2%) |
| T5 | public | 9.68 | 9.86 (+1.8%) |
| hunt_bf16_mixed | hunter | 11.52 | 9.94 (-13.7%) |
| hunt_bf16_nostats | hunter | 9.52 | 9.74 (+2.3%) |
| hunt_bf16_partial | hunter | 17.98 | 16.66 (-7.3%) |
| hunt_bf16_row | hunter | — | 49.04 |
| hunt_fp16_mixed | hunter | 7.08 | 5.30 (-25.1%) |
| transformer_bf16_4096 | transformer | 430.09 | 429.27 (-0.2%) |
| transformer_bf16_768 | transformer | 194.98 | 81.46 (-58.2%) |
| wide_bf16_32768 | wide | 1783.52 | 1784.08 (+0.0%) |
| wide_bf16_8192 | wide | 448.69 | 449.27 (+0.1%) |
| wide_fp16_8192 | wide | 9.26 | 15.08 (+62.8%) |
| wide_fp32_8192 | wide | 9.40 | 9.38 (-0.2%) |

## Operator 2327 (PB Baseline: `2327_v57_01`)

| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2327_v57_01 | 33/33 | — | 17 | 1.000x | 1.000x | 0.0% | **BASELINE** |
| 2327_S2D | 33/33 | PASS (16) | 17 | 1.017x | 1.188x | +9.0% (B256_t150_fp16) | **CHECK-REG** |

### 2327 Per-Case Device Time (µs) vs `2327_v57_01`

| Case | Bucket | 2327_v57_01 | 2327_S2D |
| --- | --- | --- | --- |
| B1 | T_public | 9.48 | 9.74 (+2.7%) |
| B256_t150_fp16 | DENSE | 24.48 | 26.68 (+9.0%) |
| B512_t16_bf16 | MID | 24.32 | 20.10 (-17.3%) |
| B512_t2_fp32 | SPARSE | 14.16 | 11.70 (-17.4%) |
| E2_allneg | T_public | 5.82 | 5.82 (-0.0%) |
| M16384_t16_fp32 | MID | 28.72 | 30.02 (+4.5%) |
| M16384_t1_fp32 | SPARSE | 23.26 | 22.88 (-1.6%) |
| M16384_t200_fp32 | DENSE | 69.64 | 71.98 (+3.4%) |
| R4096_t16_fp16 | MID | 34.14 | 24.00 (-29.7%) |
| R4096_t200_fp32 | DENSE | 101.04 | 28.44 (-71.9%) |
| R4096_t4_fp32 | SPARSE | 31.62 | 11.32 (-64.2%) |
| T1 | T_public | 6.26 | 5.92 (-5.4%) |
| T2 | T_public | 5.88 | 5.08 (-13.6%) |
| T3 | T_public | 6.32 | 6.58 (+4.1%) |
| T4 | T_public | 7.64 | 8.04 (+5.2%) |
| T5 | T_public | 7.16 | 6.88 (-3.9%) |
| dup_oob | T_public | 6.44 | 7.00 (+8.7%) |

