# Stage-2 910B3 Hardware & mssanitizer Gate Report

Run: `stage2-20261219-195124-105503`

## Operator 2323 (PB Baseline: `2323_V736`)

| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2323_V736 | 65/65 | — | 17 | 1.000x | 1.000x | 0.0% | **BASELINE** |
| 2323_S3A | 65/65 | PASS (14) | 17 | 1.038x | 1.093x | +11.4% (grid_256x1024_off32) | **CHECK-REG** |

### 2323 Per-Case Device Time (µs) vs `2323_V736`

| Case | Bucket | 2323_V736 | 2323_S3A |
| --- | --- | --- | --- |
| NLAST | NLAST | 7.12 | 7.38 (+3.7%) |
| RE_fp16_65568 | RE | 2.32 | 2.14 (-7.8%) |
| T1 | public_proxy | 4.74 | 4.52 (-4.7%) |
| T2 | public_proxy | 4.56 | 4.60 (+0.9%) |
| T3 | public_proxy | 4.92 | 4.74 (-3.6%) |
| T4 | public_proxy | 4.88 | 5.08 (+4.1%) |
| T5 | public_proxy | 4.58 | 4.50 (-1.7%) |
| batch5HD_3d | 5HD | 10.82 | 8.12 (-25.0%) |
| batch5HD_4d | 5HD | 5.30 | 4.44 (-16.2%) |
| grid5HD | 5HD | 25.34 | 10.40 (-59.0%) |
| grid_1024x512_aligned | alignment | 9.10 | 8.60 (-5.5%) |
| grid_1024x512_off32 | alignment | 19.88 | 19.98 (+0.5%) |
| grid_256x1024_aligned | alignment | 7.56 | 6.64 (-12.2%) |
| grid_256x1024_off32 | alignment | 10.88 | 12.12 (+11.4%) |
| grid_512x512_aligned | alignment | 8.26 | 7.78 (-5.8%) |
| grid_512x512_off32 | alignment | 13.10 | 13.50 (+3.1%) |
| unit_fp32_131072 | RE_unit | 3.88 | 4.06 (+4.6%) |

## Operator 2326 (PB Baseline: `2326_V57A`)

| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2326_V57A | 38/42 | — | 15 | 1.000x | 1.000x | 0.0% | **BASELINE** |
| 2326_S3A | 40/42 | PASS (16) | 15 | 1.010x | 1.092x | +9.1% (T2) | **FAIL** |
| 2326_S3B | 40/42 | PASS (16) | 15 | 0.999x | 0.818x | +213.7% (hunt_bf16_nostats) | **FAIL** |

### 2326 Per-Case Device Time (µs) vs `2326_V57A`

| Case | Bucket | 2326_V57A | 2326_S3A | 2326_S3B |
| --- | --- | --- | --- | --- |
| T1 | public | 5.14 | 4.84 (-5.8%) | 5.10 (-0.8%) |
| T2 | public | 5.06 | 5.52 (+9.1%) | 5.42 (+7.1%) |
| T3 | public | 9.58 | 9.60 (+0.2%) | 29.90 (+212.1%) |
| T4 | public | 5.86 | 5.54 (-5.5%) | 5.46 (-6.8%) |
| T5 | public | 9.76 | 9.66 (-1.0%) | 25.26 (+158.8%) |
| hunt_bf16_mixed | hunter | 11.38 | 9.80 (-13.9%) | 29.32 (+157.6%) |
| hunt_bf16_nostats | hunter | 9.50 | 9.40 (-1.1%) | 29.80 (+213.7%) |
| hunt_bf16_partial | hunter | 17.58 | 17.20 (-2.2%) | 17.06 (-3.0%) |
| hunt_bf16_row | hunter | — | 49.22 | 49.30 |
| hunt_fp16_mixed | hunter | 7.10 | 5.42 (-23.7%) | 5.20 (-26.8%) |
| transformer_bf16_4096 | transformer | 429.45 | 430.21 (+0.2%) | 431.07 (+0.4%) |
| transformer_bf16_768 | transformer | 195.14 | 82.02 (-58.0%) | 81.16 (-58.4%) |
| wide_bf16_32768 | wide | 1783.38 | 1783.86 (+0.0%) | 1784.36 (+0.1%) |
| wide_bf16_8192 | wide | 448.55 | 448.57 (+0.0%) | 448.61 (+0.0%) |
| wide_fp16_8192 | wide | 10.08 | 10.06 (-0.2%) | 9.72 (-3.6%) |
| wide_fp32_8192 | wide | 8.50 | 8.82 (+3.8%) | 9.40 (+10.6%) |

## Operator 2327 (PB Baseline: `2327_v57_01`)

| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2327_v57_01 | 33/33 | — | 17 | 1.000x | 1.000x | 0.0% | **BASELINE** |
| 2327_S3A | 33/33 | PASS (16) | 17 | 1.109x | 1.231x | +13.2% (dup_oob) | **CHECK-REG** |
| 2327_S3B | 33/33 | PASS (16) | 17 | 1.112x | 1.284x | +16.3% (dup_oob) | **CHECK-REG** |

### 2327 Per-Case Device Time (µs) vs `2327_v57_01`

| Case | Bucket | 2327_v57_01 | 2327_S3A | 2327_S3B |
| --- | --- | --- | --- | --- |
| B1 | T_public | 9.30 | 9.38 (+0.9%) | 9.38 (+0.9%) |
| B256_t150_fp16 | DENSE | 24.66 | 26.92 (+9.2%) | 27.32 (+10.8%) |
| B512_t16_bf16 | MID | 25.68 | 15.56 (-39.4%) | 19.62 (-23.6%) |
| B512_t2_fp32 | SPARSE | 12.98 | 14.46 (+11.4%) | 13.10 (+0.9%) |
| E2_allneg | T_public | 5.84 | 4.90 (-16.1%) | 4.98 (-14.7%) |
| M16384_t16_fp32 | MID | 31.34 | 26.78 (-14.6%) | 21.64 (-30.9%) |
| M16384_t1_fp32 | SPARSE | 26.84 | 24.10 (-10.2%) | 15.90 (-40.8%) |
| M16384_t200_fp32 | DENSE | 68.16 | 72.44 (+6.3%) | 64.14 (-5.9%) |
| R4096_t16_fp16 | MID | 33.42 | 25.34 (-24.2%) | 22.70 (-32.1%) |
| R4096_t200_fp32 | DENSE | 102.14 | 27.82 (-72.8%) | 27.00 (-73.6%) |
| R4096_t4_fp32 | SPARSE | 31.26 | 11.32 (-63.8%) | 11.16 (-64.3%) |
| T1 | T_public | 6.42 | 6.26 (-2.5%) | 6.16 (-4.0%) |
| T2 | T_public | 5.92 | 5.62 (-5.1%) | 5.44 (-8.1%) |
| T3 | T_public | 6.30 | 5.74 (-8.9%) | 5.98 (-5.1%) |
| T4 | T_public | 7.76 | 7.00 (-9.8%) | 6.98 (-10.0%) |
| T5 | T_public | 7.14 | 6.34 (-11.2%) | 6.38 (-10.6%) |
| dup_oob | T_public | 6.38 | 7.22 (+13.2%) | 7.42 (+16.3%) |

