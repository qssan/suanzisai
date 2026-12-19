# 2323 Stage-4 (`v772`) 破局优化包

> 母包：`2323/stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip`（50/50 PASS，`65/65` 精度，14/14 `mssanitizer` PASS）

## 一键在 910B3 生成两个 38 文件纯 LF 提交包

```bash
git pull && bash 2323/stage4_v772/build_stage4_zips.sh
# 输出：
#   2323/stage4_v772/zips/2323_S4A_ZERO_TPIPE_TINY_NOINLINE_CLEAN38.zip
#   2323/stage4_v772/zips/2323_S4B_SAFE_OFF32_AND_4D5HD_CLEAN38.zip
```

## 包清单与改动说明

### 1. `2323_S4A_ZERO_TPIPE_TINY_NOINLINE_CLEAN38.zip`（P0 稳赢主力包，0 Host 改动）
- **相对 `S3A` 修改文件（仅 1 个）**：
  - `code/op_kernel/confusion_transpose_d.cpp`
- **核心改动**：
  1. **`RawTinyScalar` 极简零 `TPipe` / 零 Vector 快路径（直砍 `T1–T5` `4.5–5.1 µs → 3.3–3.6 µs`）**：
     - 覆盖 `CTD_ROW`（`T1 480B / T2 240B / T3 120B`）、`CTD_FLAT`（`T5 24B`）的 `<= 512B` 小张量，以及 `CTD_BYTE`（`T4 60B`）、`CTD_SEED` 的 `<= 128B` 小张量。
     - 与被淘汰的 `S2C`（多次散碎 GM DMA）完全不同：仅发 **1 次连续 `copy_gm_to_ubuf_align_b8` + UB 内 `uint32_t/uint16_t/uint8_t` 标量重排 + 1 次连续 `copy_ubuf_to_gm_align_b8`**，零 `TPipe`、零 Vector 指令、零 `Cast/Gather`。
  2. **冷路径 `static __aicore__ __attribute__((noinline))` 隔离（根治 `T1–T5` `9.2%–16.1%` I$ miss）**：
     - 将 `GridTranspose` / `DispatchStrided` / `ByteGather` / `RawSeedGeneral` / `RawRows` / `RawFlat` / `RawByteGather` / `RawNonLast` 全部标为 `static __aicore__ __attribute__((noinline))`，把 `T1–T5` 热入口压缩至 ~300B。
  3. **合入已验证胜者 `V756` (`RawNonLast`)**：
     - 消除 `S3A` 在 `NLAST (+3.7%)` 与 `unit_fp32_131072 (+4.6%)` 上的退化。

### 2. `2323_S4B_SAFE_OFF32_AND_4D5HD_CLEAN38.zip`（P0 高上限破局包）
- **相对 `S3A` 修改文件（2 个）**：
  - `code/op_host/confusion_transpose_d_tiling.cpp`
  - `code/op_kernel/confusion_transpose_d.cpp`
- **核心改动（在 `S4A` 全部优化基础上叠加）**：
  1. **严格收口版 `off32` `PhysicalCut` + `WriteEdge` + `WriteBand`（`CTD_GRID` 专用）**：
     - 仅在 `y % 32 == 0 && grid.pack == 1 && grid.step >= 512 && grid.step % 512 == 0 && runBytes >= 2 && totalBytes <= 0x7FFFFFFF` 时放行，彻底排除 `CTD_STRIDED`、`pack > 1`、`int8 Align32` 回退移位等高风险面，并在 `WriteBand` 增加 `at >= hi` / `at + block <= lo` 防御性门禁。
  2. **安全 4D 连续 batch `useHalf5HD`**：
     - 沿用 `S3A` 3D 50/50 PASS 严格边界，仅对 `y % 512 == 0`、`srcStride[2] == 2`、`srcStride[3] == 2*rows <= 65535`、`srcStride[0/1] % (rows*step) == 0` 的 4D 独立稠密矩阵 batch 放行（零 UB 增量）。

## 910B3 实机准出门禁（提交 CANNJudge 前必须全过）
1. `verify` 65/65 精度 PASS（含 `T1–T5`、`off32`、`batch5HD_3d/4d`、`NLAST`、`RE_fp16_65568`）。
2. `--cce-enable-sanitizer` 4 模式（`memcheck` / `synccheck` / `racecheck` / `initcheck`）在 **含 `T1–T5` 与 `off32` 用例** 上全 0 ERR（**尤其 `S4B` 必须跑完 `off32` 4 模式 `mssanitizer` 方可上传 CANNJudge**）。
3. `msprof` 正反向配对验证 `T1–T5` 耗时与 `I$ miss` 下降幅度，以及 `off32`、`NLAST`、`unit_fp32` 收益。
