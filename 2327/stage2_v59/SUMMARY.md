# 2327 MultilabelMarginLoss · Stage 2 (`stage2_v59`)

## True PB Baseline
- `2327/历史压缩包/MultilabelMarginLoss_2327_v47.0_C1_submit.zip` (`80,046 B`, live PB `33.67`; `v57_01` `29.43` today is `v47.0` + 2-line `x32Reuse` fix).

## Published Candidates (38 files, 0 CR, 12 TilingKeys, unique `REGISTER_TILING_DEFAULT`, BiSheng CCE pre-flight PASS)
1. **`2327_S2A_V47_CLEAN_RM_WIN_CLEAN38.zip`** (`78,486 B`):
   - Clean `v47.0` base keeping `kFastSlotWords = 128U` (512B slots, zero L2 false sharing) and clean `v47.0` `Batch` (`SCH_MODE_6/7/8`, no `PackedHist`/`DenseChunk`/`NonTargetMax` bloat).
   - Preserves `x32Reuse = x32` fix, deletes dead `VecMax1D` / `useRangePrune` / `fallbackPipe`, marks `Rounded`/`RowExact`/`ExactRange` `noinline`.
   - Cherry-picks the 3 hardware-proven `R/M` wins:
     - `NO_INTRAROW_C4096` (`uc > 4096 || (un == 1 && uc >= 512)`): cuts `R/M` (`C=1024..4096`) DMAs `196–202 → 10–34` and `SyncAll` `2 → 1`.
     - `sortThresh` (`size >= 1024`: `10U` single-core / `16U * subWorkers`): brings `R4096_t200` `3.60×` win.
     - `labelsResident`: eliminates redundant GM label reads on `C > 4096` (`M6` DMAs `738 → 418`, `-43%`).
2. **`2327_S2B_PURE_TINY_NO_TPIPE_CLEAN38.zip`** (`76,523 B`):
   - `S2A` + pure zero-`TPipe`, zero-GM-stack `StageTiny<T>` for `SCH_MODE_3/4/5` (`rows <= 64, c <= 128, k <= 512, rows*c <= 512, rows*k <= 512`).
   - Uses hardware `copy_gm_to_ubuf_align_b8` / `copy_ubuf_to_gm_align_b8` with 3 sync pairs (`MTE2→S`, `S→MTE3`, `MTE3→S`), overlaps `cnt64` zeroing + `invC` compute with `MTE2` DMA, puts scratch arrays (`order/score/weight`) in UB (`[6656..7936)`, peak UB `7,936 B`, 0 B GM stack), caches `(s0, w0, s1, w1)` in registers for `used <= 2`, and uses `noinline StageTinyExactCold` for non-finite fallback.
3. **`2327_S2C_SYNCALL_AND_BATCH_OPT_CLEAN38.zip`** (`76,540 B`):
   - `S2B` + raises `workDiv` to `1024ULL` (host & device matched) for `mode != 0 && 16 <= uc <= 512 && un*uc <= 65536`: eliminates `SyncAll` on `T6` (`2→1` core), reduces `B2` (`32→2` cores, `dma 130→10`), `B6` (`32→16` cores, `dma 130→66`, switches to batched `path=1`), `B4` (`32→18`), `B5` (`48→32`).

## Local Adversarial Verification (`verify_s2.py`, 4,403 cases vs `v47.0` PB)
- `PASS cases 4403 counts 18822189 y 29940 diffbits 20 worst 2.21625e-07 0 0 sorts 14588 raw 4038 peak 130624`
- `is_target`: 18,822,189 / 18,822,189 bit-exact (0 diff).
- `y`: FP16 worst `0`, BF16 worst `0`, FP32 worst `2.216e-7` (`<= 2 ULP`).
- Peak UB: `130,624 B` (`< 184 KB` budget); 0 workspace guard violations; 0 event leaks.
