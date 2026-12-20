// Keep original read jobs, including their original tail sizes.
// Clip vector results to a physical cache line partition, never shift the source tile.
static __aicore__ __attribute__((noinline)) void ClipBand(GlobalTensor<uint8_t> dst,
    LocalTensor<uint8_t> b, uint32_t at, uint32_t block, uint32_t step, uint32_t n,
    uint32_t lo, uint32_t hi)
{
    if (at >= hi) return;
    const uint32_t last = at + (n-1U)*step;
    if (last + block <= lo) return;
    uint32_t first = 0;
    if (at < lo) first = (lo-at)/step;
    if (last >= hi) n = (hi-1U-at)/step + 1U;
    if (first >= n) return;
    const uint32_t head = at + first*step;
    if (head < lo) {
        const uint32_t stop = head + block < hi ? head + block : hi;
        if (stop > lo) DataCopyPad(dst[lo], b[first*block+(lo-head)], DataCopyExtParams{1,stop-lo,0,0,0});
        ++first;
    }
    if (first >= n) return;
    const uint32_t tail = at + (n-1U)*step;
    if (tail + block > hi) {
        --n;
        DataCopyPad(dst[tail], b[n*block], DataCopyExtParams{1,hi-tail,0,0,0});
    }
    if (first < n) {
        const bool dense = step == block;
        const DataCopyExtParams out{static_cast<uint16_t>(dense ? 1U : n-first),
            dense ? (n-first)*block : block, 0, step-block, 0};
        DataCopyPad(dst[at+first*step], b[first*block], out);
    }
}
