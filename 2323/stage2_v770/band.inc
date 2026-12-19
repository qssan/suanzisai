// Shift internal cuts to physical lines. Read overlap is allowed, write overlap is not.
__aicore__ inline uint32_t PhysicalCut(uint32_t i, uint32_t count, uint32_t total,
                                      uint32_t step, uint32_t bias)
{
    if (!i) return 0U;
    if (i == count) return total;
    const uint64_t ideal = step >= 512U && total / step >= count
        ? (uint64_t(total / step) * i / count) * step : uint64_t(total) * i / count;
    return static_cast<uint32_t>(Minimum(total, ((ideal + bias + 511ULL) & ~511ULL) - bias));
}

__aicore__ inline void WriteEdge(GlobalTensor<uint8_t> dst, LocalTensor<uint8_t> b,
                                 uint32_t at, uint32_t block, uint32_t lo, uint32_t hi)
{
    const uint32_t start = at < lo ? lo : at;
    const uint32_t stop = at + block > hi ? hi : at + block;
    if (start < stop) {
        const DataCopyExtParams edge{1, stop - start, 0, 0, 0};
        DataCopyPad(dst[start], b[start - at], edge);
    }
}

__aicore__ inline void WriteBand(GlobalTensor<uint8_t> dst, LocalTensor<uint8_t> b,
                                 uint32_t at, uint32_t block, uint32_t step,
                                 uint32_t n, uint32_t lo, uint32_t hi)
{
    uint32_t first = 0U;
    if (at < lo) {
        WriteEdge(dst, b, at, block, lo, hi);
        first = 1U;
    }
    if (first == n) return;
    const uint32_t last = at + (n - 1U) * step;
    if (last + block > hi) {
        --n;
        WriteEdge(dst, b[n * block], last, block, lo, hi);
    }
    if (n > first) {
        const bool dense = step == block;
        const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1U : n - first),
            dense ? (n - first) * block : block, 0, step - block, 0};
        DataCopyPad(dst[at + first * step], b[first * block], write);
    }
}

