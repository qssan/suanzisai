// Header is 32 bytes; offsets are generated in final output order by Host.
__aicore__ inline void TinyMap(GM_ADDR x, GM_ADDR y, GM_ADDR meta)
{
    const auto h = (__gm__ uint32_t*)meta;
    const uint32_t n = h[0], word = h[1];
    auto input = (__ubuf__ uint8_t*)uint64_t(256U);
    auto output = (__ubuf__ uint8_t*)uint64_t(768U);
    auto lut = (__ubuf__ int32_t*)uint64_t(1280U);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)lut, (__gm__ uint8_t*)meta + 32U,
                            0, 1, 4U * (n / word), 0, 0, 0, 0);
    RawRead(input, x, n);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (word == 1U) {
        auto wide = (__ubuf__ half*)uint64_t(1792U);
        auto tmp = (__ubuf__ half*)uint64_t(2048U);
        CastImpl<half, uint8_t>(wide, input, RoundMode::CAST_NONE, n);
        pipe_barrier(PIPE_V);
        RawReorderByte<uint16_t>((__ubuf__ uint8_t*)tmp, (__ubuf__ uint8_t*)wide, lut, n * 2U, n * 2U);
        CastImpl<uint8_t, half>(output, tmp, RoundMode::CAST_NONE, n);
    } else if (word == 2U) {
        RawReorder<uint16_t>(output, input, lut, n, n);
    } else {
        RawReorder<uint32_t>(output, input, lut, n, n);
    }
    RawWrite(y, output, 1U, n);
}

// Walk only full contiguous runs or fragments; no pitched DMA and no 65536-byte bursts.
static __aicore__ __attribute__((noinline)) void StreamRuns(GM_ADDR x, GM_ADDR y, const CTDCompact& p)
{
    const uint32_t id = GetBlockIdx();
    const uint64_t bias = reinterpret_cast<uint64_t>(y) & 511ULL;
    const uint64_t lines = (p.totalBytes + bias + 511ULL) >> 9;
    uint64_t pos = id ? ((id * lines / p.blockCount) << 9) - bias : 0ULL;
    const uint64_t end = id + 1U == p.blockCount ? p.totalBytes :
        (((id + 1ULL) * lines / p.blockCount) << 9) - bias;
    auto buf = (__ubuf__ uint8_t*)uint64_t(256U);
    while (pos < end) {
        uint32_t idx = static_cast<uint32_t>(pos) / p.runBytes;
        const uint32_t rem = static_cast<uint32_t>(pos) % p.runBytes;
        uint32_t src = rem;
        for (uint32_t i = p.axisCount; i && idx; --i) {
            src += (idx % p.extent[i-1]) * p.srcStride[i-1];
            idx /= p.extent[i-1];
        }
        const uint32_t n = static_cast<uint32_t>(Minimum(61440ULL, Minimum(end-pos, p.runBytes-rem)));
        copy_gm_to_ubuf_align_b8(buf, (__gm__ uint8_t*)x + src, 0, 1, n, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)y + pos, buf, 0, 1, n, 0, 0, 0, 0);
        pos += n;
        if (pos < end) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
