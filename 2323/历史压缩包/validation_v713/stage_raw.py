from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'work/p5_raw/code'
shutil.copytree(ROOT / 'work/p4_tiny/code', CODE, dirs_exist_ok=True)


def edit(name, before, after):
    p = CODE / name;s = p.read_text(encoding='utf-8')
    assert s.count(before) == 1, (name, before[:70])
    p.write_text(s.replace(before, after), encoding='utf-8', newline='\n')


edit('op_kernel/confusion_transpose_d_tiling_key.h', '#define CTD_TINY 12',
     '#define CTD_TINY 12\n#define CTD_RAW 13')
p = CODE / 'op_kernel/confusion_transpose_d_tiling_key.h';s = p.read_text()
assert s.count('CTD_BATCH, CTD_TINY') == 2
p.write_text(s.replace('CTD_BATCH, CTD_TINY', 'CTD_BATCH, CTD_TINY, CTD_RAW'),
             encoding='utf-8', newline='\n')
edit('op_host/confusion_transpose_d_tiling.cpp',
     'context->SetTilingKey(GET_TPL_TILING_KEY(CTD_TINY));',
     'context->SetTilingKey(GET_TPL_TILING_KEY(CTD_RAW));')
edit('op_kernel/confusion_transpose_d.cpp',
     'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDFlat);',
     'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDFlat);\n'
     '    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);')
edit('op_kernel/confusion_transpose_d.cpp',
     '} else if constexpr (schMode == CTD_BATCH) {',
     '''} else if constexpr (schMode == CTD_RAW) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
        RawSeedGather(x, y, data);
    } else if constexpr (schMode == CTD_BATCH) {''')
edit('op_kernel/confusion_transpose_d.cpp',
     '__aicore__ inline void BatchGather(',
     '''#ifndef CTD_SOFT_MOCK
// Intrinsic forms verified against this instance's CANN9.1.0 dav_c220 headers.
__aicore__ inline void RawRepeat(__ubuf__ int32_t* index, uint32_t unit,
                                 uint32_t count, uint32_t delta)
{
    for (uint32_t n = 1; n < count; n *= 2) {
        const uint32_t more = static_cast<uint32_t>(Minimum(n, count - n));
        AddsImpl<int32_t>(index + n * unit, index, static_cast<int32_t>(n * delta),
                          static_cast<int32_t>(more * unit));
        pipe_barrier(PIPE_V);
    }
}

template<class T>
__aicore__ inline void RawGather(__ubuf__ uint8_t* out, __ubuf__ uint8_t* in,
                                 __ubuf__ int32_t* index, uint32_t total)
{
    const uint32_t count = total / sizeof(T), lanes = 256 / sizeof(T);
    const uint32_t repeats = count / lanes, tail = count % lanes;
    if (repeats) GatherImpl<T>((__ubuf__ T*)out, (__ubuf__ T*)in,
        (__ubuf__ uint32_t*)index, total, 0, static_cast<uint64_t>(lanes),
        static_cast<uint8_t>(repeats), static_cast<uint16_t>(8));
    if (tail) {
        const uint32_t at = count - tail;
        GatherImpl<T>((__ubuf__ T*)out + at, (__ubuf__ T*)in,
            (__ubuf__ uint32_t*)index + at, total, 0, static_cast<uint64_t>(tail),
            static_cast<uint8_t>(1), static_cast<uint16_t>(8));
    }
    pipe_barrier(PIPE_V);
}
#endif

__aicore__ inline void RawSeedGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
#ifdef CTD_SOFT_MOCK
    // This checks Host/LUT semantics only; it does not simulate raw instructions.
    FlatSeedGather(x, y, p);
#else
    const uint32_t total = p.totalBytes, word = p.wordBytes;
    if (!total || total > 16384 || (word != 2 && word != 4) || total / word > 8192) return;
    const uint32_t capacity = Align32(total), lanes = p.runBytes / word;
    // No TPipe or other automatic UB allocations coexist in this entry.
    // Reserve the prefix; total address extent stays below 184KiB.
    constexpr uint32_t base = 256;
    if (base + 2 * capacity + Align32(total / word * 4) > 184U * 1024U) return;
    auto in = (__ubuf__ uint8_t*)(uint64_t(base));
    auto out = (__ubuf__ uint8_t*)(uint64_t(base + capacity));
    auto index = (__ubuf__ int32_t*)(uint64_t(base + 2 * capacity));
    copy_gm_to_ubuf_align_b8(in, (__gm__ uint8_t*)x, 0, 1, total, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t i = 0; i < p.seedWords; ++i) {
        uint32_t linear = i / lanes, offset = i % lanes * word;
        for (uint32_t d = p.rank; d && linear; --d) {
            offset += (linear % p.extent[d - 1]) * p.srcStride[d - 1];
            linear /= p.extent[d - 1];
        }
        index[i] = static_cast<int32_t>(offset);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    uint32_t entries = p.seedWords;
    if (p.seedAxis < p.rank) {
        const uint32_t n = p.extent[p.seedAxis] / p.seedGroup;
        RawRepeat(index, entries, n, p.seedGroup * p.srcStride[p.seedAxis]); entries *= n;
    }
    for (uint32_t d = p.seedAxis; d > 0; --d) {
        RawRepeat(index, entries, p.extent[d - 1], p.srcStride[d - 1]); entries *= p.extent[d - 1];
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (word == 4) RawGather<uint32_t>(out, in, index, total);
    else RawGather<uint16_t>(out, in, index, total);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)y, out, 0, 1, total, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#endif
}

__aicore__ inline void BatchGather(''')
print('STAGED_RAW: dedicated no-TPipe exact-byte DMA + pointer SIMD prototype')
