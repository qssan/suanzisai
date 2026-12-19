from prepare716 import *
d=paths(W/'k10/code')
s=d[cpp].decode()
anchor='__aicore__ inline void RawRows('
packed='''// Only for two-axis row plans. The host has bounded the scalar seed and
// guaranteed that the dense buffers fit inside the original padded budget.
__aicore__ inline void RawMergedRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t word = kPayloadBytes ? (kPayloadBytes >= 4 ? 4U : 2U) : p.wordBytes;
    const uint32_t total = p.totalBytes, lanes = p.runBytes / word;
    const uint32_t width = p.extent[1], group = p.seedGroup, unit = p.seedWords;
    const uint32_t copies = p.extent[0] / group, delta = group * p.srcStride[0];
    auto in = (__ubuf__ uint8_t*)uint64_t(256);
    auto out = (__ubuf__ uint8_t*)uint64_t(256 + Align32(total));
    auto index = (__ubuf__ int32_t*)uint64_t(256 + 2 * Align32(total));
    RawRead(in, x, total);
    uint32_t at = 0;
    for (uint32_t j = 0; j < group; ++j) {
        uint32_t off = j * p.srcStride[0];
        for (uint32_t i = 0; i < width; ++i) {
            for (uint32_t l = 0; l < lanes; ++l) index[at++] = static_cast<int32_t>(off + l * word);
            off += p.srcStride[1];
        }
    }
    RawScalarReady();
    RawRepeat(index, unit, copies, delta);
    const uint32_t tail = total / word - unit * copies;
    if (tail) {
        // Only valid offsets are produced. Each full group occupies whole UB lines.
        AddsImpl<int32_t>(index + copies * unit, index, static_cast<int32_t>(copies * delta),
                         static_cast<int32_t>(tail));
        pipe_barrier(PIPE_V);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawReorderWord(out, in, index, word, total, total);
    RawWrite(y, out, 1, total);
}
'''
s=s.replace(anchor,packed+anchor)
a=s.index('    }else{',s.index('void RawSeedGeneral('))
b=s.index('    RawScalarReady();',a)
s=s[:a]+'''    } else {
        // Walk each contiguous run once. Decode only the outer coordinates
        // when a seed spans more than one row of the innermost axis.
        const uint32_t last = p.rank - 1, width = p.extent[last];
        const uint32_t runs = p.seedWords / lanes;
        uint32_t at = 0;
        for (uint32_t first = 0, row = 0; first < runs; first += width, ++row) {
            uint32_t outer = row, off = 0;
            for (uint32_t d = last; d && outer; --d) {
                off += (outer % p.extent[d - 1]) * p.srcStride[d - 1];
                outer /= p.extent[d - 1];
            }
            const uint32_t n = static_cast<uint32_t>(Minimum(width, runs - first));
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t l = 0; l < lanes; ++l) index[at++] = static_cast<int32_t>(off + l * word);
                off += p.srcStride[last];
            }
        }
    }
'''+s[b:]
s=s.replace('    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDSmall);','    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDSmall);\n    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);')
s=s.replace('    } else if constexpr (schMode == CTD_ROW) {','''    } else if constexpr (schMode == CTD_MERGED_ROWS) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatRowGather(x, y, data);
#else
        RawMergedRows(x, y, data);
#endif
    } else if constexpr (schMode == CTD_ROW) {''')
d[cpp]=s.encode()
key='op_kernel/confusion_transpose_d_tiling_key.h'
d[key]=d[key].replace(b'#define CTD_BATCH_LARGE 12',b'#define CTD_BATCH_LARGE 12\n#define CTD_MERGED_ROWS 13').replace(b'CTD_BATCH_LARGE))',b'CTD_BATCH_LARGE, CTD_MERGED_ROWS))')
host='op_host/confusion_transpose_d_tiling.cpp'
d[host]=d[host].decode().replace('''        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(flat.kind == 2 ?''','''        // A full group forms a 32-byte multiple. Limit setup to long runs
        // of equally spaced output rows with enough work to amortize it.
        if (flat.kind == 1 && flat.rank == 2 && flat.extent[0] >= 128) {
            const uint32_t row = flat.extent[1] * flat.runBytes;
            if (row % 32) {
                const uint32_t group = 32U / (row & (0U - row));
                const uint32_t seed = group * row / flat.wordBytes;
                if (seed <= 288 && seed <= 2U * flat.extent[0]) {
                    flat.kind = 3;
                    flat.seedGroup = group;
                    flat.seedWords = seed;
                }
            }
        }
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(flat.kind == 3 ? GET_TPL_TILING_KEY(CTD_MERGED_ROWS) :
                              flat.kind == 2 ?''').encode()
ut='tests/ut/op_kernel/test_confusion_transpose_d.cpp'
d[ut]=d[ut].replace(b'key == CTD_BYTE)',b'key == CTD_BYTE || key == CTD_MERGED_ROWS)')
assert d[key].count(b'CTD_MERGED_ROWS')==3 and d[host].count(b'CTD_MERGED_ROWS')==1
stage('lean',d);payload('lean',d)
