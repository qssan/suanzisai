from pathlib import Path
import zipfile, sys, subprocess, hashlib, io, re
sys.dont_write_bytecode = True

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
S3A = D.parent / 'stage3_v771' / '2323_S3A_BATCH_ONLY_CLEAN38.zip'
K = 'code/op_kernel/confusion_transpose_d.cpp'
T = 'code/op_host/confusion_transpose_d_tiling.cpp'
U = K.replace('.cpp', '_tiling_data.h')
L = U.replace('_data', '_key')

STREAM_RUNS = r'''
// Underflow-safe contiguous run streamer for CTD_NLAST (512B-aligned core cuts).
static __aicore__ __attribute__((noinline)) void StreamRuns(GM_ADDR x, GM_ADDR y, const CTDCompact& p)
{
    const uint32_t id = GetBlockIdx();
    if (id >= p.blockCount || !p.totalBytes || !p.runBytes) return;
    const uint64_t bias = reinterpret_cast<uint64_t>(y) & 511ULL;
    const uint64_t lines = (p.totalBytes + bias + 511ULL) >> 9;
    const uint64_t rawPos = ((uint64_t(id) * lines) / p.blockCount) << 9;
    uint64_t pos = (id && rawPos > bias) ? (rawPos - bias) : 0ULL;
    if (pos > p.totalBytes) pos = p.totalBytes;
    const uint64_t rawEnd = ((uint64_t(id + 1U) * lines) / p.blockCount) << 9;
    uint64_t end = (id + 1U == p.blockCount) ? p.totalBytes
                 : ((rawEnd > bias) ? Minimum(p.totalBytes, rawEnd - bias) : 0ULL);
    if (pos >= end) return;
    auto buf = (__ubuf__ uint8_t*)uint64_t(256U);
    while (pos < end) {
        uint64_t idx = pos / p.runBytes;
        const uint64_t rem = pos % p.runBytes;
        uint64_t src = rem;
        for (uint32_t i = p.axisCount; i && idx; --i) {
            src += (idx % p.extent[i - 1U]) * p.srcStride[i - 1U];
            idx /= p.extent[i - 1U];
        }
        const uint32_t n = static_cast<uint32_t>(Minimum(61440ULL, Minimum(end - pos, p.runBytes - rem)));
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
'''

CLIP_BAND = r'''
// 32B-UB-aligned physical 512B cache-line clipped writer (guaranteed (lo-head)%32==0 & block%32==0).
static __aicore__ __attribute__((noinline)) void ClipBand(GlobalTensor<uint8_t> dst,
    LocalTensor<uint8_t> b, uint32_t at, uint32_t block, uint32_t step, uint32_t n,
    uint32_t lo, uint32_t hi)
{
    if (at >= hi || !n) return;
    const uint32_t last = at + (n - 1U) * step;
    if (last + block <= lo) return;
    uint32_t first = 0U;
    if (at < lo) first = (lo - at) / step;
    if (last >= hi) n = (hi - 1U - at) / step + 1U;
    if (first >= n) return;
    const uint32_t head = at + first * step;
    if (head < lo) {
        const uint32_t stop = (head + block < hi) ? (head + block) : hi;
        if (stop > lo) DataCopyPad(dst[lo], b[first * block + (lo - head)], DataCopyExtParams{1, stop - lo, 0, 0, 0});
        ++first;
    }
    if (first >= n) return;
    const uint32_t tail = at + (n - 1U) * step;
    if (tail + block > hi) {
        --n;
        if (hi > tail) DataCopyPad(dst[tail], b[n * block], DataCopyExtParams{1, hi - tail, 0, 0, 0});
    }
    if (first < n) {
        const bool dense = (step == block);
        const DataCopyExtParams out{static_cast<uint16_t>(dense ? 1U : (n - first)),
            dense ? ((n - first) * block) : block, 0, dense ? 0U : (step - block), 0};
        DataCopyPad(dst[at + first * step], b[first * block], out);
    }
}
'''

HOST_EXTGRID = r'''    if (plan.axisCount > 4U && plan.batchRuns > 1U && plan.totalBytes <= 0x7fffffffULL &&
        raw->GetCapacity() >= sizeof(CTDExtGrid) && plan.runBytes <= 4U) {
        CTDExtGrid ext{};
        ext.plan = plan;
        if (SelectGridHost(plan, ext.grid, plan.tileBytes)) {
            if (!Store(context, ext)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_EXTGRID));
            return ge::GRAPH_SUCCESS;
        }
    }'''

def sub1(s, old, new):
    c = s.count(old)
    assert c == 1, f'Expected 1 occurrence, got {c} for:\n{old[:120]}'
    return s.replace(old, new)

def build_variant(with_band, out_zip, tag):
    with zipfile.ZipFile(S3A) as z:
        f = {n: z.read(n) for n in z.namelist()}
    k, t, u, l = [f[n].decode('utf-8') for n in (K, T, U, L)]

    # Add CTD_EXTGRID (key 14) ONLY (no unverified CTD_TINY RawReorder!)
    u = sub1(u, 'struct CTDGrid {', 'struct CTDExtGrid { ConfusionTransposeDTilingData plan; CTDGridMeta grid; };\nstruct CTDGrid {')
    l = sub1(l, '#define CTD_SPANS', '#define CTD_EXTGRID 14\n#define CTD_SPANS')
    l = l.replace('CTD_MERGED_ROWS))', 'CTD_MERGED_ROWS, CTD_EXTGRID))')
    assert l.count('CTD_EXTGRID') == 3

    t = sub1(t, 'bool SelectGridHost(const CTDCompact& p, CTDGridMeta& g)',
             'template<class Plan>\nbool SelectGridHost(const Plan& p, CTDGridMeta& g, uint32_t budget)')
    t = sub1(t, '    const uint32_t budget = p.tileBytes * p.slots;', '')
    t = sub1(t, 'SelectGridHost(t, grid)', 'SelectGridHost(t, grid, t.tileBytes * t.slots)')
    t = sub1(t, '    CTDSmall small{};', HOST_EXTGRID + '\n    CTDSmall small{};')

    k = sub1(k, '\n#endif\n\n__aicore__ inline void BatchGather',
             '\n' + STREAM_RUNS + '\n#endif\n\n__aicore__ inline void BatchGather')
    k = sub1(k, '    if constexpr (schMode == CTD_SMALL) {', '''    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 14", CTDExtGrid);
    if constexpr (schMode == CTD_EXTGRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDExtGrid, data, tiling);
        if (data.plan.blockCount > 1U && (reinterpret_cast<uint64_t>(y) & 511ULL)) {
            DispatchStrided(x, y, data.plan);
        } else {
            GridTranspose(x, y, data.plan, data.grid);
        }
    } else if constexpr (schMode == CTD_SMALL) {''')

    k = sub1(k, '        ConfusionTransposeD<schMode, CTDCompact> op;', '''#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        if constexpr (schMode == CTD_NLAST) {
            if (data.runBytes >= 512U && data.totalBytes / 512U >= data.blockCount && data.tileBytes >= 61440U) {
                StreamRuns(x, y, data);
                return;
            }
        }
#endif
        ConfusionTransposeD<schMode, CTDCompact> op;''')

    # All cold/heavy functions marked static __aicore__ __attribute__((noinline))!
    for name in ['GridTranspose', 'ByteGrid', 'HalfGrid', 'DispatchStrided', 'ByteGather',
                 'RawSeedGeneral', 'RawRows', 'RawFlat', 'RawByteGather', 'BatchGather',
                 'RunCompactFallback', 'RunBatchFallback']:
        old = '__aicore__ inline void ' + name + '('
        if old in k:
            k = k.replace(old, 'static __aicore__ __attribute__((noinline)) void ' + name + '(')

    if with_band:
        k = sub1(k, 'template<class Plan>\nstatic __aicore__ __attribute__((noinline)) void GridTranspose',
                 CLIP_BAND + '\ntemplate<class Plan>\nstatic __aicore__ __attribute__((noinline)) void GridTranspose')
        k = sub1(k, 'const Plan& p, const Grid& g)', 'const Plan& p, const Grid& g, bool shifted = false)')
        k = sub1(k, '    if (id >= g.jobs) return;', '''    if (id >= p.blockCount || (!shifted && id >= g.jobs)) return;
    const uint32_t total = static_cast<uint32_t>(p.totalBytes);
    const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);
    const uint64_t lines = (uint64_t(total) + bias + 511ULL) >> 9;
    const uint64_t rawLo = ((lines * uint64_t(id)) / p.blockCount) << 9;
    const uint64_t rawHi = ((lines * uint64_t(id + 1U)) / p.blockCount) << 9;
    const uint32_t lo = (shifted && id && rawLo > bias)
                      ? static_cast<uint32_t>((rawLo - bias < uint64_t(total)) ? (rawLo - bias) : uint64_t(total))
                      : 0U;
    const uint32_t hi = (shifted && id + 1U < p.blockCount)
                      ? ((rawHi > bias) ? static_cast<uint32_t>((rawHi - bias < uint64_t(total)) ? (rawHi - bias) : uint64_t(total)) : 0U)
                      : total;
    if (lo >= hi) return;''')
        k = sub1(k, '    for (uint64_t j = id; j < g.jobs; j += p.blockCount) {', '''    const uint32_t firstRow = lo / g.step, lastRow = (hi - 1U) / g.step;
    const uint32_t firstPlane = (firstRow / g.rows) * g.planes + (firstRow % g.rows) / g.width;
    const uint32_t lastPlane = (lastRow / g.rows) * g.planes + (lastRow % g.rows) / g.width;
    const uint64_t stop = shifted ? (uint64_t(lastPlane + 1U) * groupsBelow) : g.jobs;
    for (uint64_t j = shifted ? (uint64_t(firstPlane) * groupsBelow) : id; j < stop; j += shifted ? 1U : p.blockCount) {''')
        k = sub1(k, 'const uint32_t dstAt = base + part * block;', '''const uint32_t dstAt = base + part * block;
            if (shifted && (dstAt >= hi || dstAt + (active - 1U) * g.step + block <= lo)) continue;''')
        k = sub1(k, '            DataCopyPad(dst[dstAt], b, write);', '''            if (shifted) ClipBand(dst, b, dstAt, block, g.step, active, lo, hi);
            else DataCopyPad(dst[dstAt], b, write);''')
        # STRICT 32B-UB-ALIGNMENT PROOF: block = pack*span*runBytes MUST be multiple of 32B, step multiple of 512B, bias multiple of 32B!
        k = sub1(k, '        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {', '''        const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);
        const uint64_t blkBytes = uint64_t(data.grid.pack) * uint64_t(data.grid.span) * uint64_t(data.plan.runBytes);
        const bool band = data.plan.blockCount > 1U && data.plan.totalBytes <= 0x7FFFFFFFU &&
            data.plan.totalBytes / 512U >= data.plan.blockCount && data.grid.step >= 512U &&
            data.grid.step <= 65535U && !(data.grid.step & 511U) && blkBytes >= 32ULL && !(blkBytes & 31ULL) &&
            !(data.grid.step % blkBytes) && data.grid.inner == data.grid.span && data.plan.runBytes <= 4U &&
            data.grid.width && data.grid.rows && data.grid.span &&
            (data.plan.totalBytes % (uint64_t(data.grid.rows) * data.grid.step) == 0ULL);
        if (band && bias && !(bias & 31U)) {
            GridTranspose(x, y, data.plan, data.grid, true);
        } else if (data.plan.blockCount > 1 && bias) {''')

    # Verify static noinline rule
    for line in k.splitlines():
        if '__attribute__((noinline))' in line:
            assert line.strip().startswith('static __aicore__'), f'Bad free noinline: {line}'

    for n, x in zip((K, T, U, L), (k, t, u, l)):
        f[n] = x.encode('utf-8')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in sorted(f.items()):
            assert b'\r' not in data, f'CR in {n}'
            z.writestr(zipfile.ZipInfo(n), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    out_zip.write_bytes(buf.getvalue())

    out_dir = D / tag
    with zipfile.ZipFile(out_zip) as z:
        assert z.testzip() is None and len(z.namelist()) == 38
        assert sum(z.read(n).count(b'REGISTER_TILING_DEFAULT(') for n in z.namelist()) == 1
        z.extractall(out_dir)

    print(f'BUILT: {out_zip.name} ({out_zip.stat().st_size} B) sha256={hashlib.sha256(out_zip.read_bytes()).hexdigest()}')
    chk = ROOT / '2323' / '历史压缩包' / 'validation_v722_gemini' / 'check_bisheng_cce.py'
    subprocess.run([sys.executable, '-X', 'utf8', str(chk), str(out_dir / 'code')], check=True)

if __name__ == '__main__':
    build_variant(False, D / '2323_G1A_CLEAN_NOINLINE_STREAM_EXTGRID_CLEAN38.zip', 'G1A')
    build_variant(True,  D / '2323_G1B_CLEAN_SAFE_OFF32_BAND_CLEAN38.zip', 'G1B')
