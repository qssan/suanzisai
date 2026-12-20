#include "confusion_transpose_d.h"

namespace NsConfusionTransposeD {
__aicore__ inline uint32_t WordBytes(uint32_t run)
{
    return IsByteRun(run) ? 1 : PackedWord(run);
}

using Grid = CTDGridMeta;

__aicore__ inline uint32_t Budget(const ConfusionTransposeDTilingData& p)
{
    return p.tileBytes;
}

// Used only by CTD_STRIDED (axisCount > 4, <= 4GB). Compact shapes solve Grid on Host.
__aicore__ inline bool SelectGrid(const ConfusionTransposeDTilingData& p, GM_ADDR y, Grid& g)
{
    const uint64_t totalBytes = p.totalBytes;
    if (p.axisCount < 2 || totalBytes < 16384 || totalBytes > UINT32_MAX) return false;
    if (!p.runBytes || p.runBytes >= 32 || (p.runBytes > 1 && p.runBytes % 2)) return false;
    if (p.blockCount > 1 && reinterpret_cast<uint64_t>(y) % 512) return false;
    const uint32_t last = p.axisCount - 1, run = static_cast<uint32_t>(p.runBytes);
    uint32_t fast = 0;
    while (fast < last && p.srcStride[fast] != run) ++fast;
    if (fast == last) return false;
    const uint32_t rows = static_cast<uint32_t>(p.extent[fast]);
    const uint32_t inner = static_cast<uint32_t>(p.extent[last]);
    const uint32_t total = static_cast<uint32_t>(p.totalBytes);
    const uint32_t word = WordBytes(run), lanes = run / word;
    const uint32_t budget = Budget(p);
    uint32_t step = run;
    for (uint32_t i = fast + 1; i <= last; ++i) step *= static_cast<uint32_t>(p.extent[i]);
    const uint32_t align = p.blockCount == 1 ? 32 : 512;
    const uint32_t lineUnit = 32 / (run & (0U - run));
    uint64_t best = UINT64_MAX;
    for (uint32_t span = 8; span <= 512; span *= 2) {
        const uint32_t block = span * run;
        if (block % 32 || step % block || (IsByteRun(run) && span % 32)) continue;
        const uint32_t perLine = align / static_cast<uint32_t>(Minimum(align, block & (0U - block)));
        const bool wholeRow = block == step && ((rows * step) & (align - 1)) == 0;
        const uint32_t pack = wholeRow ? 1 : perLine;
        if (step % (pack * block)) continue;
        const uint32_t n2 = static_cast<uint32_t>(Minimum(span, inner));
        if (span % n2 || inner % n2) continue;
        const uint32_t n1 = span / n2;
        if (n1 > 1 && (fast + 1 == last || p.extent[last - 1] % n1)) continue;
        const uint32_t groups = total / rows / (block * pack);
        if (!groups) continue;
        const uint32_t need = (p.blockCount - 1) / groups + 1;
        uint32_t width = static_cast<uint32_t>(Minimum(rows, 128));
        const uint32_t maxTableRows = 8192 / (span * lanes);
        const uint32_t tableBytes = IsByteRun(run) ? 0 : span * lanes * 4;
        const uint32_t full = budget / (2 * block + tableBytes);
        if (IsByteRun(run) || full <= maxTableRows) {
            width = static_cast<uint32_t>(Minimum(width, full));
        } else {
            width = static_cast<uint32_t>(Minimum(width, (budget - maxTableRows * tableBytes) / (2 * block)));
        }
        const uint32_t ownerUnit = wholeRow ? perLine : 1;
        const uint32_t unit = ownerUnit > lineUnit ? ownerUnit : lineUnit;
        if (need > 1) {
            const uint32_t target = (rows - 1) / need + 1;
            width = static_cast<uint32_t>(Minimum(width, ((target + unit - 1) / unit) * unit));
        }
        width -= width % unit;
        if (!width || p.srcStride[last] < width * run ||
            (n1 > 1 && p.srcStride[last - 1] < width * run)) continue;
        const uint32_t planes = (rows - 1) / width + 1;
        const uint32_t jobs = groups * planes;
        const uint32_t waves = (jobs - 1) / p.blockCount + 1;
        const uint32_t area = width * span;
        const uint32_t tableRows = static_cast<uint32_t>(Minimum(width, maxTableRows));
        const uint32_t depth = waves > 1 && 4 * area * run + tableRows * tableBytes <= budget ? 2 : 1;
        const uint64_t score = uint64_t(waves) * pack *
            (96 * (1 + Minimum(n1, n2)) + span / 2 + width / 4 + area * run / 128 + 12 * (width / tableRows)) *
            (depth == 1 && waves > 1 ? 5 : 4);
        if (score < best) {
            best = score;
            g = {span, width, rows, n2, planes, jobs, step, depth, tableRows, pack};
        }
    }
    return best != UINT64_MAX;
}

__aicore__ inline void RepeatOffsets(LocalTensor<int32_t> index, uint32_t unit,
                                     uint32_t count, uint32_t delta)
{
    for (uint32_t n = 1; n < count; n *= 2) {
        const uint32_t more = static_cast<uint32_t>(Minimum(n, count - n));
        Adds(index[n * unit], index, static_cast<int32_t>(n * delta), static_cast<int32_t>(more * unit));
        PipeBarrier<PIPE_V>();
    }
}

// Every table entry is a byte offset in the UB input tile, including a lane within a feature.
__aicore__ inline void MakeOffsets(TPipe& pipe, LocalTensor<int32_t> index, uint32_t span, uint32_t width,
                                   uint32_t run, uint32_t pitch, uint32_t groups)
{
    const uint32_t word = WordBytes(run), lanes = run / word;
    uint32_t seed = lanes;
    while (seed % 8) seed *= 2;
    for (uint32_t i = 0; i < seed; ++i)
        index.SetValue(i, static_cast<int32_t>((i / lanes) * pitch + (i % lanes) * word));
    const auto event = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    const uint32_t entries = span * lanes;
    RepeatOffsets(index, seed, entries / seed, (seed / lanes) * pitch);
    RepeatOffsets(index, entries, width, run);
    RepeatOffsets(index, width * entries, groups, width * span * run);
}

__aicore__ inline void Reorder(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                               LocalTensor<uint32_t> index, uint32_t run, uint32_t bytes, uint32_t base = 0)
{
    const uint32_t word = PackedWord(run), count = bytes / word;
    for (uint32_t at = 0; at < count; at += 8192) {
        const uint32_t n = static_cast<uint32_t>(Minimum(8192, count - at));
        if (word == 4)
            Gather(dst[at * word].ReinterpretCast<uint32_t>(), src.ReinterpretCast<uint32_t>(), index[at], base, n);
        else
            Gather(dst[at * word].ReinterpretCast<uint16_t>(), src.ReinterpretCast<uint16_t>(), index[at], base, n);
        PipeBarrier<PIPE_V>();
    }
}

// A byte transpose uses four 16-by-16 quadrants per 32-by-32 block on the A2.
static __aicore__ __attribute__((noinline)) void ByteGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    const uint64_t a = (uint64_t)src.GetPhyAddr(), b = (uint64_t)dst.GetPhyAddr();
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 32);
    prm.srcRepStride = span > 32 ? pitch : 0;
    prm.dstRepStride = span > 32 ? 1 : 0;
    for (uint32_t c = 0; c < active; c += 32) {
        for (uint32_t h = 0; h < 2; ++h) {
            prm.dstHighHalf = h != 0;
            for (uint32_t i = 0; i < 16; ++i) from[i] = a + (16 * h + i) * pitch + c;
            for (uint32_t v = 0; v < 2; ++v) {
                prm.srcHighHalf = v != 0;
                for (uint32_t i = 0; i < 16; ++i) to[i] = b + (c + 16 * v + i) * span;
                TransDataTo5HD<uint8_t>(to, from, prm);
            }
            PipeBarrier<PIPE_V>();
        }
    }
}

static __aicore__ __attribute__((noinline)) void HalfGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    const uint64_t a = (uint64_t)src.GetPhyAddr(), b = (uint64_t)dst.GetPhyAddr();
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.dstHighHalf = false;
    prm.srcHighHalf = false;
    prm.repeatTimes = static_cast<uint8_t>(span / 16U);
    prm.srcRepStride = span > 16U ? (pitch / 2U) : 0U;
    prm.dstRepStride = span > 16U ? 1U : 0U;
    for (uint32_t c = 0U; c < active; c += 16U) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            from[i] = a + i * pitch + c * 2U;
            to[i] = b + (c + i) * span * 2U;
        }
        TransDataTo5HD<uint16_t>(to, from, prm);
        PipeBarrier<PIPE_V>();
    }
}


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

template<class Plan>
static __aicore__ __attribute__((noinline)) void GridTranspose(GM_ADDR x, GM_ADDR y, const Plan& p, const Grid& g, bool shifted = false)
{
    const uint32_t run = static_cast<uint32_t>(p.runBytes), word = WordBytes(run);
    const uint32_t pitch = g.width * run, block = g.span * run, size = g.width * block;
    // Only full 16-bit matrix tiles. Other plans keep the original Gather and LUT.
    const bool useHalf5HD = kPayloadBytes == 2U && run == 2U && (p.axisCount >= 2U && p.axisCount <= 4U) &&
        g.span >= 16U && g.span <= 512U && !(g.span % 16U) && g.inner == g.span &&
        g.width >= 16U && g.width <= 128U && !(g.width % 16U) && !(g.rows % g.width) &&
        g.depth >= 1U && g.depth <= 2U && 2ULL * g.depth * size <= 172ULL * 1024ULL &&
        p.srcStride[p.axisCount - 2U] == 2U && p.srcStride[p.axisCount - 1U] == 2ULL * g.rows &&
        p.srcStride[p.axisCount - 1U] <= 65535U &&
        (p.axisCount == 2U ||
         (p.axisCount == 4U && p.extent[2] == g.rows && 2ULL*p.extent[3] == g.step &&
          ((p.srcStride[1] == uint64_t(g.rows)*g.step && p.srcStride[0] == p.extent[1]*uint64_t(p.srcStride[1])) ||
           (p.srcStride[0] == uint64_t(g.rows)*g.step && p.srcStride[1] == p.extent[0]*uint64_t(p.srcStride[0])))) ||
         (p.axisCount == 3U && p.srcStride[0] == uint64_t(g.rows) * g.step &&
         p.extent[1] == g.rows && 2ULL * p.extent[2] == g.step)) &&
        g.step >= block && g.step <= 65535U && !(reinterpret_cast<uint64_t>(y) & 511ULL) &&
        !(reinterpret_cast<uint64_t>(x) & 31ULL);
    const uint32_t id = GetBlockIdx();
    if (id >= p.blockCount || (!shifted && id >= g.jobs)) return;
    const uint32_t total = static_cast<uint32_t>(p.totalBytes);
    const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);
    const uint64_t lines = (uint64_t(total) + bias + 511ULL) >> 9;
    const uint32_t lo = shifted && id ? static_cast<uint32_t>((lines*id/p.blockCount)*512ULL-bias) : 0U;
    const uint32_t hi = shifted && id+1U<p.blockCount ? static_cast<uint32_t>((lines*(id+1U)/p.blockCount)*512ULL-bias) : total;
    if (lo>=hi) return;
    const uint32_t groupsBelow = g.step / (block * g.pack);
    const uint32_t last = p.axisCount - 1;
    const uint32_t n1 = g.span / g.inner, s2 = static_cast<uint32_t>(p.srcStride[last]);
    const uint32_t s1 = n1 > 1 ? static_cast<uint32_t>(p.srcStride[last - 1]) : 0;
    const bool sweepLast = n1 <= g.inner;
    const uint32_t calls = sweepLast ? n1 : g.inner, blocks = sweepLast ? g.inner : n1;
    const uint32_t gmStep = sweepLast ? s2 : s1, gmNext = sweepLast ? s1 : s2;
    const uint32_t ubStep = sweepLast ? pitch : g.inner * pitch;
    const uint32_t ubNext = sweepLast ? g.inner * pitch : pitch;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<TPosition::VECCALC> lut;
    pipe.InitBuffer(in, g.depth, size);
    pipe.InitBuffer(out, g.depth, size);
    if (!IsByteRun(run) && !useHalf5HD) {
        pipe.InitBuffer(lut, g.tableRows * block / word * 4);
        MakeOffsets(pipe, lut.Get<int32_t>(), g.span, g.tableRows, run, pitch, 1);
    }
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, p.totalBytes);
    dst.SetGlobalBuffer(y, p.totalBytes);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const uint32_t firstRow = lo / g.step, lastRow = (hi-1U) / g.step;
    const uint32_t firstPlane = firstRow/g.rows*g.planes + (firstRow%g.rows)/g.width;
    const uint32_t lastPlane = lastRow/g.rows*g.planes + (lastRow%g.rows)/g.width;
    const uint64_t stop = shifted ? uint64_t(lastPlane+1U)*groupsBelow : g.jobs;
    for (uint64_t j = shifted ? uint64_t(firstPlane)*groupsBelow : id; j < stop; j += shifted ? 1U : p.blockCount) {
        const uint32_t job = static_cast<uint32_t>(j), above = job / groupsBelow;
        const uint32_t r = (above % g.planes) * g.width;
        const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));
        const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;
        for (uint32_t part = 0; part < g.pack; ++part) {
            const uint32_t dstAt = base + part * block;
            if (shifted && (dstAt >= hi || dstAt + (active-1U)*g.step + block <= lo)) continue;
            uint32_t linear = dstAt / run, srcAt = 0;
            for (uint32_t i = p.axisCount; i && linear; --i) {
                const uint32_t dim = static_cast<uint32_t>(p.extent[i - 1]);
                srcAt += (linear % dim) * static_cast<uint32_t>(p.srcStride[i - 1]);
                linear /= dim;
            }
            const uint32_t line = active * run;
            const DataCopyExtParams read{static_cast<uint16_t>(blocks), line, blocks == 1 ? 0U : gmStep - line,
                                         (ubStep - Align32(line)) / 32, 0};
            auto a = in.AllocTensor<uint8_t>();
            for (uint32_t k = 0; k < calls; ++k) DataCopyPad(a[k * ubNext], src[srcAt + k * gmNext], read, pad);
            in.EnQue(a);
            a = in.DeQue<uint8_t>();
            auto b = out.AllocTensor<uint8_t>();
            if (IsByteRun(run)) {
                ByteGrid(b, a, g.span, pitch, active);
            } else if (useHalf5HD) {
                HalfGrid(b, a, g.span, pitch, active);
            } else {
                for (uint32_t q = 0; q < active; q += g.tableRows) {
                    const uint32_t n = static_cast<uint32_t>(Minimum(g.tableRows, active - q));
                    Reorder(b[q * block], a, lut.Get<uint32_t>(), run, n * block, q * run);
                }
            }
            out.EnQue(b);
            in.FreeTensor(a);
            b = out.DeQue<uint8_t>();
            const bool dense = g.step == block;
            const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1U : active),
                                          dense ? active * block : block, 0, g.step - block, 0};
            if (shifted) ClipBand(dst,b,dstAt,block,g.step,active,lo,hi);
            else DataCopyPad(dst[dstAt], b, write);
            out.FreeTensor(b);
        }
    }
}

__aicore__ inline uint32_t SmallGatherAlignedRows(uint32_t run, uint32_t rows)
{
    if (rows % 8 == 0) return rows;
    const uint32_t align = (kPayloadBytes >= 4 || run % 4 == 0) ? 8U : 16U;
    return (rows + align - 1U) / align * align;
}

__aicore__ inline void SmallGather(GM_ADDR x, GM_ADDR y, const CTDSmall& t, uint32_t rows, uint32_t cols, uint32_t height)
{
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<TPosition::VECCALC> lut;
    const uint32_t word = WordBytes(t.run), outBytes = height * cols * t.groups * t.run;
    pipe.InitBuffer(in, 1, Align32(t.total));
    pipe.InitBuffer(out, 1, Align32(outBytes));
    pipe.InitBuffer(lut, Align32(outBytes / word * 4));
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, t.total);
    dst.SetGlobalBuffer(y, t.total);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const DataCopyExtParams one{1, t.total, 0, 0, 0};
    auto a = in.AllocTensor<uint8_t>();
    DataCopyPad(a, src, one, pad);
    in.EnQue(a);
    auto index = lut.Get<int32_t>();
    if (height == rows) {
        MakeOffsets(pipe, index, rows, cols, t.run, cols * t.run, t.groups);
    } else {
        const uint32_t lanes = t.run / word, entries = height * lanes;
        for (uint32_t i = 0; i < entries; ++i) {
            const uint32_t r = i / lanes;
            index.SetValue(i, static_cast<int32_t>((r < rows ? r : 0) * cols * t.run + (i % lanes) * word));
        }
        const auto event = pipe.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        RepeatOffsets(index, entries, cols, t.run);
        RepeatOffsets(index, entries * cols, t.groups, rows * cols * t.run);
    }
    a = in.DeQue<uint8_t>();
    auto b = out.AllocTensor<uint8_t>();
    Reorder(b, a, lut.Get<uint32_t>(), t.run, outBytes);
    out.EnQue(b);
    in.FreeTensor(a);
    b = out.DeQue<uint8_t>();
    if (height == rows) {
        DataCopyPad(dst, b, one);
    } else {
        const DataCopyExtParams write{static_cast<uint16_t>(t.groups * cols), rows * t.run,
                                      (height * t.run - Align32(rows * t.run)) / 32, 0, 0};
        DataCopyPad(dst, b, write);
    }
    out.FreeTensor(b);
}

// Sweep the batch axis with a single DMA for each matrix position.
__aicore__ inline void SmallBatches(GM_ADDR x, GM_ADDR y, const CTDSmall& t)
{
    const uint32_t cells = uint32_t(t.lines) * t.blocks, pitch = Align32(t.run);
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, t.total);
    dst.SetGlobalBuffer(y, t.total);
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, t.tile);
    auto a = q.AllocTensor<uint8_t>();
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const DataCopyExtParams read{t.groups, t.run, (cells - 1) * t.run, (cells - 1) * (pitch / 32), 0};
    for (uint32_t i = 0; i < t.lines; ++i) {
        for (uint32_t j = 0; j < t.blocks; ++j) {
            DataCopyPad(a[i * t.ubLine + j * (pitch + 32U * t.ubStride)],
                        src[i * t.srcLine + j * (t.run + t.srcGap)], read, pad);
        }
    }
    q.EnQue(a);
    a = q.DeQue<uint8_t>();
    const bool dense = pitch == t.run;
    const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1U : cells * t.groups),
                                  dense ? t.total : t.run, 0, 0, 0};
    DataCopyPad(dst, a, write);
    q.FreeTensor(a);
}

static __aicore__ __attribute__((noinline)) void RunCompactFallback(GM_ADDR x, GM_ADDR y, const CTDCompact& p)
{
    ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
    op.Init(x, y, &p);
    op.Process();
}

static __aicore__ __attribute__((noinline)) void DispatchStrided(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData& p)
{
    Grid grid{};
    if (SelectGrid(p, y, grid)) {
        GridTranspose(x, y, p, grid);
    } else {
        ConfusionTransposeD<CTD_STRIDED, ConfusionTransposeDTilingData> op;
        op.Init(x, y, &p);
        op.Process();
    }
}

__aicore__ inline void FlatRowOffsets(TPipe& pipe, LocalTensor<int32_t> index,
                                      uint32_t run, uint32_t rows, uint32_t stride, uint32_t wordOverride = 0)
{
    const uint32_t word = wordOverride ? wordOverride : WordBytes(run), lanes = run / word;
    const uint32_t valid = rows * lanes, padded = Align32(rows * run) / word;
    uint32_t seed = lanes;
    while (seed % 8) seed *= 2;
    const uint32_t groups = valid / seed;
    const uint32_t initial = groups > 1 ? seed : valid;
    for (uint32_t i = 0; i < initial; ++i) {
        index.SetValue(i, static_cast<int32_t>((i / lanes) * stride + (i % lanes) * word));
    }
    if (groups > 1) {
        for (uint32_t i = groups * seed; i < valid; ++i) {
            index.SetValue(i, static_cast<int32_t>((i / lanes) * stride + (i % lanes) * word));
        }
    }
    for (uint32_t i = valid; i < padded; ++i) index.SetValue(i, 0);
    const auto event = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    if (groups > 1) RepeatOffsets(index, seed, groups, (seed / lanes) * stride);
}

__aicore__ inline void FlatRowGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total=p.totalBytes, run=p.runBytes, word=(kPayloadBytes >= 4 ? 4U : p.wordBytes);
    const uint32_t last=p.rank-1, row=p.extent[last]*run, pitch=Align32(row), count=total/row;
    const uint32_t outBytes=count*pitch;
    TPipe pipe; TQue<QuePosition::VECIN,1> input; TQue<QuePosition::VECOUT,1> output;
    TBuf<TPosition::VECCALC> table;
    pipe.InitBuffer(input,1,Align32(total));pipe.InitBuffer(output,1,outBytes);pipe.InitBuffer(table,outBytes/word*4);
    GlobalTensor<uint8_t> src,dst;src.SetGlobalBuffer(x,total);dst.SetGlobalBuffer(y,total);
    auto a=input.AllocTensor<uint8_t>();DataCopyPad(a,src,DataCopyExtParams{1,total,0,0,0},DataCopyPadExtParams<uint8_t>{false,0,0,0});input.EnQue(a);
    auto index=table.Get<int32_t>();FlatRowOffsets(pipe,index,run,p.extent[last],p.srcStride[last],word);
    uint32_t entries=pitch/word;
    for(uint32_t d=last;d>0;--d){RepeatOffsets(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    a=input.DeQue<uint8_t>();auto b=output.AllocTensor<uint8_t>();Reorder(b,a,table.Get<uint32_t>(),word,outBytes);output.EnQue(b);input.FreeTensor(a);b=output.DeQue<uint8_t>();
    DataCopyPad(dst,b,DataCopyExtParams{static_cast<uint16_t>(row==pitch?1:count),row==pitch?total:row,0,0,0});output.FreeTensor(b);
}

__aicore__ inline void FlatSeedGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,word=(kPayloadBytes >= 4 ? 4U : p.wordBytes),lanes=p.runBytes/word;
    TPipe pipe; TQue<QuePosition::VECIN,1> input; TQue<QuePosition::VECOUT,1> output;
    TBuf<TPosition::VECCALC> table;
    pipe.InitBuffer(input,1,Align32(total));pipe.InitBuffer(output,1,Align32(total));pipe.InitBuffer(table,Align32(total/word*4));
    GlobalTensor<uint8_t> src,dst;src.SetGlobalBuffer(x,total);dst.SetGlobalBuffer(y,total);
    auto a=input.AllocTensor<uint8_t>();DataCopyPad(a,src,DataCopyExtParams{1,total,0,0,0},DataCopyPadExtParams<uint8_t>{false,0,0,0});input.EnQue(a);
    auto index=table.Get<int32_t>();
    for(uint32_t i=0;i<p.seedWords;++i){
        uint32_t linear=i/lanes,offset=i%lanes*word;
        for(uint32_t d=p.rank;d&&linear;--d){offset+=(linear%p.extent[d-1])*p.srcStride[d-1];linear/=p.extent[d-1];}
        index.SetValue(i,static_cast<int32_t>(offset));
    }
    const auto event=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(event);WaitFlag<HardEvent::S_V>(event);
    uint32_t entries=p.seedWords;
    if(p.seedAxis<p.rank){const uint32_t n=p.extent[p.seedAxis]/p.seedGroup;RepeatOffsets(index,entries,n,p.seedGroup*p.srcStride[p.seedAxis]);entries*=n;}
    for(uint32_t d=p.seedAxis;d>0;--d){RepeatOffsets(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    a=input.DeQue<uint8_t>();auto b=output.AllocTensor<uint8_t>();Reorder(b,a,table.Get<uint32_t>(),word,total);output.EnQue(b);input.FreeTensor(a);b=output.DeQue<uint8_t>();DataCopyPad(dst,b,DataCopyExtParams{1,total,0,0,0});output.FreeTensor(b);
}

// i+0.5 stays exactly representable for i<65536. With rounded FP32
// reciprocal and multiplication, the error is less than 1/32 of the
// distance to an integer boundary; floor((i+0.5)/d) therefore equals i/d.
__aicore__ inline void FlatGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx() != 0) return;
    const uint32_t total = p.totalBytes, word = kPayloadBytes >= 4 ? 4U : p.wordBytes, words = total / word;
    const uint32_t scratchWords = static_cast<uint32_t>(Minimum(words, 1024));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> table, position, quotient, integer;
    pipe.InitBuffer(input, 1, Align32(total));
    pipe.InitBuffer(output, 1, Align32(p.tileWords * word));
    pipe.InitBuffer(table, Align32(p.tileWords * 4));
    pipe.InitBuffer(position, Align32(scratchWords * 4));
    pipe.InitBuffer(quotient, Align32(scratchWords * 4));
    pipe.InitBuffer(integer, Align32(scratchWords * 4));
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, total); dst.SetGlobalBuffer(y, total);
    auto a = input.AllocTensor<uint8_t>();
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad(a, src, DataCopyExtParams{1, total, 0, 0, 0}, pad);
    input.EnQue(a);
    auto index = table.Get<int32_t>();
    auto pos = position.Get<float>(), q = quotient.Get<float>();
    auto iq = integer.Get<int32_t>();
    for (uint32_t first = 0; first < words; first += p.tileWords) {
        const uint32_t active = static_cast<uint32_t>(Minimum(p.tileWords, words - first));
        for (uint32_t start = 0; start < active; start += scratchWords) {
            const uint32_t n = static_cast<uint32_t>(Minimum(scratchWords, active - start));
            CreateVecIndex(index[start], static_cast<int32_t>(first + start), n);
            CreateVecIndex(pos, static_cast<float>(static_cast<int32_t>(first + start)) + 0.5f, n);
            PipeBarrier<PIPE_V>();
            Muls(index[start], index[start], static_cast<int32_t>(word), n);
            PipeBarrier<PIPE_V>();
            for (uint32_t d = 0; d < p.axisCount; ++d) {
                Muls(q, pos, p.inverse[d], n); PipeBarrier<PIPE_V>();
                Cast(iq, q, RoundMode::CAST_FLOOR, n); PipeBarrier<PIPE_V>();
                Muls(iq, iq, p.coefficient[d], n); PipeBarrier<PIPE_V>();
                Add(index[start], index[start], iq, n); PipeBarrier<PIPE_V>();
            }
        }
        if (first == 0) a = input.DeQue<uint8_t>();
        auto b = output.AllocTensor<uint8_t>();
        // Bound every native Gather to 128 repeats, including 16-bit storage.
        for (uint32_t at = 0; at < active; at += 8192) {
            const uint32_t n = static_cast<uint32_t>(Minimum(8192, active - at));
            Reorder(b[at * word], a, table.Get<uint32_t>()[at], word, n * word);
            PipeBarrier<PIPE_V>();
        }
        output.EnQue(b); b = output.DeQue<uint8_t>();
        DataCopyPad(dst[first * word], b, DataCopyExtParams{1, active * word, 0, 0, 0});
        output.FreeTensor(b);
    }
    input.FreeTensor(a);
}
// uint8 payload -> exact half integers -> 16-bit Gather -> original bytes.
// This specialization never performs floating-point arithmetic on payloads.
static __aicore__ __attribute__((noinline)) void ByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total = p.totalBytes;
    const uint32_t scratchWords = static_cast<uint32_t>(Minimum(total, 1024));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> widened, gathered, table, position, quotient, integer;
    pipe.InitBuffer(input, 1, Align32(total));
    pipe.InitBuffer(output, 1, Align32(total));
    pipe.InitBuffer(widened, Align32(total * 2));
    pipe.InitBuffer(gathered, Align32(total * 2));
    pipe.InitBuffer(table, Align32(total * 4));
    if (p.kind != 2) {
        pipe.InitBuffer(position, Align32(scratchWords * 4));
        pipe.InitBuffer(quotient, Align32(scratchWords * 4));
        pipe.InitBuffer(integer, Align32(scratchWords * 4));
    }
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, total); dst.SetGlobalBuffer(y, total);
    auto a = input.AllocTensor<uint8_t>();
    DataCopyPad(a, src, DataCopyExtParams{1, total, 0, 0, 0},
                DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    input.EnQue(a);
    // Build LUT while input MTE2 DMA is in flight; dequeue and widen right before Reorder.
    auto index = table.Get<int32_t>();
    if (p.kind == 2) {
        if (p.seedWords == p.runBytes) {
            for (uint32_t i = 0; i < p.seedWords; ++i) index.SetValue(i, static_cast<int32_t>(2 * i));
        } else {
            const uint32_t runs = p.seedWords / p.runBytes;
            uint8_t coord[16]{};
            uint32_t off = 0, at = 0;
            for (uint32_t r = 0; r < runs; ++r) {
                for (uint32_t l = 0; l < p.runBytes; ++l) index.SetValue(at++, static_cast<int32_t>(2 * (off + l)));
                if (r + 1 < runs) {
                    for (uint32_t d = p.rank; d-- > 0;) {
                        if (++coord[d] < p.extent[d]) { off += p.srcStride[d]; break; }
                        off -= (p.extent[d] - 1U) * p.srcStride[d];
                        coord[d] = 0;
                    }
                }
            }
        }
        const auto event = pipe.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event); WaitFlag<HardEvent::S_V>(event);
        uint32_t entries = p.seedWords;
        if (p.seedAxis < p.rank) {
            const uint32_t n = p.extent[p.seedAxis] / p.seedGroup;
            RepeatOffsets(index, entries, n, 2 * p.seedGroup * p.srcStride[p.seedAxis]);
            entries *= n;
        }
        for (uint32_t d = p.seedAxis; d > 0; --d) {
            RepeatOffsets(index, entries, p.extent[d - 1], 2 * p.srcStride[d - 1]);
            entries *= p.extent[d - 1];
        }
    } else {
        auto pos = position.Get<float>(), q = quotient.Get<float>();
        auto iq = integer.Get<int32_t>();
        const bool foldFirst = p.axisCount > 0 && p.inverse[0] == 1.0f;
        const int32_t step = foldFirst ? (2 + p.coefficient[0]) : 2;
        const uint32_t startAxis = foldFirst ? 1U : 0U;
        for (uint32_t start = 0; start < total; start += scratchWords) {
            const uint32_t n = static_cast<uint32_t>(Minimum(scratchWords, total - start));
            if (start == 0) {
                CreateVecIndex(index[0], static_cast<int32_t>(0), n);
                CreateVecIndex(pos, 0.5f, n);
                PipeBarrier<PIPE_V>();
            } else {
                Adds(pos, pos, static_cast<float>(static_cast<int32_t>(scratchWords)), n);
                PipeBarrier<PIPE_V>();
                Cast(index[start], pos, RoundMode::CAST_FLOOR, n);
                PipeBarrier<PIPE_V>();
            }
            Muls(index[start], index[start], step, n); PipeBarrier<PIPE_V>();
            for (uint32_t d = startAxis; d < p.axisCount; ++d) {
                Muls(q, pos, p.inverse[d], n); PipeBarrier<PIPE_V>();
                Cast(iq, q, RoundMode::CAST_FLOOR, n); PipeBarrier<PIPE_V>();
                Muls(iq, iq, p.coefficient[d], n); PipeBarrier<PIPE_V>();
                Add(index[start], index[start], iq, n); PipeBarrier<PIPE_V>();
            }
        }
    }
    a = input.DeQue<uint8_t>();
    auto wide = widened.Get<half>();
    Cast(wide, a, RoundMode::CAST_NONE, total);
    PipeBarrier<PIPE_V>();
    Reorder(gathered.Get<uint8_t>(), widened.Get<uint8_t>(), table.Get<uint32_t>(), 2, total * 2);
    PipeBarrier<PIPE_V>();
    auto b = output.AllocTensor<uint8_t>();
    Cast(b, gathered.Get<half>(), RoundMode::CAST_NONE, total);
    output.EnQue(b); b = output.DeQue<uint8_t>();
    DataCopyPad(dst, b, DataCopyExtParams{1, total, 0, 0, 0});
    output.FreeTensor(b); input.FreeTensor(a);
}
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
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

#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
// Whole-kernel ownership: no TPipe allocations coexist with these fixed UB spans.
__aicore__ inline void RawRead(__ubuf__ uint8_t* dst, GM_ADDR src, uint32_t n)
{
    copy_gm_to_ubuf_align_b8(dst, (__gm__ uint8_t*)src, 0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
__aicore__ inline void RawWrite(GM_ADDR dst, __ubuf__ uint8_t* src,
                                uint32_t blocks, uint32_t bytes, uint32_t gap = 0)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)dst, src, 0, blocks, bytes, 0, 0, gap, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
template<class T>
__aicore__ inline void RawReorder(__ubuf__ uint8_t* out, __ubuf__ uint8_t* in,
                                  __ubuf__ int32_t* index, uint32_t bytes, uint32_t inputBytes)
{
    for (uint32_t at = 0; at < bytes / sizeof(T); at += 8192) {
        const uint32_t n = static_cast<uint32_t>(Minimum(8192, bytes / sizeof(T) - at));
        const uint32_t lanes = 256 / sizeof(T), repeats = n / lanes, tail = n % lanes;
        if (repeats) GatherImpl<T>((__ubuf__ T*)out + at, (__ubuf__ T*)in,
            (__ubuf__ uint32_t*)index + at, inputBytes, 0, uint64_t(lanes), uint8_t(repeats), uint16_t(8));
        if (tail) GatherImpl<T>((__ubuf__ T*)out + at + n - tail, (__ubuf__ T*)in,
            (__ubuf__ uint32_t*)index + at + n - tail, inputBytes, 0, uint64_t(tail), uint8_t(1), uint16_t(8));
    }
    pipe_barrier(PIPE_V);
}
__aicore__ inline void RawReorderWord(__ubuf__ uint8_t* out, __ubuf__ uint8_t* in,
                                     __ubuf__ int32_t* index, uint32_t word, uint32_t bytes, uint32_t inputBytes)
{
    if constexpr (kPayloadBytes >= 4) RawReorder<uint32_t>(out,in,index,bytes,inputBytes);
    else if constexpr (kPayloadBytes != 0) RawReorder<uint16_t>(out,in,index,bytes,inputBytes);
    else if (word == 4) RawReorder<uint32_t>(out,in,index,bytes,inputBytes);
    else RawReorder<uint16_t>(out,in,index,bytes,inputBytes);
}
__aicore__ inline void RawScalarReady()
{
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}
static __aicore__ __attribute__((noinline)) void RawSeedGeneral(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,lanes=p.runBytes/word;
    const uint32_t capacity=Align32(total);
    auto in=(__ubuf__ uint8_t*)uint64_t(256);
    auto out=(__ubuf__ uint8_t*)uint64_t(256+capacity);
    auto index=(__ubuf__ int32_t*)uint64_t(256+2*capacity);
    RawRead(in,x,total);
    if(p.seedWords==lanes){
        for(uint32_t i=0;i<p.seedWords;++i)index[i]=static_cast<int32_t>(i*word);
    } else {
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
    RawScalarReady();uint32_t entries=p.seedWords;
    if(p.seedAxis<p.rank){const uint32_t n=p.extent[p.seedAxis]/p.seedGroup;RawRepeat(index,entries,n,p.seedGroup*p.srcStride[p.seedAxis]);entries*=n;}
    for(uint32_t d=p.seedAxis;d>0;--d){RawRepeat(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    RawReorderWord(out,in,index,word,total,total);RawWrite(y,out,1,total);
}
// Only for two-axis row plans. The host has bounded the scalar seed and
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
static __aicore__ __attribute__((noinline)) void RawRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,run=p.runBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes;
    const uint32_t last=p.rank-1,rows=p.extent[last],row=rows*run,pitch=Align32(row),count=total/row,outBytes=count*pitch;
    auto in=(__ubuf__ uint8_t*)uint64_t(256);
    auto out=(__ubuf__ uint8_t*)uint64_t(256+Align32(total));
    auto index=(__ubuf__ int32_t*)uint64_t(256+Align32(total)+outBytes);
    RawRead(in,x,total);
    const uint32_t lanes=run/word,valid=rows*lanes,padded=pitch/word;
    uint32_t seed=lanes;while(seed%8)seed*=2;
    const uint32_t groups=valid/seed,initial=groups>1?seed:valid;
    for(uint32_t i=0;i<initial;++i)index[i]=static_cast<int32_t>((i/lanes)*p.srcStride[last]+(i%lanes)*word);
    if(groups>1)for(uint32_t i=groups*seed;i<valid;++i)index[i]=static_cast<int32_t>((i/lanes)*p.srcStride[last]+(i%lanes)*word);
    for(uint32_t i=valid;i<padded;++i)index[i]=0;
    RawScalarReady();if(groups>1)RawRepeat(index,seed,groups,(seed/lanes)*p.srcStride[last]);
    uint32_t entries=padded;
    for(uint32_t d=last;d>0;--d){RawRepeat(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    RawReorderWord(out,in,index,word,outBytes,total);RawWrite(y,out,row==pitch?1:count,row==pitch?total:row);
}
__aicore__ inline void RawSmall(GM_ADDR x, GM_ADDR y, const CTDSmall& t)
{
    if(GetBlockIdx()||!t.total)return;
    auto a=(__ubuf__ uint8_t*)uint64_t(256);
    const uint32_t cells=uint32_t(t.lines)*t.blocks,pitch=Align32(t.run);
    if(t.groups>t.blocks){
        for(uint32_t i=0;i<t.lines;++i)for(uint32_t j=0;j<t.blocks;++j)
            copy_gm_to_ubuf_align_b8(a+i*t.ubLine+j*(pitch+32U*t.ubStride),(__gm__ uint8_t*)x+i*t.srcLine+j*(t.run+t.srcGap),0,t.groups,t.run,0,0,(cells-1)*t.run,(cells-1)*(pitch/32));
    }else{
        for(uint32_t g=0;g<t.groups;++g)for(uint32_t i=0;i<t.lines;++i)
            copy_gm_to_ubuf_align_b8(a+g*cells*pitch+i*t.ubLine,(__gm__ uint8_t*)x+g*cells*t.run+i*t.srcLine,0,t.blocks,t.run,0,0,t.srcGap,t.ubStride);
    }
    set_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_MTE3,EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)y,a,0,pitch==t.run?1:cells*t.groups,pitch==t.run?t.total:t.run,0,0,0,0);
    set_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);
}
__aicore__ inline void RawSmallGather(GM_ADDR x,GM_ADDR y,const CTDSmall& t,uint32_t rows,uint32_t cols,uint32_t height)
{
    if(GetBlockIdx())return;
    const uint32_t word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):((t.tile&0x80000000U)?2U:4U),outBytes=height*cols*t.groups*t.run;
    auto in=(__ubuf__ uint8_t*)uint64_t(256);
    auto out=(__ubuf__ uint8_t*)uint64_t(256+Align32(t.total));
    auto index=(__ubuf__ int32_t*)uint64_t(256+Align32(t.total)+Align32(outBytes));
    RawRead(in,x,t.total);
    const uint32_t lanes=t.run/word,entries=height*lanes;
    uint32_t seed=lanes;while(seed%8)seed*=2;
    const uint32_t initial=height==rows?seed:entries;
    for(uint32_t i=0;i<initial;++i)index[i]=static_cast<int32_t>(((i/lanes)<rows?i/lanes:0)*cols*t.run+(i%lanes)*word);
    RawScalarReady();
    if(height==rows)RawRepeat(index,seed,entries/seed,(seed/lanes)*cols*t.run);
    RawRepeat(index,entries,cols,t.run);RawRepeat(index,entries*cols,t.groups,rows*cols*t.run);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    RawReorderWord(out,in,index,word,outBytes,t.total);
    RawWrite(y,out,height==rows?1:t.groups*cols,height==rows?t.total:rows*t.run,height==rows?0:(height*t.run-Align32(rows*t.run))/32);
}
// Only large unaligned batches enter the established 512B-owner kernel.
// No raw UB writes or TPipe construction precede this mutually exclusive branch.
static __aicore__ __attribute__((noinline)) void RunBatchFallback(GM_ADDR x,GM_ADDR y,const CTDSmall& p)
{
    CTDCompact q{};
    q.totalBytes=uint32_t(p.ubStride)*p.total;q.runBytes=p.run;q.axisCount=3;
    q.blockCount=static_cast<uint32_t>(Minimum(p.ubStride,(q.totalBytes+8191U)/8192U));
    if(GetBlockIdx()>=q.blockCount)return;
    q.slots=4;q.tileBytes=static_cast<uint32_t>(Minimum(32768U,p.tile/q.slots/32U*32U));
    q.batchRuns=p.lines;
    q.extent[0]=p.ubStride;q.extent[1]=p.blocks;q.extent[2]=p.lines;
    q.srcStride[0]=p.total;q.srcStride[1]=p.run;q.srcStride[2]=uint32_t(p.blocks)*p.run;
    RunCompactFallback(x,y,q);
}
template<bool Large = false>
__aicore__ inline void RawBatch(GM_ADDR x,GM_ADDR y,const CTDSmall& p)
{
    const uint32_t batches=p.ubStride,id=GetBlockIdx();if(id>=batches)return;
    const uint32_t yBias=static_cast<uint32_t>(reinterpret_cast<uint64_t>(y)&511U);
    const bool aligned=(yBias==0U);
    const bool canShift=(!aligned&&(yBias&31U)==0U&&(p.total&511U)==0U&&yBias<p.total);
    if constexpr(Large){if(!aligned&&!canShift){RunBatchFallback(x,y,p);return;}}
    if(!aligned&&!canShift&&id)return;
    const uint32_t amount=(aligned||canShift)?1U:p.groups,first=(aligned||canShift)?id:0,stop=(aligned||canShift)?id+1:batches;
    const uint32_t word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.ubLine,lanes=p.run/word,capacity=amount*p.total;
    auto in=(__ubuf__ uint8_t*)uint64_t(256);auto out=(__ubuf__ uint8_t*)uint64_t(256+capacity);
    auto index=(__ubuf__ int32_t*)uint64_t(256+2*capacity);
    uint32_t at=0;
    for(uint32_t c=0;c<p.srcLine;++c)for(uint32_t row=0;row<p.lines;++row){
        const uint32_t from=c*p.run+row*uint32_t(p.blocks)*p.run;
        for(uint32_t lane=0;lane<lanes;++lane)index[at++]=static_cast<int32_t>(from+lane*word);
    }
    RawScalarReady();RawRepeat(index,p.srcGap,p.blocks/p.srcLine,p.srcLine*p.run);
    if(canShift){
        if(id){
            RawRead(in,x+uint64_t(id-1U)*p.total,p.total);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
            RawReorderWord(out,in,index+(p.total-yBias)/word,word,yBias,p.total);
            RawWrite(y+uint64_t(id)*p.total-yBias,out,1,yBias);
        }
        const uint32_t writeBytes=(id+1U<batches)?(p.total-yBias):p.total;
        RawRead(in,x+uint64_t(id)*p.total,p.total);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        RawReorderWord(out,in,index,word,writeBytes,p.total);
        RawWrite(y+uint64_t(id)*p.total,out,1,writeBytes);
        return;
    }
    RawRepeat(index,p.total/word,amount,p.total);
    for(uint32_t batch=first;batch<stop;batch+=amount){
        const uint32_t bytes=static_cast<uint32_t>(Minimum(amount,stop-batch))*p.total;
        RawRead(in,x+uint64_t(batch)*p.total,bytes);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        RawReorderWord(out,in,index,word,bytes,bytes);RawWrite(y+uint64_t(batch)*p.total,out,1,bytes);
    }
}
// A pointer-based iota. Seed and copy destinations are 32B aligned.
template<class T>
__aicore__ inline void RawIota(__ubuf__ T* dst,T first,T step,uint32_t n)
{
    for(uint32_t i=0;i<8;++i)dst[i]=first+static_cast<T>(static_cast<int32_t>(i))*step;
    RawScalarReady();
    for(uint32_t at=8;at<n;at*=2){
        AddsImpl<T>(dst+at,dst,static_cast<T>(static_cast<int32_t>(at))*step,static_cast<int32_t>(Minimum(at,n-at)));pipe_barrier(PIPE_V);
    }
}
static __aicore__ __attribute__((noinline)) void RawFlat(GM_ADDR x,GM_ADDR y,const CTDFlat& p)
{
    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,words=total/word,scratch=1024;
    const uint32_t outAt=256+Align32(total),indexAt=outAt+Align32(p.tileWords*word),posAt=indexAt+Align32(p.tileWords*4);
    auto in=(__ubuf__ uint8_t*)uint64_t(256);auto out=(__ubuf__ uint8_t*)uint64_t(outAt);
    auto index=(__ubuf__ int32_t*)uint64_t(indexAt);auto pos=(__ubuf__ float*)uint64_t(posAt);
    auto q=(__ubuf__ float*)uint64_t(posAt+Align32(scratch*4));auto iq=(__ubuf__ int32_t*)uint64_t(posAt+2*Align32(scratch*4));
    RawRead(in,x,total);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    for(uint32_t first=0;first<words;first+=p.tileWords){
        const uint32_t active=static_cast<uint32_t>(Minimum(p.tileWords,words-first));
        for(uint32_t start=0;start<active;start+=scratch){
            if(start){set_flag(PIPE_V,PIPE_S,EVENT_ID0);wait_flag(PIPE_V,PIPE_S,EVENT_ID0);}
            const uint32_t n=static_cast<uint32_t>(Minimum(scratch,active-start));
            for(uint32_t i=0;i<8;++i){index[start+i]=static_cast<int32_t>((first+start+i)*word);pos[i]=static_cast<float>(static_cast<int32_t>(first+start+i))+0.5f;}
            RawScalarReady();
            for(uint32_t at=8;at<n;at*=2){
                const int32_t more=static_cast<int32_t>(Minimum(at,n-at));
                AddsImpl<int32_t>(index+start+at,index+start,static_cast<int32_t>(at*word),more);
                AddsImpl<float>(pos+at,pos,static_cast<float>(static_cast<int32_t>(at)),more);pipe_barrier(PIPE_V);
            }
            for(uint32_t d=0;d<p.axisCount;++d){
                MulsImpl<float>(q,pos,p.inverse[d],static_cast<int32_t>(n));pipe_barrier(PIPE_V);
                CastImpl<int32_t,float>(iq,q,RoundMode::CAST_FLOOR,n);pipe_barrier(PIPE_V);
                MulsImpl<int32_t>(iq,iq,p.coefficient[d],static_cast<int32_t>(n));pipe_barrier(PIPE_V);
                AddImpl<int32_t>(index+start,index+start,iq,static_cast<int32_t>(n));pipe_barrier(PIPE_V);
            }
        }
        RawReorderWord(out,in,index,word,active*word,total);RawWrite(y+first*word,out,1,active*word);
        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.
    }
}
template<class T>
__aicore__ inline void RawReorderByte(__ubuf__ uint8_t* out, __ubuf__ uint8_t* in,
                                      __ubuf__ int32_t* index, uint32_t bytes, uint32_t inputBytes)
{
    for (uint32_t at = 0; at < bytes / sizeof(T); at += 8192) {
        const uint32_t n = static_cast<uint32_t>(Minimum(8192, bytes / sizeof(T) - at));
        const uint32_t lanes = 256 / sizeof(T), repeats = n / lanes, tail = n % lanes;
        if (repeats) {
            GatherImpl<T>((__ubuf__ T*)out + at, (__ubuf__ T*)in,
                (__ubuf__ uint32_t*)index + at, inputBytes, 0, uint64_t(lanes), uint8_t(repeats), uint16_t(8));
            pipe_barrier(PIPE_V);
        }
        if (tail) {
            GatherImpl<T>((__ubuf__ T*)out + at + n - tail, (__ubuf__ T*)in,
                (__ubuf__ uint32_t*)index + at + n - tail, inputBytes, 0, uint64_t(tail), uint8_t(1), uint16_t(8));
            pipe_barrier(PIPE_V);
        }
    }
}
static __aicore__ __attribute__((noinline)) void RawByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total = p.totalBytes;
    const uint32_t c1 = Align32(total);
    const uint32_t c2 = Align32(total * 2U);
    auto in       = (__ubuf__ uint8_t*)uint64_t(256U);
    auto out      = (__ubuf__ uint8_t*)uint64_t(256U + c1);
    auto widened  = (__ubuf__ half*)   uint64_t(256U + 2U * c1);
    auto gathered = (__ubuf__ half*)   uint64_t(256U + 2U * c1 + c2);
    auto index    = (__ubuf__ int32_t*)uint64_t(256U + 2U * c1 + 2U * c2);
    RawRead(in, x, total);
    if (p.kind == 2) {
        if (p.seedWords == p.runBytes) {
            for (uint32_t i = 0; i < p.seedWords; ++i) index[i] = static_cast<int32_t>(2U * i);
        } else {
            const uint32_t runs = p.seedWords / p.runBytes;
            uint8_t coord[16]{};
            uint32_t off = 0, at = 0;
            for (uint32_t r = 0; r < runs; ++r) {
                for (uint32_t l = 0; l < p.runBytes; ++l) index[at++] = static_cast<int32_t>(2U * (off + l));
                if (r + 1U < runs) {
                    for (uint32_t d = p.rank; d-- > 0;) {
                        if (++coord[d] < p.extent[d]) { off += p.srcStride[d]; break; }
                        off -= (p.extent[d] - 1U) * p.srcStride[d];
                        coord[d] = 0;
                    }
                }
            }
        }
        RawScalarReady();
        uint32_t entries = p.seedWords;
        if (p.seedAxis < p.rank) {
            const uint32_t n = p.extent[p.seedAxis] / p.seedGroup;
            RawRepeat(index, entries, n, 2U * p.seedGroup * p.srcStride[p.seedAxis]);
            entries *= n;
        }
        for (uint32_t d = p.seedAxis; d > 0; --d) {
            RawRepeat(index, entries, p.extent[d - 1], 2U * p.srcStride[d - 1]);
            entries *= p.extent[d - 1];
        }
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastImpl<half, uint8_t>(widened, in, RoundMode::CAST_NONE, total);
    pipe_barrier(PIPE_V);
    RawReorderByte<uint16_t>(reinterpret_cast<__ubuf__ uint8_t*>(gathered),
                             reinterpret_cast<__ubuf__ uint8_t*>(widened),
                             index, total * 2U, total * 2U);
    CastImpl<uint8_t, half>(out, gathered, RoundMode::CAST_NONE, total);
    RawWrite(y, out, 1U, total);
}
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

#endif

static __aicore__ __attribute__((noinline)) void BatchGather(GM_ADDR x, GM_ADDR y, const CTDSmall& p)
{
    const uint32_t batches = p.ubStride, id = GetBlockIdx();
    if (id >= batches) return;
    const uint32_t yBias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511U);
    const bool aligned = (yBias == 0U);
    const bool canShift = (!aligned && (yBias & 31U) == 0U && (p.total & 511U) == 0U && yBias < p.total);
    if (!aligned && !canShift && id) return;
    const uint32_t amount = (aligned || canShift) ? 1U : p.groups;
    if (!amount) return;
    const uint32_t first = (aligned || canShift) ? id : 0U, stop = (aligned || canShift) ? id + 1 : batches;
    const uint32_t word = kPayloadBytes >= 4 ? 4U : p.ubLine, lanes = p.run / word;
    const uint32_t capacity = amount * p.total, wordsPerBatch = p.total / word;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> table;
    pipe.InitBuffer(input, 1, capacity);
    pipe.InitBuffer(output, 1, capacity);
    pipe.InitBuffer(table, capacity / word * 4);
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, uint64_t(batches) * p.total);
    dst.SetGlobalBuffer(y, uint64_t(batches) * p.total);
    auto index = table.Get<int32_t>();
    {
        uint32_t at = 0;
        for (uint32_t c = 0; c < p.srcLine; ++c) {
            uint32_t from = c * p.run;
            for (uint32_t r = 0; r < p.lines; ++r) {
                for(uint32_t lane=0;lane<lanes;++lane)index.SetValue(at++,static_cast<int32_t>(from+lane*word));
                from += uint32_t(p.blocks) * p.run;
            }
        }
        const auto event = pipe.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event); WaitFlag<HardEvent::S_V>(event);
        RepeatOffsets(index, p.srcGap, p.blocks / p.srcLine, p.srcLine * p.run);
        RepeatOffsets(index, wordsPerBatch, amount, p.total);
    }
    if (canShift) {
        if (id) {
            auto a = input.AllocTensor<uint8_t>();
            DataCopyPad(a, src[uint64_t(id - 1U) * p.total], DataCopyExtParams{1, p.total, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            input.EnQue(a); a = input.DeQue<uint8_t>();
            auto b = output.AllocTensor<uint8_t>();
            Reorder(b, a, table.Get<uint32_t>()[(p.total - yBias) / word], word, yBias);
            output.EnQue(b); input.FreeTensor(a); b = output.DeQue<uint8_t>();
            DataCopyPad(dst[uint64_t(id) * p.total - yBias], b, DataCopyExtParams{1, yBias, 0, 0, 0});
            output.FreeTensor(b);
        }
        const uint32_t writeBytes = (id + 1U < batches) ? (p.total - yBias) : p.total;
        auto a = input.AllocTensor<uint8_t>();
        DataCopyPad(a, src[uint64_t(id) * p.total], DataCopyExtParams{1, p.total, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        input.EnQue(a); a = input.DeQue<uint8_t>();
        auto b = output.AllocTensor<uint8_t>();
        Reorder(b, a, table.Get<uint32_t>(), word, writeBytes);
        output.EnQue(b); input.FreeTensor(a); b = output.DeQue<uint8_t>();
        DataCopyPad(dst[uint64_t(id) * p.total], b, DataCopyExtParams{1, writeBytes, 0, 0, 0});
        output.FreeTensor(b);
        return;
    }
    for (uint32_t batch = first; batch < stop; batch += amount) {
        const uint32_t active = static_cast<uint32_t>(Minimum(amount, stop - batch));
        const uint32_t bytes = active * p.total;
        const uint64_t offset = uint64_t(batch) * p.total;
        auto a = input.AllocTensor<uint8_t>();
        DataCopyPad(a, src[offset], DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        input.EnQue(a);
        a = input.DeQue<uint8_t>();
        auto b = output.AllocTensor<uint8_t>();
        Reorder(b, a, table.Get<uint32_t>(), word, bytes);
        output.EnQue(b); input.FreeTensor(a); b = output.DeQue<uint8_t>();
        DataCopyPad(dst[offset], b, DataCopyExtParams{1, bytes, 0, 0, 0});
        output.FreeTensor(b);
    }
}
}  // namespace NsConfusionTransposeD

template<uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace NsConfusionTransposeD;
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 2", CTDCompact);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 3", CTDSmall);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 4", CTDSmall);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 5", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 8", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 9", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDSmall);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 7", CTDCompact);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 6", CTDGrid);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 14", CTDTinyMap);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 15", CTDExtGrid);
    if constexpr (schMode == CTD_TINY) {
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        GET_TILING_DATA_WITH_STRUCT(CTDTinyMap, m, tiling);
        for (uint32_t i=0; i<m.bytes; ++i)
            y[i] = x[m.offsets[i/m.word] / (m.word==1U ? 2U : 1U) + i%m.word];
#else
        TinyMap(x,y,tiling);
#endif
    } else if constexpr (schMode == CTD_EXTGRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDExtGrid, data, tiling);
        if (data.plan.blockCount > 1U && (reinterpret_cast<uint64_t>(y)&511ULL)) {
            DispatchStrided(x,y,data.plan);
        } else GridTranspose(x,y,data.plan,data.grid);
    } else if constexpr (schMode == CTD_SMALL) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
        if (!data.total) return;
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        if (data.groups > data.blocks) {
            SmallBatches(x, y, data);
        } else {
            SmallTranspose(x, y, data);
        }
#else
        RawSmall(x,y,data);
#endif
    } else if constexpr (schMode == CTD_SMALL_GATHER) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
        if (!data.total) return;
        const uint32_t rows = data.srcGap ? data.blocks : data.lines;
        const uint32_t cols = data.srcGap ? data.lines : data.blocks;
        const uint32_t height = (data.tile & 0x80000000U) ? (rows % 8 ? (rows + 15U) / 16U * 16U : rows) : SmallGatherAlignedRows(data.run, rows);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        SmallGather(x, y, data, rows, cols, height);
#else
        RawSmallGather(x,y,data,rows,cols,height);
#endif
    } else if constexpr (schMode == CTD_BATCH || schMode == CTD_BATCH_LARGE) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        BatchGather(x, y, data);
#else
        RawBatch<schMode == CTD_BATCH_LARGE>(x, y, data);
#endif
    } else if constexpr (schMode == CTD_MERGED_ROWS) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatRowGather(x, y, data);
#else
        RawMergedRows(x, y, data);
#endif
    } else if constexpr (schMode == CTD_ROW) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatRowGather(x,y,data);
#else
        RawRows(x,y,data);
#endif
    } else if constexpr (schMode == CTD_SEED) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatSeedGather(x,y,data);
#else
        RawSeedGeneral(x,y,data);
#endif
    } else if constexpr (schMode == CTD_FLAT) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        FlatGather(x, y, data);
#else
        RawFlat(x,y,data);
#endif
    } else if constexpr (schMode == CTD_BYTE) {
        if constexpr (kPayloadBytes == 0 || kPayloadBytes == 1) {
            GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
            // Full 128-lane repeats, contiguous 8-byte seed, complete 2-D permutation.
            if (kPayloadBytes == 1U && data.kind == 2U && data.rank == 2U && data.runBytes == 1U &&
                data.seedWords == 8U && data.seedGroup == 8U && data.seedAxis == 1U &&
                data.totalBytes >= 128U && data.totalBytes <= 16384U && data.totalBytes % 128U == 0U &&
                data.extent[0] >= 2U && data.extent[1] >= 8U && data.extent[1] % 8U == 0U &&
                uint64_t(data.extent[0]) * data.extent[1] == data.totalBytes &&
                data.srcStride[0] == 1U && data.srcStride[1] == data.extent[0] &&
                ((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL) {
                RawByteGather(x, y, data);
                return;
            }
#endif
            ByteGather(x, y, data);
        }
    } else if constexpr (schMode == CTD_GRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);
        const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y)&511ULL);
        // BAND_GATE
        const bool band = data.plan.blockCount > 1U && data.plan.totalBytes<=0x7FFFFFFFU &&
            data.plan.totalBytes/512U>=data.plan.blockCount && data.grid.step==512U && data.plan.runBytes==2U && data.plan.axisCount==2U &&
            data.grid.step<=65535U && !(data.grid.step%512U) && data.grid.pack && data.grid.span && data.plan.runBytes &&
            !(data.grid.step % (uint64_t(data.grid.pack)*data.grid.span*data.plan.runBytes)) &&
            data.grid.inner==data.grid.span && data.plan.runBytes<=4U &&
            data.grid.width && data.grid.rows && data.grid.span &&
            data.plan.totalBytes%(uint64_t(data.grid.rows)*data.grid.step)==0U;
        if (band && bias && !(bias&31U)) {
            GridTranspose(x,y,data.plan,data.grid,true);
        } else if (data.plan.blockCount > 1 && bias) {
            RunCompactFallback(x, y, data.plan);
        } else {
            GridTranspose(x, y, data.plan, data.grid);
        }
    } else if constexpr (schMode == CTD_COMPACT || schMode == CTD_NLAST) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        if constexpr (schMode == CTD_NLAST) {
            if (data.runBytes >= 512U && data.totalBytes / 512U >= data.blockCount && data.tileBytes >= 61440U) {
                StreamRuns(x,y,data);
                return;
            }
        }
#endif
        ConfusionTransposeD<schMode, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
    } else if constexpr (schMode == CTD_SPANS) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
        ConfusionTransposeD<CTD_SPANS, ConfusionTransposeDTilingData> op;
        op.Init(x, y, &data);
        op.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
        DispatchStrided(x, y, data);
    }
}
