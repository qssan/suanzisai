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
        const bool use5hd = IsByteRun(run) || run == 2 || (run == 4 && span >= 16);
        const uint32_t maxTableRows = 8192 / (span * lanes);
        const uint32_t tableBytes = use5hd ? 0 : span * lanes * 4;
        const uint32_t full = budget / (2 * block + tableBytes);
        if (use5hd || full <= maxTableRows) {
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
        const bool multiTile = waves > 1 || pack > 1;
        const uint32_t depth = multiTile && 4 * area * run + tableRows * tableBytes <= budget ? 2 : 1;
        const uint64_t score = uint64_t(waves) * pack *
            (96 * (1 + Minimum(n1, n2)) + span / 2 + width / 4 + area * run / 128 + 12 * (width / tableRows)) *
            (depth == 1 && multiTile ? 5 : 4);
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
__aicore__ inline void ByteGridAddr(uint64_t b, uint64_t a,
                                    uint32_t span, uint32_t pitch, uint32_t active)
{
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

__aicore__ inline void HalfGridAddr(uint64_t b, uint64_t a,
                                    uint32_t span, uint32_t pitch, uint32_t active)
{
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 16);
    prm.srcRepStride = span > 16 ? static_cast<uint16_t>(pitch / 2) : 0;
    prm.dstRepStride = span > 16 ? 1 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t activeBytes = active * 2;
    for (uint32_t c = 0; c < activeBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) from[i] = a + i * pitch + c;
        for (uint32_t i = 0; i < 16; ++i) to[i] = b + (c / 2 + i) * (span * 2);
        TransDataTo5HD<uint16_t>(to, from, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void WordGridAddr(uint64_t b, uint64_t a,
                                    uint32_t span, uint32_t pitch, uint32_t active)
{
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(span / 16);
    prm.srcRepStride = span > 16 ? static_cast<uint16_t>(pitch / 2) : 0;
    prm.dstRepStride = span > 16 ? 2 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t activeBytes = active * 4;
    const uint32_t colStride = span * 4;
    for (uint32_t c = 0; c < activeBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) from[i] = a + i * pitch + c;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = b + (c / 4 + i) * colStride;
            to[2 * i] = colBase;
            to[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(to, from, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ByteGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    ByteGridAddr((uint64_t)dst.GetPhyAddr(), (uint64_t)src.GetPhyAddr(), span, pitch, active);
}

__aicore__ inline void HalfGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    HalfGridAddr((uint64_t)dst.GetPhyAddr(), (uint64_t)src.GetPhyAddr(), span, pitch, active);
}

__aicore__ inline void WordGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                uint32_t span, uint32_t pitch, uint32_t active)
{
    WordGridAddr((uint64_t)dst.GetPhyAddr(), (uint64_t)src.GetPhyAddr(), span, pitch, active);
}

struct GridTile {
    uint32_t dstAt;
    uint32_t active;
};

template<class Plan>
__aicore__ inline GridTile IssueGridRead(
    const Plan& p, const Grid& g, uint32_t job, uint32_t part,
    uint32_t groupsBelow, uint32_t run, uint32_t block,
    uint32_t calls, uint32_t blocks, uint32_t gmStep, uint32_t gmNext,
    uint32_t ubStep, uint32_t ubNext,
    GlobalTensor<uint8_t>& src, TQue<QuePosition::VECIN, 2>& in,
    const DataCopyPadExtParams<uint8_t>& pad)
{
    const uint32_t above = job / groupsBelow;
    const uint32_t r = (above % g.planes) * g.width;
    const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));
    const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;
    const uint32_t dstAt = base + part * block;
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
    return GridTile{dstAt, active};
}

__aicore__ inline void FinishGridTile(
    const Grid& g, const GridTile& t, uint32_t run, uint32_t pitch, uint32_t block, bool dense,
    GlobalTensor<uint8_t>& dst, TQue<QuePosition::VECIN, 2>& in,
    TQue<QuePosition::VECOUT, 2>& out, TBuf<TPosition::VECCALC>& lut)
{
    auto a = in.DeQue<uint8_t>();
    auto b = out.AllocTensor<uint8_t>();
    if (IsByteRun(run)) {
        ByteGrid(b, a, g.span, pitch, t.active);
    } else if (run == 2) {
        HalfGrid(b, a, g.span, pitch, t.active);
    } else if (run == 4 && g.span >= 16) {
        WordGrid(b, a, g.span, pitch, t.active);
    } else {
        for (uint32_t q = 0; q < t.active; q += g.tableRows) {
            const uint32_t n = static_cast<uint32_t>(Minimum(g.tableRows, t.active - q));
            Reorder(b[q * block], a, lut.Get<uint32_t>(), run, n * block, q * run);
        }
    }
    out.EnQue(b);
    in.FreeTensor(a);
    b = out.DeQue<uint8_t>();
    const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1U : t.active),
                                  dense ? t.active * block : block, 0, g.step - block, 0};
    DataCopyPad(dst[t.dstAt], b, write);
    out.FreeTensor(b);
}

template<class Plan>
__aicore__ inline void GridTranspose(GM_ADDR x, GM_ADDR y, const Plan& p, const Grid& g)
{
    const uint32_t run = static_cast<uint32_t>(p.runBytes), word = WordBytes(run);
    const uint32_t pitch = g.width * run, block = g.span * run, size = g.width * block;
    const uint32_t id = GetBlockIdx();
    if (id >= g.jobs) return;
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
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<TPosition::VECCALC> lut;
    pipe.InitBuffer(in, g.depth, size);
    pipe.InitBuffer(out, g.depth, size);
    if (!IsByteRun(run) && run != 2 && !(run == 4 && g.span >= 16)) {
        pipe.InitBuffer(lut, g.tableRows * block / word * 4);
        MakeOffsets(pipe, lut.Get<int32_t>(), g.span, g.tableRows, run, pitch, 1);
    }
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, p.totalBytes);
    dst.SetGlobalBuffer(y, p.totalBytes);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const bool dense = g.step == block;
    if (g.depth >= 2) {
        bool hasCur = false;
        GridTile cur{0, 0};
        for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
            for (uint32_t part = 0; part < g.pack; ++part) {
                GridTile next = IssueGridRead(p, g, static_cast<uint32_t>(j), part,
                                              groupsBelow, run, block, calls, blocks,
                                              gmStep, gmNext, ubStep, ubNext, src, in, pad);
                if (hasCur) FinishGridTile(g, cur, run, pitch, block, dense, dst, in, out, lut);
                cur = next;
                hasCur = true;
            }
        }
        if (hasCur) FinishGridTile(g, cur, run, pitch, block, dense, dst, in, out, lut);
    } else {
        for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
            for (uint32_t part = 0; part < g.pack; ++part) {
                GridTile cur = IssueGridRead(p, g, static_cast<uint32_t>(j), part,
                                             groupsBelow, run, block, calls, blocks,
                                             gmStep, gmNext, ubStep, ubNext, src, in, pad);
                FinishGridTile(g, cur, run, pitch, block, dense, dst, in, out, lut);
            }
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

__aicore__ inline void DispatchStrided(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData& p)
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
__aicore__ inline void ByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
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
__aicore__ inline void RawSeedGeneral(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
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
__aicore__ inline void RawRows(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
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
    const bool aligned=(reinterpret_cast<uint64_t>(y)&511U)==0;
    if constexpr(Large){if(!aligned){RunBatchFallback(x,y,p);return;}}
    if(!aligned&&id)return;
    const uint32_t amount=aligned?1U:p.groups,first=aligned?id:0,stop=aligned?id+1:batches;
    const uint32_t word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.ubLine,lanes=p.run/word,capacity=amount*p.total;
    auto in=(__ubuf__ uint8_t*)uint64_t(256);auto out=(__ubuf__ uint8_t*)uint64_t(256+capacity);
    auto index=(__ubuf__ int32_t*)uint64_t(256+2*capacity);
    uint32_t at=0;
    for(uint32_t c=0;c<p.srcLine;++c)for(uint32_t row=0;row<p.lines;++row){
        const uint32_t from=c*p.run+row*uint32_t(p.blocks)*p.run;
        for(uint32_t lane=0;lane<lanes;++lane)index[at++]=static_cast<int32_t>(from+lane*word);
    }
    RawScalarReady();RawRepeat(index,p.srcGap,p.blocks/p.srcLine,p.srcLine*p.run);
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
__aicore__ inline void RawFlat(GM_ADDR x,GM_ADDR y,const CTDFlat& p)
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
template<event_t ev>
__aicore__ inline void RawGridStep(
    GM_ADDR x, GM_ADDR y, const CTDCompact& p, const Grid& g,
    uint32_t job, uint32_t part, uint32_t groupsBelow, uint32_t run,
    uint32_t pitch, uint32_t block, bool dense,
    uint32_t calls, uint32_t blocks, uint32_t gmStep, uint32_t gmNext,
    uint32_t ubStep, uint32_t ubNext, uint64_t inAddr, uint64_t outAddr)
{
    const uint32_t above = job / groupsBelow;
    const uint32_t r = (above % g.planes) * g.width;
    const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));
    const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;
    const uint32_t dstAt = base + part * block;
    uint32_t linear = dstAt / run, srcAt = 0;
    for (uint32_t i = p.axisCount; i && linear; --i) {
        const uint32_t dim = static_cast<uint32_t>(p.extent[i - 1]);
        srcAt += (linear % dim) * static_cast<uint32_t>(p.srcStride[i - 1]);
        linear /= dim;
    }
    const uint32_t line = active * run;
    const uint32_t srcGap = blocks == 1 ? 0U : gmStep - line;
    const uint32_t dstGap = (ubStep - Align32(line)) / 32;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    for (uint32_t k = 0; k < calls; ++k) {
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)(inAddr + k * ubNext),
                                 (__gm__ uint8_t*)(x + srcAt + k * gmNext),
                                 0, static_cast<uint16_t>(blocks), line, 0, 0, srcGap, dstGap);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    if (IsByteRun(run)) {
        ByteGridAddr(outAddr, inAddr, g.span, pitch, active);
    } else if (run == 2) {
        HalfGridAddr(outAddr, inAddr, g.span, pitch, active);
    } else {
        WordGridAddr(outAddr, inAddr, g.span, pitch, active);
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dstAt), (__ubuf__ uint8_t*)outAddr,
                             0, static_cast<uint16_t>(dense ? 1U : active),
                             dense ? active * block : block, 0, 0, 0, dense ? 0U : (g.step - block));
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

__aicore__ inline void RawGrid5HD(GM_ADDR x, GM_ADDR y, const CTDCompact& p, const Grid& g)
{
    const uint32_t id = GetBlockIdx();
    if (id >= g.jobs) return;
    const uint32_t run = static_cast<uint32_t>(p.runBytes);
    const uint32_t pitch = g.width * run, block = g.span * run, size = g.width * block;
    const uint32_t groupsBelow = g.step / (block * g.pack);
    const uint32_t last = p.axisCount - 1;
    const uint32_t n1 = g.span / g.inner, s2 = static_cast<uint32_t>(p.srcStride[last]);
    const uint32_t s1 = n1 > 1 ? static_cast<uint32_t>(p.srcStride[last - 1]) : 0;
    const bool sweepLast = n1 <= g.inner;
    const uint32_t calls = sweepLast ? n1 : g.inner, blocks = sweepLast ? g.inner : n1;
    const uint32_t gmStep = sweepLast ? s2 : s1, gmNext = sweepLast ? s1 : s2;
    const uint32_t ubStep = sweepLast ? pitch : g.inner * pitch;
    const uint32_t ubNext = sweepLast ? g.inner * pitch : pitch;
    const bool dense = g.step == block;
    const bool pp = g.depth >= 2 && (256U + 4U * size <= 192768U);
    if (pp) {
        const uint64_t in0 = 256U, in1 = 256U + size;
        const uint64_t out0 = 256U + 2U * size, out1 = 256U + 3U * size;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        uint32_t slot = 0;
        for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
            for (uint32_t part = 0; part < g.pack; ++part) {
                if (slot == 0) {
                    RawGridStep<EVENT_ID0>(x, y, p, g, static_cast<uint32_t>(j), part,
                                           groupsBelow, run, pitch, block, dense,
                                           calls, blocks, gmStep, gmNext, ubStep, ubNext, in0, out0);
                } else {
                    RawGridStep<EVENT_ID1>(x, y, p, g, static_cast<uint32_t>(j), part,
                                           groupsBelow, run, pitch, block, dense,
                                           calls, blocks, gmStep, gmNext, ubStep, ubNext, in1, out1);
                }
                slot ^= 1U;
            }
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    } else {
        const uint64_t in0 = 256U, out0 = 256U + size;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
            for (uint32_t part = 0; part < g.pack; ++part) {
                RawGridStep<EVENT_ID0>(x, y, p, g, static_cast<uint32_t>(j), part,
                                       groupsBelow, run, pitch, block, dense,
                                       calls, blocks, gmStep, gmNext, ubStep, ubNext, in0, out0);
            }
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}
template<class Plan>
__aicore__ inline void RawNLastLocate(const Plan& p, uint64_t index, uint64_t coord[16], uint64_t& src)
{
    src = 0;
    if (index == 0) {
        for (uint32_t d = 0; d < p.axisCount; ++d) coord[d] = 0;
        return;
    }
    for (uint32_t i = p.axisCount; i > 0; --i) {
        const uint32_t d = i - 1;
        coord[d] = index % p.extent[d];
        index /= p.extent[d];
        src += coord[d] * p.srcStride[d];
    }
}

template<class Plan>
__aicore__ inline void RawNLastAdvance(const Plan& p, uint64_t coord[16], uint64_t& src, uint32_t d, uint32_t n)
{
    for (;;) {
        if (n < p.extent[d] - coord[d]) {
            coord[d] += n;
            src += static_cast<uint64_t>(n) * p.srcStride[d];
            return;
        }
        src -= coord[d] * p.srcStride[d];
        coord[d] = 0;
        if (d == 0) return;
        --d;
        n = 1;
    }
}

template<event_t ev>
__aicore__ inline void RawNLastSpanStep(GM_ADDR x, GM_ADDR y, uint64_t srcOff, uint64_t dstOff,
                                        uint32_t n, uint64_t bufAddr)
{
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)bufAddr, (__gm__ uint8_t*)(x + srcOff),
                             0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dstOff), (__ubuf__ uint8_t*)bufAddr,
                             0, 1, n, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
}

template<event_t ev, class Plan>
__aicore__ inline void RawNLastPackStep(GM_ADDR x, GM_ADDR y, const Plan& p,
                                        uint64_t coord[16], uint64_t& src, uint64_t dstOff,
                                        uint32_t count, uint32_t run, uint32_t pitch, uint64_t bufAddr)
{
    const uint32_t d = p.axisCount - 1;
    const uint64_t rows = p.extent[d];
    const uint32_t gap = static_cast<uint32_t>(p.srcStride[d] - run);
    const uint64_t colStride = d ? p.srcStride[d - 1] : 0;
    const bool canBatchCols = colStride >= run && colStride <= p.srcStride[d] &&
                              colStride - run <= UINT32_MAX;
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
    uint32_t used = 0;
    while (used < count) {
        if (canBatchCols && coord[d] == 0 && rows < count - used) {
            const uint32_t cols = static_cast<uint32_t>(Minimum((count - used) / rows,
                                           p.extent[d - 1] - coord[d - 1]));
            if (cols > rows) {
                const uint32_t r = static_cast<uint32_t>(rows);
                const uint32_t cGap = static_cast<uint32_t>(colStride - run);
                const uint32_t uGap = (r - 1) * (pitch / 32);
                for (uint32_t j = 0; j < r; ++j) {
                    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)(bufAddr + uint64_t(used + j) * pitch),
                                             (__gm__ uint8_t*)(x + src + uint64_t(j) * p.srcStride[d]),
                                             0, static_cast<uint16_t>(cols), run, 0, 0, cGap, uGap);
                }
                RawNLastAdvance(p, coord, src, d - 1, cols);
                used += r * cols;
                continue;
            }
        }
        const uint32_t n = static_cast<uint32_t>(Minimum(count - used, rows - coord[d]));
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)(bufAddr + uint64_t(used) * pitch),
                                 (__gm__ uint8_t*)(x + src),
                                 0, static_cast<uint16_t>(n), run, 0, 0, gap, 0);
        RawNLastAdvance(p, coord, src, d, n);
        used += n;
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
    const bool dense = (run == pitch);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dstOff), (__ubuf__ uint8_t*)bufAddr,
                             0, static_cast<uint16_t>(dense ? 1U : count),
                             dense ? count * run : run, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
}

template<bool isSpans, class Plan>
__aicore__ inline void RawNLast(GM_ADDR x, GM_ADDR y, const Plan& p)
{
    if (!p.totalBytes) return;
    uint64_t begin = 0, end = p.totalBytes;
    if (p.blockCount > 1) {
        const uint64_t bias = reinterpret_cast<uint64_t>(y) % 512;
        const uint64_t groups = (end + bias + 511) / 512;
        const uint32_t id = GetBlockIdx(), cores = p.blockCount;
        const uint64_t extra = groups % cores, base = groups / cores;
        const uint64_t first = id * base + Minimum(id, extra);
        begin = id == 0 ? 0 : first * 512 - bias;
        if (id + 1 < cores) end = (first + base + (id < extra)) * 512 - bias;
    }
    if (begin >= end) return;
    const uint64_t spanTotal = end - begin;
    uint32_t slotBytes = p.tileBytes;
    bool pp = false;
    if (p.tileBytes >= 32768U) {
        if (spanTotal <= 184320U) {
            slotBytes = 184320U;
            pp = false;
        } else {
            slotBytes = 92160U;
            pp = true;
        }
    } else {
        pp = (spanTotal > slotBytes) && (256U + 2U * uint64_t(slotBytes) <= 192768U);
    }
    const uint64_t buf0 = 256U;
    const uint64_t buf1 = 256U + slotBytes;
    if (pp) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    uint32_t slot = 0;
    if (!p.axisCount) {
        uint64_t pos = begin, rem = spanTotal;
        while (rem) {
            const uint32_t n = static_cast<uint32_t>(Minimum(rem, slotBytes));
            if (pp && slot) RawNLastSpanStep<EVENT_ID1>(x, y, pos, pos, n, buf1);
            else RawNLastSpanStep<EVENT_ID0>(x, y, pos, pos, n, buf0);
            if (pp) slot ^= 1U;
            pos += n;
            rem -= n;
        }
    } else {
        const uint64_t run = p.runBytes;
        const uint32_t d = p.axisCount - 1;
        uint64_t coord[16];
        uint64_t src = 0;
        RawNLastLocate(p, begin / run, coord, src);
        uint64_t inside = begin % run;
        uint32_t capacity = 0, pitch = 0;
        if constexpr (!isSpans) {
            if (p.batchRuns > 1 && run <= slotBytes) {
                pitch = Align32(static_cast<uint32_t>(run));
                capacity = static_cast<uint32_t>(Minimum(4095, slotBytes / pitch));
            }
        }
        uint64_t pos = begin;
        while (pos < end) {
            const uint64_t left = end - pos;
            if (capacity && !inside && left >= run) {
                const uint64_t available = left / run;
                uint32_t n = static_cast<uint32_t>(Minimum(available, capacity));
                const uint64_t rows = p.extent[d], head = rows - coord[d];
                if (n < available && n > head) n -= static_cast<uint32_t>((n - head) % rows);
                if (pp && slot) {
                    RawNLastPackStep<EVENT_ID1>(x, y, p, coord, src, pos, n,
                                                static_cast<uint32_t>(run), pitch, buf1);
                } else {
                    RawNLastPackStep<EVENT_ID0>(x, y, p, coord, src, pos, n,
                                                static_cast<uint32_t>(run), pitch, buf0);
                }
                if (pp) slot ^= 1U;
                pos += uint64_t(n) * run;
            } else {
                uint64_t rem = Minimum(left, run - inside);
                uint64_t sOff = src + inside;
                uint64_t dOff = pos;
                pos += rem;
                inside = 0;
                while (rem) {
                    const uint32_t n = static_cast<uint32_t>(Minimum(rem, slotBytes));
                    if (pp && slot) RawNLastSpanStep<EVENT_ID1>(x, y, sOff, dOff, n, buf1);
                    else RawNLastSpanStep<EVENT_ID0>(x, y, sOff, dOff, n, buf0);
                    if (pp) slot ^= 1U;
                    sOff += n;
                    dOff += n;
                    rem -= n;
                }
                if (pos < end) RawNLastAdvance(p, coord, src, d, 1);
            }
        }
    }
    if (pp) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
__aicore__ inline void ByteRectAddr(uint64_t dstBase, uint64_t srcBase,
                                    uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH)
{
    const uint32_t reps = h / 32;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW) : 0;
    prm.dstRepStride = reps > 1 ? 1 : 0;
    for (uint32_t c = 0; c < cols; c += 32) {
        for (uint32_t a = 0; a < 2; ++a) {
            prm.dstHighHalf = a != 0;
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + (16 * a + i) * rectW + c;
            for (uint32_t b = 0; b < 2; ++b) {
                prm.srcHighHalf = b != 0;
                for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c + 16 * b + i) * rectH;
                TransDataTo5HD<uint8_t>(dstList, srcList, prm);
            }
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void HalfRectAddr(uint64_t dstBase, uint64_t srcBase,
                                    uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH)
{
    const uint32_t reps = h / 16;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW / 2) : 0;
    prm.dstRepStride = reps > 1 ? 1 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t widthBytes = cols * 2;
    const uint32_t colStride = rectH * 2;
    for (uint32_t c = 0; c < widthBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectW + c;
        for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c / 2 + i) * colStride;
        TransDataTo5HD<uint16_t>(dstList, srcList, prm);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void WordRectAddr(uint64_t dstBase, uint64_t srcBase,
                                    uint32_t h, uint32_t cols, uint32_t rectW, uint32_t rectH)
{
    const uint32_t reps = h / 16;
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    prm.repeatTimes = static_cast<uint8_t>(reps);
    prm.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectW / 2) : 0;
    prm.dstRepStride = reps > 1 ? 2 : 0;
    prm.srcHighHalf = false;
    prm.dstHighHalf = false;
    const uint32_t widthBytes = cols * 4;
    const uint32_t colStride = rectH * 4;
    for (uint32_t c = 0; c < widthBytes; c += 32) {
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectW + c;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = dstBase + (c / 4 + i) * colStride;
            dstList[2 * i] = colBase;
            dstList[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(dstList, srcList, prm);
    }
    PipeBarrier<PIPE_V>();
}

template<event_t ev>
__aicore__ inline void RawBandStep(
    GM_ADDR x, GM_ADDR y, uint64_t src, uint64_t dst, uint64_t r,
    uint32_t h, uint64_t rows, uint64_t stride, uint32_t cols,
    uint32_t run, uint32_t rectW, uint32_t rectH, uint64_t inAddr, uint64_t outAddr)
{
    const uint32_t width = cols * run;
    const uint32_t readDstStride = (rectW - Align32(width)) / 32;
    const uint32_t computeRows = IsByteRun(run) ? Align32(h) : ((h + 15U) / 16U * 16U);
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)inAddr, (__gm__ uint8_t*)(x + src + r * stride),
                             0, static_cast<uint16_t>(h), width, 0, 0,
                             static_cast<uint32_t>(stride - width), readDstStride);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    if (IsByteRun(run)) {
        ByteRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    } else if (run == 2) {
        HalfRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    } else {
        WordRectAddr(outAddr, inAddr, computeRows, cols, rectW, rectH);
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + dst + r * run), (__ubuf__ uint8_t*)outAddr,
                             0, static_cast<uint16_t>(cols), h * run, 0, 0,
                             (rectH * run - Align32(h * run)) / 32,
                             static_cast<uint32_t>((rows - h) * run));
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

template<event_t ev>
__aicore__ inline void RawRectTailStep(
    GM_ADDR x, GM_ADDR y, uint64_t src, uint64_t pos,
    uint32_t n, uint32_t run, uint32_t srcGap, uint64_t inAddr, uint64_t outAddr)
{
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t*)inAddr, (__gm__ uint8_t*)(x + src),
                             0, static_cast<uint16_t>(n), run, 0, 0, srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams prm;
    if (IsByteRun(run)) {
        const uint32_t m = Align32(n);
        const uint32_t reps = m / 32;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 32 : 0;
        prm.dstRepStride = reps > 1 ? 1 : 0;
        prm.srcHighHalf = false;
        for (uint32_t halfIdx = 0; halfIdx < 2; ++halfIdx) {
            prm.dstHighHalf = halfIdx != 0;
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + (16 * halfIdx + i) * 32;
            for (uint32_t i = 0; i < 16; ++i) dstList[i] = outAddr + i * m;
            TransDataTo5HD<uint8_t>(dstList, srcList, prm);
        }
        PipeBarrier<PIPE_V>();
    } else if (run == 2) {
        const uint32_t m = (n + 15U) / 16U * 16U;
        const uint32_t reps = m / 16;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 16 : 0;
        prm.dstRepStride = reps > 1 ? 1 : 0;
        prm.srcHighHalf = false;
        prm.dstHighHalf = false;
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + i * 32;
        for (uint32_t i = 0; i < 16; ++i) dstList[i] = outAddr + i * (m * 2);
        TransDataTo5HD<uint16_t>(dstList, srcList, prm);
        PipeBarrier<PIPE_V>();
    } else {
        const uint32_t m = (n + 15U) / 16U * 16U;
        const uint32_t reps = m / 16;
        prm.repeatTimes = static_cast<uint8_t>(reps);
        prm.srcRepStride = reps > 1 ? 16 : 0;
        prm.dstRepStride = reps > 1 ? 2 : 0;
        prm.srcHighHalf = false;
        prm.dstHighHalf = false;
        for (uint32_t i = 0; i < 16; ++i) srcList[i] = inAddr + i * 32;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t colBase = outAddr + i * (m * 4);
            dstList[2 * i] = colBase;
            dstList[2 * i + 1] = colBase + 32;
        }
        TransDataTo5HD<uint32_t>(dstList, srcList, prm);
        PipeBarrier<PIPE_V>();
    }
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)(y + pos), (__ubuf__ uint8_t*)outAddr,
                             0, 1, n * run, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

__aicore__ inline bool TryRawRect5HD(GM_ADDR x, GM_ADDR y, const CTDCompact& p)
{
    if (!p.totalBytes || p.axisCount < 2 || p.tileBytes < 32768U) return false;
    const uint32_t run = static_cast<uint32_t>(p.runBytes);
    if (!IsByteRun(run) && run != 2 && run != 4) return false;
    const uint32_t d = p.axisCount - 1;
    if (p.srcStride[d - 1] != run) return false;
    if ((reinterpret_cast<uint64_t>(y) % run) != 0U) return false;
    const uint64_t rows = p.extent[d], rowBytes = rows * run;
    if (rows < 16 || rowBytes > UINT32_MAX || p.srcStride[d] < run || p.srcStride[d] - run > UINT32_MAX) return false;
    uint64_t begin = 0, end = p.totalBytes;
    if (p.blockCount > 1) {
        const uint64_t bias = reinterpret_cast<uint64_t>(y) % 512;
        const uint64_t groups = (end + bias + 511) / 512;
        const uint32_t id = GetBlockIdx(), cores = p.blockCount;
        const uint64_t extra = groups % cores, base = groups / cores;
        const uint64_t first = id * base + Minimum(id, extra);
        begin = id == 0 ? 0 : first * 512 - bias;
        if (id + 1 < cores) end = (first + base + (id < extra)) * 512 - bias;
    }
    if (begin >= end) return true;
    const uint64_t firstFull = begin / rowBytes + (begin % rowBytes != 0);
    if (end / rowBytes <= firstFull) return false;
    const uint64_t wholeInit = Minimum(p.extent[d - 1], end / rowBytes - firstFull);
    uint32_t rectW = 0, rectH = 0, colsMax = 0;
    for (uint32_t w = 256; w >= 32 && !colsMax; w /= 2) {
        const uint32_t minCols = w == 32 ? 1U : static_cast<uint32_t>(3 * w / (4 * run));
        if (wholeInit < minCols) continue;
        for (uint32_t h = 256; h >= 32; h /= 2) {
            const uint32_t size = h * w;
            if (h > (rows < 32 ? 32 : rows) || 256U + 4U * size > 192768U) continue;
            colsMax = w / run;
            rectH = h;
            rectW = w;
            break;
        }
    }
    if (!colsMax) return false;
    const uint32_t size = rectH * rectW;
    const uint32_t tailLimit = size / 32;
    const uint32_t srcGap = static_cast<uint32_t>(p.srcStride[d] - run);
    const uint64_t in0 = 256U, in1 = 256U + size;
    const uint64_t out0 = 256U + 2U * size, out1 = 256U + 3U * size;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    uint32_t slot = 0;
    uint64_t coord[16];
    uint64_t src = 0;
    uint64_t pos = begin;
    while (pos < end) {
        const uint64_t left = end - pos, inside = pos % rowBytes;
        const uint64_t col = (pos / rowBytes) % p.extent[d - 1];
        const uint64_t whole = Minimum(left / rowBytes, p.extent[d - 1] - col);
        if (!inside && whole >= 1) {
            const uint32_t cols = static_cast<uint32_t>(Minimum(whole, colsMax));
            RawNLastLocate(p, pos / run, coord, src);
            for (uint64_t r = 0; r < rows; r += rectH) {
                const uint32_t h = static_cast<uint32_t>(Minimum(rectH, rows - r));
                if (slot == 0) {
                    RawBandStep<EVENT_ID0>(x, y, src, pos, r, h, rows, p.srcStride[d], cols,
                                           run, rectW, rectH, in0, out0);
                } else {
                    RawBandStep<EVENT_ID1>(x, y, src, pos, r, h, rows, p.srcStride[d], cols,
                                           run, rectW, rectH, in1, out1);
                }
                slot ^= 1U;
            }
            pos += cols * rowBytes;
        } else {
            uint64_t rem = inside ? Minimum(left, rowBytes - inside) : (whole ? whole * rowBytes : left);
            RawNLastLocate(p, pos / run, coord, src);
            while (rem) {
                const uint32_t n = static_cast<uint32_t>(Minimum(rem / run, tailLimit));
                if (slot == 0) {
                    RawRectTailStep<EVENT_ID0>(x, y, src, pos, n, run, srcGap, in0, out0);
                } else {
                    RawRectTailStep<EVENT_ID1>(x, y, src, pos, n, run, srcGap, in1, out1);
                }
                slot ^= 1U;
                pos += uint64_t(n) * run;
                rem -= uint64_t(n) * run;
                RawNLastAdvance(p, coord, src, d, n);
            }
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
#endif

__aicore__ inline void BatchGather(GM_ADDR x, GM_ADDR y, const CTDSmall& p)
{
    const uint32_t batches = p.ubStride, id = GetBlockIdx();
    if (id >= batches) return;
    const bool aligned = (reinterpret_cast<uint64_t>(y) & 511U) == 0U;
    if (!aligned && id) return;
    const uint32_t amount = aligned ? 1U : p.groups;
    if (!amount) return;
    const uint32_t first = aligned ? id : 0U, stop = aligned ? id + 1 : batches;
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
    bool indexed = false;
    for (uint32_t batch = first; batch < stop; batch += amount) {
        const uint32_t active = static_cast<uint32_t>(Minimum(amount, stop - batch));
        const uint32_t bytes = active * p.total;
        const uint64_t offset = uint64_t(batch) * p.total;
        auto a = input.AllocTensor<uint8_t>();
        DataCopyPad(a, src[offset], DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        input.EnQue(a);
        if (!indexed) {
            auto index = table.Get<int32_t>();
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
            indexed = true;
        }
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
    if constexpr (schMode == CTD_SMALL) {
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
            ByteGather(x, y, data);
        }
    } else if constexpr (schMode == CTD_GRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);
        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {
            RunCompactFallback(x, y, data.plan);
        } else {
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
            const uint32_t run = static_cast<uint32_t>(data.plan.runBytes);
            if (IsByteRun(run) || run == 2 || (run == 4 && data.grid.span >= 16)) {
                RawGrid5HD(x, y, data.plan, data.grid);
            } else {
                GridTranspose(x, y, data.plan, data.grid);
            }
#else
            GridTranspose(x, y, data.plan, data.grid);
#endif
        }
    } else if constexpr (schMode == CTD_COMPACT) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        if (!TryRawRect5HD(x, y, data)) {
            ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
            op.Init(x, y, &data);
            op.Process();
        }
#else
        ConfusionTransposeD<CTD_COMPACT, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
#endif
    } else if constexpr (schMode == CTD_NLAST) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        RawNLast<false>(x, y, data);
#else
        ConfusionTransposeD<CTD_NLAST, CTDCompact> op;
        op.Init(x, y, &data);
        op.Process();
#endif
    } else if constexpr (schMode == CTD_SPANS) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        RawNLast<true>(x, y, data);
#else
        ConfusionTransposeD<CTD_SPANS, ConfusionTransposeDTilingData> op;
        op.Init(x, y, &data);
        op.Process();
#endif
    } else {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
        DispatchStrided(x, y, data);
    }
}
