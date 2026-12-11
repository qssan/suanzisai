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
__aicore__ inline void ByteGrid(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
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
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<TPosition::VECCALC> lut;
    pipe.InitBuffer(in, g.depth, size);
    pipe.InitBuffer(out, g.depth, size);
    if (!IsByteRun(run)) {
        pipe.InitBuffer(lut, g.tableRows * block / word * 4);
        MakeOffsets(pipe, lut.Get<int32_t>(), g.span, g.tableRows, run, pitch, 1);
    }
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, p.totalBytes);
    dst.SetGlobalBuffer(y, p.totalBytes);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    for (uint64_t j = id; j < g.jobs; j += p.blockCount) {
        const uint32_t job = static_cast<uint32_t>(j), above = job / groupsBelow;
        const uint32_t r = (above % g.planes) * g.width;
        const uint32_t active = static_cast<uint32_t>(Minimum(g.width, g.rows - r));
        const uint32_t base = (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;
        for (uint32_t part = 0; part < g.pack; ++part) {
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
            a = in.DeQue<uint8_t>();
            auto b = out.AllocTensor<uint8_t>();
            if (IsByteRun(run)) {
                ByteGrid(b, a, g.span, pitch, active);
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
            DataCopyPad(dst[dstAt], b, write);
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
                                      uint32_t run, uint32_t rows, uint32_t stride)
{
    const uint32_t word = WordBytes(run), lanes = run / word;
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
    auto index=table.Get<int32_t>();FlatRowOffsets(pipe,index,run,p.extent[last],p.srcStride[last]);
    uint32_t entries=pitch/word;
    for(uint32_t d=last;d>0;--d){RepeatOffsets(index,entries,p.extent[d-1],p.srcStride[d-1]);entries*=p.extent[d-1];}
    a=input.DeQue<uint8_t>();auto b=output.AllocTensor<uint8_t>();Reorder(b,a,table.Get<uint32_t>(),run,outBytes);output.EnQue(b);input.FreeTensor(a);b=output.DeQue<uint8_t>();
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
    input.EnQue(a); a = input.DeQue<uint8_t>();
    auto wide = widened.Get<half>();
    Cast(wide, a, RoundMode::CAST_NONE, total);
    PipeBarrier<PIPE_V>();
    auto index = table.Get<int32_t>();
    if (p.kind == 2) {
        for (uint32_t i = 0; i < p.seedWords; ++i) {
            uint32_t linear = i / p.runBytes, offset = i % p.runBytes;
            for (uint32_t d = p.rank; d && linear; --d) {
                offset += (linear % p.extent[d - 1]) * p.srcStride[d - 1];
                linear /= p.extent[d - 1];
            }
            index.SetValue(i, static_cast<int32_t>(2 * offset));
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
        for (uint32_t start = 0; start < total; start += scratchWords) {
            const uint32_t n = static_cast<uint32_t>(Minimum(scratchWords, total - start));
            CreateVecIndex(index[start], static_cast<int32_t>(start), n);
            CreateVecIndex(pos, static_cast<float>(static_cast<int32_t>(start)) + 0.5f, n);
            PipeBarrier<PIPE_V>();
            Muls(index[start], index[start], 2, n); PipeBarrier<PIPE_V>();
            for (uint32_t d = 0; d < p.axisCount; ++d) {
                Muls(q, pos, p.inverse[d], n); PipeBarrier<PIPE_V>();
                Cast(iq, q, RoundMode::CAST_FLOOR, n); PipeBarrier<PIPE_V>();
                Muls(iq, iq, p.coefficient[d], n); PipeBarrier<PIPE_V>();
                Add(index[start], index[start], iq, n); PipeBarrier<PIPE_V>();
            }
        }
    }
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

__aicore__ inline void RawSeedGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    // This checks Host/LUT semantics only; it does not simulate raw instructions.
    FlatSeedGather(x, y, p);
#else
    const uint32_t total = p.totalBytes;
    if (total < 8192 || total > 16384 || p.runBytes != 32) return;
    const uint32_t capacity = Align32(total), lanes = 8;
    constexpr uint32_t base = 256;
    auto in = (__ubuf__ uint8_t*)(uint64_t(base));
    auto out = (__ubuf__ uint8_t*)(uint64_t(base + capacity));
    auto index = (__ubuf__ int32_t*)(uint64_t(base + 2 * capacity));
    copy_gm_to_ubuf_align_b8(in, (__gm__ uint8_t*)x, 0, 1, total, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // A complete contiguous feature is an aligned seed: no scalar div/mod.
    for (uint32_t i = 0; i < lanes; ++i) index[i] = static_cast<int32_t>(i * 4);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    uint32_t entries = lanes;
    for (uint32_t d = p.rank; d > 0; --d) {
        RawRepeat(index, entries, p.extent[d - 1], p.srcStride[d - 1]); entries *= p.extent[d - 1];
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawGather<uint32_t>(out, in, index, total);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)y, out, 0, 1, total, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#endif
}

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
                    index.SetValue(at++, static_cast<int32_t>(from));
                    if (lanes == 2) index.SetValue(at++, static_cast<int32_t>(from + word));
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
        Reorder(b, a, table.Get<uint32_t>(), p.run, bytes);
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
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 7", CTDCompact);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 6", CTDGrid);
    if constexpr (schMode == CTD_SMALL) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
        if (!data.total) return;
        if (data.groups > data.blocks) {
            SmallBatches(x, y, data);
        } else {
            SmallTranspose(x, y, data);
        }
    } else if constexpr (schMode == CTD_SMALL_GATHER) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
        if (!data.total) return;
        const uint32_t rows = data.srcGap ? data.blocks : data.lines;
        const uint32_t cols = data.srcGap ? data.lines : data.blocks;
        SmallGather(x, y, data, rows, cols, SmallGatherAlignedRows(data.run, rows));
    } else if constexpr (schMode == CTD_RAW) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
        RawSeedGather(x, y, data);
    } else if constexpr (schMode == CTD_BATCH) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
        BatchGather(x, y, data);
    } else if constexpr (schMode == CTD_ROW) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling); FlatRowGather(x,y,data);
    } else if constexpr (schMode == CTD_SEED || schMode == CTD_TINY) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling); FlatSeedGather(x,y,data);
    } else if constexpr (schMode == CTD_FLAT) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
        FlatGather(x, y, data);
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
            GridTranspose(x, y, data.plan, data.grid);
        }
    } else if constexpr (schMode == CTD_COMPACT || schMode == CTD_NLAST) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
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

