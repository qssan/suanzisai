#include "confusion_transpose_d.h"

namespace NsConfusionTransposeD {
__aicore__ inline uint32_t WordBytes(uint32_t run)
{
    return run == 1 ? 1 : (run % 4 == 0 ? 4 : 2);
}

struct Grid {
    uint32_t span, width, rows, inner, planes, jobs, step, depth, tableRows, pack;
};

__aicore__ inline uint32_t Budget(const CTDCompact& p)
{
    return p.tileBytes * p.slots;
}

__aicore__ inline uint32_t Budget(const ConfusionTransposeDTilingData& p)
{
    return p.tileBytes;
}

// span consecutive output runs form one GM segment. width adjacent input runs form one input line.
template<class Plan>
__aicore__ inline bool SelectGrid(const Plan& p, GM_ADDR y, Grid& g)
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
        if (block % 32 || step % block || (run == 1 && span % 32)) continue;
        // One core owns all writes to a shared 512-byte output region.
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
        const uint32_t tableBytes = run == 1 ? 0 : span * lanes * 4;
        // Cap the table independently of tile width. A second Gather can reuse it with a new base.
        const uint32_t full = budget / (2 * block + tableBytes);
        if (run == 1 || full <= maxTableRows) {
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
    if (run % 4 == 0)
        Gather(dst.ReinterpretCast<uint32_t>(), src.ReinterpretCast<uint32_t>(), index, base, bytes / 4);
    else
        Gather(dst.ReinterpretCast<uint16_t>(), src.ReinterpretCast<uint16_t>(), index, base, bytes / 2);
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
    if (run != 1) {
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
            if (run == 1) {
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

__aicore__ inline uint32_t SmallTileRows(const CTDSmall& t, uint32_t rows, uint32_t cols)
{
    if (t.run < 2 || t.run >= 32 || t.run % 2 || t.lines < 5 || uint64_t(t.groups) * cols > 4095U) return 0;
    const uint32_t word = WordBytes(t.run);
    uint32_t height = rows;
    if (rows % 8) {
        if (rows > 64) return 0;
        const uint32_t align = t.run % 4 ? 16 : 8;
        height = (rows + align - 1) / align * align;
    }
    const uint32_t outBytes = height * cols * t.groups * t.run;
    return Align32(t.total) + Align32(outBytes) + Align32(outBytes / word * 4) <= t.tile ? height : 0;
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


__aicore__ inline uint32_t FlatBudget(const CTDCompact& p)
{
    return p.tileBytes * p.slots;
}

__aicore__ inline uint32_t FlatBudget(const ConfusionTransposeDTilingData& p)
{
    const uint64_t extent = p.axisCount ? p.extent[p.axisCount - 1] : 1;
    const uint64_t padded = (p.runBytes + 31) / 32 * 32;
    // This is the existing host QueueSlots reservation for the full tiling ABI.
    const uint32_t slots = p.tileBytes == 32 ? 1 : (padded <= 32768 / Minimum(extent, 4095) ? 4 : 2);
    return p.tileBytes * slots;
}

// Exact byte-offset tables for a full small tensor. Each output run has a
// 32-byte UB pitch so every vector table append and DMA source is aligned.
__aicore__ inline uint32_t FlatGatherBytes(uint32_t total, uint32_t run)
{
    if (total < 128 || total > 16384 || run < 2 || run % 2 || total % run) return 0;
    const uint32_t count = total / run;
    if (count > 4095) return 0;
    const uint32_t word = WordBytes(run);
    const uint32_t output = count * Align32(run);
    return Align32(total) + output + output / word * sizeof(uint32_t);
}

__aicore__ inline void RunOffsets(TPipe& pipe, LocalTensor<int32_t> index, uint32_t run)
{
    const uint32_t word = WordBytes(run), unit = 32 / word;
    const uint32_t full = run / 32, tail = run % 32;
    if (full) {
        for (uint32_t i = 0; i < unit; ++i) index.SetValue(i, static_cast<int32_t>(i * word));
    }
    if (tail) {
        for (uint32_t i = 0; i < unit; ++i) {
            const uint32_t offset = i * word < tail ? full * 32 + i * word : 0;
            index.SetValue(full * unit + i, static_cast<int32_t>(offset));
        }
    }
    const auto event = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    if (full > 1) RepeatOffsets(index, unit, full, 32);
}

template<class Plan>
__aicore__ inline void FlatGather(GM_ADDR x, GM_ADDR y, const Plan& p)
{
    // All writes belong to one core, including non-512-byte-aligned output.
    if (GetBlockIdx() != 0) return;
    const uint32_t total = static_cast<uint32_t>(p.totalBytes);
    const uint32_t run = static_cast<uint32_t>(p.runBytes);
    const uint32_t pitch = Align32(run), word = WordBytes(run), count = total / run;
    const uint32_t outputBytes = count * pitch;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> lut;
    pipe.InitBuffer(input, 1, Align32(total));
    pipe.InitBuffer(output, 1, outputBytes);
    pipe.InitBuffer(lut, outputBytes / word * sizeof(uint32_t));
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, total);
    dst.SetGlobalBuffer(y, total);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const DataCopyExtParams read{1, total, 0, 0, 0};
    auto a = input.AllocTensor<uint8_t>();
    DataCopyPad(a, src, read, pad);
    input.EnQue(a);
    auto index = lut.Get<int32_t>();
    RunOffsets(pipe, index, run);
    uint32_t entries = pitch / word;
    for (uint32_t d = p.axisCount; d > 0; --d) {
        const uint32_t extent = static_cast<uint32_t>(p.extent[d - 1]);
        RepeatOffsets(index, entries, extent, static_cast<uint32_t>(p.srcStride[d - 1]));
        entries *= extent;
    }
    a = input.DeQue<uint8_t>();
    auto b = output.AllocTensor<uint8_t>();
    Reorder(b, a, lut.Get<uint32_t>(), run, outputBytes);
    output.EnQue(b);
    input.FreeTensor(a);
    b = output.DeQue<uint8_t>();
    const bool dense = run == pitch;
    const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1U : count),
                                  dense ? total : run, 0, 0, 0};
    DataCopyPad(dst, b, write);
    output.FreeTensor(b);
}

__aicore__ inline bool SmallFlatGather(GM_ADDR x, GM_ADDR y, const CTDSmall& t,
                                       uint32_t rows, uint32_t cols)
{
    const uint32_t needed = FlatGatherBytes(t.total, t.run);
    if (!needed || needed > t.tile) return false;
    CTDCompact p{};
    p.totalBytes = t.total;
    p.runBytes = t.run;
    p.axisCount = 3;
    p.extent[0] = t.groups;
    p.extent[1] = cols;
    p.extent[2] = rows;
    p.srcStride[0] = rows * cols * t.run;
    p.srcStride[1] = t.run;
    p.srcStride[2] = cols * t.run;
    FlatGather(x, y, p);
    return true;
}

template<uint32_t mode, class Plan>
__aicore__ inline void Dispatch(GM_ADDR x, GM_ADDR y, const Plan& p)
{
    const uint32_t needed = p.totalBytes <= 16384
        ? FlatGatherBytes(static_cast<uint32_t>(p.totalBytes), static_cast<uint32_t>(p.runBytes)) : 0;
    if (needed && needed <= FlatBudget(p) && needed <= 188U * 1024U &&
        (p.axisCount >= 3 || (p.axisCount >= 2 && p.runBytes >= 32))) {
        FlatGather(x, y, p);
        return;
    }
    Grid grid{};
    if (SelectGrid(p, y, grid)) {
        GridTranspose(x, y, p, grid);
    } else {
        ConfusionTransposeD<mode, Plan> op;
        op.Init(x, y, &p);
        op.Process();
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
    if constexpr (schMode == CTD_SMALL) {
        GET_TILING_DATA_WITH_STRUCT(CTDSmall, data, tiling);
        if (!data.total) return;
        const uint32_t rows = data.srcGap ? data.blocks : data.lines;
        const uint32_t cols = data.srcGap ? data.lines : data.blocks;
        const uint32_t height = SmallTileRows(data, rows, cols);
        if (height) {
            SmallGather(x, y, data, rows, cols, height);
        } else if (SmallFlatGather(x, y, data, rows, cols)) {
            return;
        } else if (data.groups > data.blocks) {
            SmallBatches(x, y, data);
        } else {
            SmallTranspose(x, y, data);
        }
    } else if constexpr (schMode == CTD_COMPACT) {
        GET_TILING_DATA_WITH_STRUCT(CTDCompact, data, tiling);
        Dispatch<schMode>(x, y, data);
    } else {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
        Dispatch<schMode>(x, y, data);
    }
}
