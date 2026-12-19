#ifndef CONFUSION_TRANSPOSE_D_H
#define CONFUSION_TRANSPOSE_D_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {
using namespace AscendC;

// The standalone mock has no DTYPE_X and tests runtime dtypes in one binary.
// Every native CANN specialization supplies the actual input element type.
#ifdef DTYPE_X
constexpr uint32_t kPayloadBytes = sizeof(DTYPE_X);
#else
constexpr uint32_t kPayloadBytes = 0;
#endif

__aicore__ inline bool IsByteRun(uint64_t run)
{
    if constexpr (kPayloadBytes >= 2) return false;
    return run == 1;
}

__aicore__ inline uint32_t PackedWord(uint32_t run)
{
    if constexpr (kPayloadBytes >= 4) return 4;
    return run % 4 == 0 ? 4 : 2;
}

__aicore__ inline uint64_t Minimum(uint64_t a, uint64_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t Align32(uint32_t n) { return (n + 31U) / 32U * 32U; }

// The host has already selected the two DMA strides for each plane.
__aicore__ inline void SmallTranspose(GM_ADDR x, GM_ADDR y, const CTDSmall& t)
{
    if (!t.total) return;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, t.total);
    dst.SetGlobalBuffer(y, t.total);
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, t.tile);
    auto tile = q.AllocTensor<uint8_t>();
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const DataCopyExtParams read{t.blocks, t.run, t.srcGap, t.ubStride, 0};
    const uint32_t runs = uint32_t(t.lines) * t.blocks, pitch = Align32(t.run);
    uint32_t gm = 0, ub = 0;
    for (uint32_t g = 0; g < t.groups; ++g) {
        for (uint32_t i = 0; i < t.lines; ++i) DataCopyPad(tile[ub + i * t.ubLine], src[gm + i * t.srcLine], read, pad);
        gm += runs * t.run;
        ub += runs * pitch;
    }
    q.EnQue(tile);
    auto ready = q.DeQue<uint8_t>();
    const bool dense = pitch == t.run;
    const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1U : t.groups * runs), dense ? t.total : t.run, 0, 0, 0};
    DataCopyPad(dst, ready, write);
    q.FreeTensor(ready);
}

template<uint32_t schMode, class Plan = ConfusionTransposeDTilingData>
class ConfusionTransposeD {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const Plan* plan)
    {
        p_ = plan;
        if (!p_->totalBytes) return;
        x_.SetGlobalBuffer(x, p_->totalBytes);
        y_.SetGlobalBuffer(y, p_->totalBytes);
        end_ = p_->totalBytes;
        if (p_->blockCount > 1) {
            const uint64_t bias = reinterpret_cast<uint64_t>(y) % 512;
            const uint64_t groups = (end_ + bias + 511) / 512;
            const uint32_t id = GetBlockIdx(), cores = p_->blockCount;
            const uint64_t extra = groups % cores, base = groups / cores;
            const uint64_t first = id * base + Minimum(id, extra);
            begin_ = id == 0 ? 0 : first * 512 - bias;
            if (id + 1 < cores) end_ = (first + base + (id < extra)) * 512 - bias;
        }
        copyBytes_ = p_->tileBytes;
        const uint64_t padded = (uint64_t(p_->runBytes) + 31) / 32 * 32;
        if constexpr (schMode == CTD_COMPACT || schMode == CTD_NLAST) {
            slots_ = p_->slots;
            wholeRuns_ = p_->packedRuns;
        } else {
            const uint64_t extent = p_->axisCount ? p_->extent[p_->axisCount - 1] : 1;
            slots_ = copyBytes_ == 32 ? 1 : (padded <= 32768 / Minimum(extent, 4095) ? 4 : 2);
        }
        if constexpr (schMode != CTD_SPANS && schMode != CTD_NLAST) {
            if (p_->axisCount >= 2) ConfigureRect();
            if (!cols_ && wholeRuns_) {
                copyBytes_ = static_cast<uint32_t>(wholeRuns_ * padded);
                slots_ = 1;
            }
        }
        if (!p_->axisCount && end_ - begin_ <= copyBytes_) slots_ = 1;
        if constexpr (schMode == CTD_NLAST || schMode == CTD_SPANS) {
            if (slots_ >= 2 && end_ - begin_ > copyBytes_) {
                pipe_.InitBuffer(copy_, 1, copyBytes_);
                pipe_.InitBuffer(copy1_, 1, copyBytes_);
                dualCopy_ = true;
            } else {
                pipe_.InitBuffer(copy_, 1, copyBytes_);
            }
        } else {
            pipe_.InitBuffer(copy_, slots_, copyBytes_);
        }
    }

    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        if (!p_->axisCount) {
            CopySpan(begin_, begin_, end_ - begin_);
            return;
        }
        if constexpr (schMode != CTD_SPANS && schMode != CTD_NLAST) {
            if (cols_) { RectRange(); return; }
            if (wholeRuns_) {
                const uint32_t run = static_cast<uint32_t>(p_->runBytes);
                Locate(0);
                Pack(0, wholeRuns_, run, Align32(run));
                return;
            }
        }
        CopyRange(begin_, end_);
    }

private:
    __aicore__ inline void Locate(uint64_t index)
    {
        src_ = 0;
        if (index == 0) {
            for (uint32_t d = 0; d < p_->axisCount; ++d) coord_[d] = 0;
            return;
        }
        for (uint32_t i = p_->axisCount; i > 0; --i) {
            const uint32_t d = i - 1;
            coord_[d] = index % p_->extent[d];
            index /= p_->extent[d];
            src_ += coord_[d] * p_->srcStride[d];
        }
    }

    // The caller advances by at most the remaining length on axis d.
    __aicore__ inline void Advance(uint32_t d, uint32_t n)
    {
        for (;;) {
            if (n < p_->extent[d] - coord_[d]) {
                coord_[d] += n;
                src_ += static_cast<uint64_t>(n) * p_->srcStride[d];
                return;
            }
            src_ -= coord_[d] * p_->srcStride[d];
            coord_[d] = 0;
            if (d == 0) return;
            --d;
            n = 1;
        }
    }

    __aicore__ inline void IssueSpanTo(TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& q,
                                       uint64_t src, uint32_t n, const DataCopyPadExtParams<uint8_t>& pad)
    {
        const DataCopyExtParams one{1, n, 0, 0, 0};
        auto tile = q.AllocTensor<uint8_t>();
        DataCopyPad(tile, x_[src], one, pad);
        q.EnQue(tile);
    }

    __aicore__ inline void DrainSpanFrom(TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& q,
                                         uint64_t dst, uint32_t n)
    {
        const DataCopyExtParams one{1, n, 0, 0, 0};
        auto ready = q.DeQue<uint8_t>();
        DataCopyPad(y_[dst], ready, one);
        q.FreeTensor(ready);
    }

    __aicore__ inline void CopySpan(uint64_t src, uint64_t dst, uint64_t bytes)
    {
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        if constexpr (schMode == CTD_NLAST || schMode == CTD_SPANS) {
            if (dualCopy_ && bytes > copyBytes_) {
                bool pending = false;
                uint32_t slot = 0;
                uint64_t pDst = 0;
                uint32_t pLen = 0;
                while (bytes) {
                    const uint32_t n = static_cast<uint32_t>(Minimum(bytes, copyBytes_));
                    if (slot == 0) IssueSpanTo(copy_, src, n, pad);
                    else IssueSpanTo(copy1_, src, n, pad);
                    if (pending) {
                        if (slot == 0) DrainSpanFrom(copy1_, pDst, pLen);
                        else DrainSpanFrom(copy_, pDst, pLen);
                    }
                    pDst = dst;
                    pLen = n;
                    pending = true;
                    slot ^= 1U;
                    src += n;
                    dst += n;
                    bytes -= n;
                }
                if (pending) {
                    if (slot == 0) DrainSpanFrom(copy1_, pDst, pLen);
                    else DrainSpanFrom(copy_, pDst, pLen);
                }
                return;
            }
        }
        while (bytes) {
            const uint32_t n = static_cast<uint32_t>(Minimum(bytes, copyBytes_));
            IssueSpanTo(copy_, src, n, pad);
            DrainSpanFrom(copy_, dst, n);
            src += n;
            dst += n;
            bytes -= n;
        }
    }

    __aicore__ inline void IssuePackTo(TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& q,
                                       uint32_t count, uint32_t run, uint32_t pitch)
    {
        const uint32_t d = p_->axisCount - 1;
        const uint64_t rows = p_->extent[d];
        const uint32_t gap = static_cast<uint32_t>(p_->srcStride[d] - run);
        const uint64_t colStride = d ? p_->srcStride[d - 1] : 0;
        const bool canBatchCols = colStride >= run && colStride <= p_->srcStride[d] &&
                                  colStride - run <= UINT32_MAX;
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        auto tile = q.AllocTensor<uint8_t>();
        uint32_t used = 0;
        while (used < count) {
            if (canBatchCols && coord_[d] == 0 && rows < count - used) {
                const uint32_t cols = static_cast<uint32_t>(Minimum((count - used) / rows,
                                               p_->extent[d - 1] - coord_[d - 1]));
                if (cols > rows) {
                    const uint32_t r = static_cast<uint32_t>(rows);
                    const DataCopyExtParams read{static_cast<uint16_t>(cols), run,
                                                 static_cast<uint32_t>(colStride - run),
                                                 (r - 1) * (pitch / 32), 0};
                    for (uint32_t j = 0; j < r; ++j) {
                        DataCopyPad(tile[(used + j) * pitch], x_[src_ + j * p_->srcStride[d]], read, pad);
                    }
                    Advance(d - 1, cols);
                    used += r * cols;
                    continue;
                }
            }
            const uint32_t n = static_cast<uint32_t>(Minimum(count - used, rows - coord_[d]));
            const DataCopyExtParams read{static_cast<uint16_t>(n), run, gap, 0, 0};
            DataCopyPad(tile[used * pitch], x_[src_], read, pad);
            Advance(d, n);
            used += n;
        }
        q.EnQue(tile);
    }

    __aicore__ inline void DrainPackFrom(TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& q,
                                         uint64_t dst, uint32_t count, uint32_t run, uint32_t pitch)
    {
        auto ready = q.DeQue<uint8_t>();
        const bool dense = run == pitch;
        const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1 : count), dense ? count * run : run, 0, 0, 0};
        DataCopyPad(y_[dst], ready, write);
        q.FreeTensor(ready);
    }

    // Assemble complete output runs in padded UB slots, then drain the tile once.
    __aicore__ inline void Pack(uint64_t dst, uint32_t count, uint32_t run, uint32_t pitch)
    {
        IssuePackTo(copy_, count, run, pitch);
        DrainPackFrom(copy_, dst, count, run, pitch);
    }

    __aicore__ inline void CopyRange(uint64_t pos, uint64_t stop)
    {
        const uint64_t run = p_->runBytes;
        const uint32_t d = p_->axisCount - 1;
        Locate(pos / run);
        uint64_t inside = pos % run;
        uint32_t capacity = 0, pitch = 0;
        if constexpr (schMode != CTD_SPANS) {
            if (p_->batchRuns > 1 && run <= copyBytes_) {
                pitch = Align32(static_cast<uint32_t>(run));
                capacity = static_cast<uint32_t>(Minimum(4095, copyBytes_ / pitch));
            }
        }
        bool pending = false;
        uint32_t activeSlot = 0;
        uint64_t pendingDst = 0;
        uint32_t pendingCount = 0;
        while (pos < stop) {
            const uint64_t left = stop - pos;
            if (capacity && !inside && left >= run) {
                const uint64_t available = left / run;
                uint32_t n = static_cast<uint32_t>(Minimum(available, capacity));
                const uint64_t rows = p_->extent[d], head = rows - coord_[d];
                if (n < available && n > head) n -= static_cast<uint32_t>((n - head) % rows);
                if constexpr (schMode == CTD_NLAST) {
                    if (dualCopy_) {
                        if (activeSlot == 0) IssuePackTo(copy_, n, static_cast<uint32_t>(run), pitch);
                        else IssuePackTo(copy1_, n, static_cast<uint32_t>(run), pitch);
                        if (pending) {
                            if (activeSlot == 0) DrainPackFrom(copy1_, pendingDst, pendingCount, static_cast<uint32_t>(run), pitch);
                            else DrainPackFrom(copy_, pendingDst, pendingCount, static_cast<uint32_t>(run), pitch);
                        }
                        pendingDst = pos;
                        pendingCount = n;
                        pending = true;
                        activeSlot ^= 1U;
                    } else {
                        Pack(pos, n, static_cast<uint32_t>(run), pitch);
                    }
                } else {
                    Pack(pos, n, static_cast<uint32_t>(run), pitch);
                }
                pos += n * run;
            } else {
                if constexpr (schMode == CTD_NLAST) {
                    if (pending) {
                        if (activeSlot == 0) DrainPackFrom(copy1_, pendingDst, pendingCount, static_cast<uint32_t>(run), pitch);
                        else DrainPackFrom(copy_, pendingDst, pendingCount, static_cast<uint32_t>(run), pitch);
                        pending = false;
                    }
                }
                const uint64_t n = Minimum(left, run - inside);
                CopySpan(src_ + inside, pos, n);
                pos += n;
                inside = 0;
                if (pos < stop) Advance(d, 1);
            }
        }
        if constexpr (schMode == CTD_NLAST) {
            if (pending) {
                if (activeSlot == 0) DrainPackFrom(copy1_, pendingDst, pendingCount, static_cast<uint32_t>(run), pitch);
                else DrainPackFrom(copy_, pendingDst, pendingCount, static_cast<uint32_t>(run), pitch);
            }
        }
    }

    __aicore__ inline void ConfigureRect()
    {
        const uint32_t d = p_->axisCount - 1;
        const uint64_t run = p_->runBytes;
        if ((run != 1 && run != 2 && run != 4 && run != 8) || p_->srcStride[d - 1] != run) return;
        const uint64_t rows = p_->extent[d], row = rows * run;
        if (rows < 16 || row > UINT32_MAX || p_->srcStride[d] < run || p_->srcStride[d] - run > UINT32_MAX) return;
        const uint64_t firstFull = begin_ / row + (begin_ % row != 0);
        if (end_ / row <= firstFull) return;
        const uint64_t whole = Minimum(p_->extent[d - 1], end_ / row - firstFull);
        const uint32_t word = kPayloadBytes >= 4 ? 4 : (run == 2 ? 2 : 4), budget = slots_ * copyBytes_;
        for (uint32_t w = 256; w >= 32; w /= 2) {
            const uint32_t minCols = w == 32 ? 1U : static_cast<uint32_t>(3 * w / (4 * run));
            if (whole < minCols) continue;
            for (uint32_t h = 256; h >= 32; h /= 2) {
                const uint32_t size = h * w;
                const uint32_t indexBytes = (IsByteRun(run) || run == 2 || run == 4) ? 0 : size / word * sizeof(uint32_t);
                const uint32_t reserved = 4 * size + indexBytes;
                if (h > (rows < 32 ? 32 : rows) || budget < reserved + slots_ * 1024) continue;
                cols_ = static_cast<uint32_t>(w / run);
                rectRows_ = h;
                rectWidth_ = w;
                copyBytes_ = (budget - reserved) / slots_ / 32 * 32;
                pipe_.InitBuffer(in_, 2, size);
                pipe_.InitBuffer(out_, 2, size);
                if (indexBytes) pipe_.InitBuffer(index_, indexBytes);
                return;
            }
        }
    }

    // Expand one column of byte offsets into a fixed lookup table for this core.
    __aicore__ inline void BuildIndex()
    {
        auto index = index_.Get<int32_t>();
        const uint32_t run = static_cast<uint32_t>(p_->runBytes), word = kPayloadBytes >= 4 ? 4 : (run == 2 ? 2 : 4);
        const uint32_t lanes = run / word, perCol = rectRows_ * lanes;
        for (uint32_t i = 0; i < 8; ++i) {
            index.SetValue(i, static_cast<int32_t>(i / lanes * rectWidth_ + i % lanes * word));
        }
        auto event = pipe_.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        for (uint32_t n = 8; n < perCol; n *= 2) {
            Adds(index[n], index, static_cast<int32_t>(n / lanes * rectWidth_), static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t c = 1; c < cols_; c *= 2) {
            Adds(index[c * perCol], index, static_cast<int32_t>(c * run), static_cast<int32_t>(c * perCol));
            PipeBarrier<PIPE_V>();
        }
    }

    // Each call transposes 16 bytes from 16 rows; four half-block combinations cover 32 x 32.
    __aicore__ inline void ByteTile(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src, uint32_t h, uint32_t width)
    {
        const uint32_t reps = h / 32;
        const uint64_t srcBase = (uint64_t)src.GetPhyAddr();
        const uint64_t dstBase = (uint64_t)dst.GetPhyAddr();
        uint64_t srcList[16], dstList[16];
        TransDataTo5HDParams p;
        p.repeatTimes = static_cast<uint8_t>(reps);
        p.srcRepStride = reps > 1 ? rectWidth_ : 0;
        p.dstRepStride = reps > 1 ? 1 : 0;
        for (uint32_t c = 0; c < width; c += 32) {
            for (uint32_t a = 0; a < 2; ++a) {
                p.dstHighHalf = a != 0;
                for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + (16 * a + i) * rectWidth_ + c;
                for (uint32_t b = 0; b < 2; ++b) {
                    p.srcHighHalf = b != 0;
                    for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c + 16 * b + i) * rectRows_;
                    TransDataTo5HD<uint8_t>(dstList, srcList, p);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void HalfTile(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src, uint32_t h, uint32_t cols)
    {
        const uint32_t reps = h / 16;
        const uint64_t srcBase = (uint64_t)src.GetPhyAddr();
        const uint64_t dstBase = (uint64_t)dst.GetPhyAddr();
        uint64_t srcList[16], dstList[16];
        TransDataTo5HDParams p;
        p.repeatTimes = static_cast<uint8_t>(reps);
        p.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectWidth_ / 2) : 0;
        p.dstRepStride = reps > 1 ? 1 : 0;
        p.srcHighHalf = false;
        p.dstHighHalf = false;
        const uint32_t widthBytes = cols * 2;
        for (uint32_t c = 0; c < widthBytes; c += 32) {
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectWidth_ + c;
            for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + (c / 2 + i) * (rectRows_ * 2);
            TransDataTo5HD<uint16_t>(dstList, srcList, p);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WordTile(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src, uint32_t h, uint32_t cols)
    {
        const uint32_t reps = h / 16;
        const uint64_t srcBase = (uint64_t)src.GetPhyAddr();
        const uint64_t dstBase = (uint64_t)dst.GetPhyAddr();
        uint64_t srcList[16], dstList[16];
        TransDataTo5HDParams p;
        p.repeatTimes = static_cast<uint8_t>(reps);
        p.srcRepStride = reps > 1 ? static_cast<uint16_t>(rectWidth_ / 2) : 0;
        p.dstRepStride = reps > 1 ? 2 : 0;
        p.srcHighHalf = false;
        p.dstHighHalf = false;
        const uint32_t widthBytes = cols * 4;
        const uint32_t colStride = rectRows_ * 4;
        for (uint32_t c = 0; c < widthBytes; c += 32) {
            for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * rectWidth_ + c;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint64_t colBase = dstBase + (c / 4 + i) * colStride;
                dstList[2 * i] = colBase;
                dstList[2 * i + 1] = colBase + 32;
            }
            TransDataTo5HD<uint32_t>(dstList, srcList, p);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void IssueBandRead(uint64_t src, uint64_t rr, uint32_t hh, uint32_t width,
                                         uint64_t stride, uint32_t readDstStride,
                                         const DataCopyPadExtParams<uint8_t>& pad)
    {
        const DataCopyExtParams read{static_cast<uint16_t>(hh), width, static_cast<uint32_t>(stride - width),
                                     readDstStride, 0};
        auto input = in_.AllocTensor<uint8_t>();
        DataCopyPad(input, x_[src + rr * stride], read, pad);
        in_.EnQue(input);
    }

    template<class T>
    __aicore__ inline void Band(uint64_t src, uint64_t dst, uint64_t rows, uint64_t stride, uint32_t cols)
    {
        const uint32_t run = static_cast<uint32_t>(p_->runBytes);
        const uint32_t perCol = rectRows_ * run / sizeof(T);
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        const uint32_t width = cols * run;
        const uint32_t readDstStride = (rectWidth_ - Align32(width)) / 32;
        uint32_t h = static_cast<uint32_t>(Minimum(rectRows_, rows));
        IssueBandRead(src, 0, h, width, stride, readDstStride, pad);
        for (uint64_t r = 0; r < rows; r += rectRows_) {
            const uint64_t rNext = r + rectRows_;
            uint32_t hNext = 0;
            if (rNext < rows) {
                hNext = static_cast<uint32_t>(Minimum(rectRows_, rows - rNext));
                IssueBandRead(src, rNext, hNext, width, stride, readDstStride, pad);
            }
            auto input = in_.DeQue<uint8_t>();
            auto output = out_.AllocTensor<uint8_t>();
            const uint32_t computeRows = sizeof(T) == 1 ? Align32(h)
                : ((sizeof(T) == 2 || run == 4) ? ((h + 15U) / 16U * 16U) : rectRows_);
            if (h < computeRows) {
                auto padRows = input.template ReinterpretCast<uint16_t>()[h * rectWidth_ / 2];
                Duplicate(padRows, uint16_t(0), static_cast<int32_t>((computeRows - h) * rectWidth_ / 2));
                PipeBarrier<PIPE_V>();
            }
            if constexpr (sizeof(T) == 1) {
                ByteTile(output, input, computeRows, cols);
            } else if constexpr (sizeof(T) == 2) {
                HalfTile(output, input, computeRows, cols);
            } else if (run == 4) {
                WordTile(output, input, computeRows, cols);
            } else {
                auto a = input.template ReinterpretCast<T>();
                auto b = output.template ReinterpretCast<T>();
                auto index = index_.Get<uint32_t>();
                Gather(b, a, index, 0, cols * perCol);
            }
            out_.EnQue(output);
            in_.FreeTensor(input);
            output = out_.DeQue<uint8_t>();
            const DataCopyExtParams write{static_cast<uint16_t>(cols), h * run,
                (rectRows_ * run - Align32(h * run)) / 32, static_cast<uint32_t>((rows - h) * run), 0};
            DataCopyPad(y_[dst + r * run], output, write);
            out_.FreeTensor(output);
            h = hNext;
        }
    }

    // Zero-LUT 5HD compaction for partial output rows (run = 1, 2, 4).
    // Uses already-allocated in_ and out_ buffers; writes 1 contiguous GM burst per chunk.
    template<class T>
    __aicore__ inline void RectTail5HD(uint64_t pos, uint64_t bytes)
    {
        const uint32_t d = p_->axisCount - 1;
        const uint32_t run = static_cast<uint32_t>(sizeof(T));
        const uint32_t limit = rectRows_ * rectWidth_ / 32;
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        Locate(pos / run);
        while (bytes) {
            const uint32_t n = static_cast<uint32_t>(Minimum(bytes / run, limit));
            auto a = in_.AllocTensor<uint8_t>();
            DataCopyPad(a, x_[src_], DataCopyExtParams{static_cast<uint16_t>(n), run,
                static_cast<uint32_t>(p_->srcStride[d] - run), 0, 0}, pad);
            in_.EnQue(a);
            a = in_.DeQue<uint8_t>();
            auto b = out_.AllocTensor<uint8_t>();
            const uint64_t srcBase = (uint64_t)a.GetPhyAddr();
            const uint64_t dstBase = (uint64_t)b.GetPhyAddr();
            uint64_t srcList[16], dstList[16];
            TransDataTo5HDParams prm;
            if constexpr (sizeof(T) == 1) {
                const uint32_t m = Align32(n);
                const uint32_t reps = m / 32;
                prm.repeatTimes = static_cast<uint8_t>(reps);
                prm.srcRepStride = reps > 1 ? 32 : 0;
                prm.dstRepStride = reps > 1 ? 1 : 0;
                prm.srcHighHalf = false;
                for (uint32_t halfIdx = 0; halfIdx < 2; ++halfIdx) {
                    prm.dstHighHalf = halfIdx != 0;
                    for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + (16 * halfIdx + i) * 32;
                    for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + i * m;
                    TransDataTo5HD<uint8_t>(dstList, srcList, prm);
                }
                PipeBarrier<PIPE_V>();
            } else if constexpr (sizeof(T) == 2) {
                const uint32_t m = (n + 15U) / 16U * 16U;
                const uint32_t reps = m / 16;
                prm.repeatTimes = static_cast<uint8_t>(reps);
                prm.srcRepStride = reps > 1 ? 16 : 0;
                prm.dstRepStride = reps > 1 ? 1 : 0;
                prm.srcHighHalf = false;
                prm.dstHighHalf = false;
                for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * 32;
                for (uint32_t i = 0; i < 16; ++i) dstList[i] = dstBase + i * (m * 2);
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
                for (uint32_t i = 0; i < 16; ++i) srcList[i] = srcBase + i * 32;
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint64_t colBase = dstBase + i * (m * 4);
                    dstList[2 * i] = colBase;
                    dstList[2 * i + 1] = colBase + 32;
                }
                TransDataTo5HD<uint32_t>(dstList, srcList, prm);
                PipeBarrier<PIPE_V>();
            }
            out_.EnQue(b);
            in_.FreeTensor(a);
            b = out_.DeQue<uint8_t>();
            DataCopyPad(y_[pos], b, DataCopyExtParams{1, n * run, 0, 0, 0});
            out_.FreeTensor(b);
            pos += n * run;
            bytes -= n * run;
            Advance(d, n);
        }
    }

    // A partial output row otherwise drains one tiny GM segment per element.
    // Reuse the already-budgeted Rect queues/LUT and write dense bounded chunks.
    template<class T>
    __aicore__ inline void RectTail(uint64_t pos, uint64_t bytes)
    {
        const uint32_t d = p_->axisCount - 1;
        const uint32_t run = static_cast<uint32_t>(p_->runBytes), lanes = run / sizeof(T);
        const uint32_t limit = rectRows_ * rectWidth_ / 32;
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        // The same LUT is also used by Band. Finish its vector reads before
        // scalar stores, build this stride-32 table once, then reuse every chunk.
        const auto vs = pipe_.FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
        auto index = index_.Get<int32_t>();
        const uint32_t tableEntries = limit * lanes;
        for (uint32_t i = 0; i < 8; ++i)
            index.SetValue(i, static_cast<int32_t>(i / lanes * 32 + i % lanes * sizeof(T)));
        const auto sv = pipe_.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(sv); WaitFlag<HardEvent::S_V>(sv);
        for (uint32_t count = 8; count < tableEntries; count *= 2) {
            const uint32_t more = static_cast<uint32_t>(Minimum(count, tableEntries - count));
            Adds(index[count], index, static_cast<int32_t>(count / lanes * 32), more);
            PipeBarrier<PIPE_V>();
        }
        Locate(pos / run);
        while (bytes) {
            const uint32_t n = static_cast<uint32_t>(Minimum(bytes / run, limit));
            auto a = in_.AllocTensor<uint8_t>();
            DataCopyPad(a, x_[src_], DataCopyExtParams{static_cast<uint16_t>(n), run,
                static_cast<uint32_t>(p_->srcStride[d] - run), 0, 0}, pad);
            in_.EnQue(a); a = in_.DeQue<uint8_t>();
            auto b = out_.AllocTensor<uint8_t>();
            Gather(b.template ReinterpretCast<T>(), a.template ReinterpretCast<T>(),
                   index_.Get<uint32_t>(), 0, n * lanes);
            out_.EnQue(b); in_.FreeTensor(a); b = out_.DeQue<uint8_t>();
            DataCopyPad(y_[pos], b, DataCopyExtParams{1, n * run, 0, 0, 0});
            out_.FreeTensor(b);
            pos += n * run; bytes -= n * run;
            Advance(d, n);
        }
        SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
    }

    __aicore__ inline void RectRange()
    {
        const uint32_t d = p_->axisCount - 1;
        const uint64_t rows = p_->extent[d], run = p_->runBytes, rowBytes = rows * run;
        bool indexed = false;
        uint64_t pos = begin_;
        while (pos < end_) {
            const uint64_t left = end_ - pos, inside = pos % rowBytes;
            const uint64_t col = (pos / rowBytes) % p_->extent[d - 1];
            const uint64_t whole = Minimum(left / rowBytes, p_->extent[d - 1] - col);
            if (!inside && whole >= 1) {
                const uint32_t cols = static_cast<uint32_t>(Minimum(whole, cols_));
                if (!IsByteRun(run) && run != 2 && run != 4 && !indexed) { BuildIndex(); indexed = true; }
                Locate(pos / run);
                if constexpr (kPayloadBytes >= 4) Band<uint32_t>(src_, pos, rows, p_->srcStride[d], cols);
                else if (IsByteRun(run)) Band<uint8_t>(src_, pos, rows, p_->srcStride[d], cols);
                else if (run == 2) Band<uint16_t>(src_, pos, rows, p_->srcStride[d], cols);
                else Band<uint32_t>(src_, pos, rows, p_->srcStride[d], cols);
                pos += cols * rowBytes;
            } else {
                const uint64_t n = inside ? Minimum(left, rowBytes - inside) : (whole ? whole * rowBytes : left);
                if (pos % run == 0 && n % run == 0) {
                    if (IsByteRun(run)) {
                        RectTail5HD<uint8_t>(pos, n);
                    } else if (run == 2) {
                        RectTail5HD<uint16_t>(pos, n);
                    } else if (run == 4) {
                        RectTail5HD<uint32_t>(pos, n);
                    } else {
                        RectTail<uint32_t>(pos, n);
                        indexed = false;
                    }
                } else {
                    CopyRange(pos, pos + n);
                }
                pos += n;
            }
        }
    }

    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copy_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copy1_;
    TQue<QuePosition::VECIN, 2> in_;
    TQue<QuePosition::VECOUT, 2> out_;
    TBuf<TPosition::VECCALC> index_;
    GlobalTensor<uint8_t> x_, y_;
    const Plan* p_ = nullptr;
    uint64_t coord_[CTD_MAX_RANK];
    uint64_t src_ = 0, begin_ = 0, end_ = 0;
    uint32_t copyBytes_ = 0, slots_ = 1, wholeRuns_ = 0;
    uint32_t cols_ = 0, rectRows_ = 0, rectWidth_ = 0;
    bool dualCopy_ = false;
};
}  // namespace NsConfusionTransposeD
#endif
