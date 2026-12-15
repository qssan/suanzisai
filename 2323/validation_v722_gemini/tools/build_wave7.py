#!/usr/bin/env python3
"""Build Wave 7 autonomous deep architecture upgrades (rebased on V716_F1_ARCH2_MERGE):
  1. V716_G1_RECTTAIL_WIDE:
     - RectTail5HD for run=1,2,4 (zero-LUT, zero-extra-UB 5HD compaction of partial rows -> 10x-36x fewer GM write segments!)
     - ConfigureRect wide UB: unlock w=256 and h=256 (size up to 32KB, 4*size=128KB <= 192KB UB)
  2. V716_G2_NLAST_DUALQ64:
     - Dual independent depth-1 TQueBind (copy_ + copy1_, each <= 64KB, total <= 128KB) in CTD_NLAST & CTD_SPANS
     - Covers both Pack (CopyRange) AND CopySpan (identity / huge-run)
     - Host CTD_NLAST sets slots=2 so tileBytes reaches full 64KB (instead of 48KB when QueueSlots==4)
  3. V716_G3_GRID_UB176_W256:
     - SelectGridHost uses safe 176KB UB budget (180224 B, 16KB headroom below 192KB) instead of 128KB cap when slots==2
     - Unlocks width up to 256 (from 128) for 2x wider GM bursts & 2x fewer waves on GridTranspose
  4. V716_G_MASTER:
     - Clean union of G1 + G2 + G3 on top of V716_F1_ARCH2_MERGE
"""
import pathlib
import shutil

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
BASE_F1 = ROOT / "cases/V716_F1_ARCH2_MERGE/code"


def copy_from(src: pathlib.Path, name: str) -> pathlib.Path:
    dst = ROOT / "cases" / name / "code"
    if dst.parent.exists():
        shutil.rmtree(dst.parent)
    shutil.copytree(src, dst)
    return dst


def replace_exact(path: pathlib.Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] Expected 1 match in {path}, found {count}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def apply_g1(code: pathlib.Path) -> None:
    hdr = code / "op_kernel/confusion_transpose_d.h"

    # 1. Unlock w=256, h=256 in ConfigureRect (strictly bounded by budget = slots_ * copyBytes_)
    replace_exact(
        hdr,
        """        for (uint32_t w = 128; w >= 32; w /= 2) {
            const uint32_t minCols = w == 32 ? 1U : static_cast<uint32_t>(3 * w / (4 * run));
            if (whole < minCols) continue;
            for (uint32_t h = 128; h >= 32; h /= 2) {""",
        """        for (uint32_t w = 256; w >= 32; w /= 2) {
            const uint32_t minCols = w == 32 ? 1U : static_cast<uint32_t>(3 * w / (4 * run));
            if (whole < minCols) continue;
            for (uint32_t h = 256; h >= 32; h /= 2) {""",
        "G1 ConfigureRect w=256 h=256",
    )

    # 2. Add RectTail5HD right before RectTail
    rect_tail_5hd = """    // Zero-LUT 5HD compaction for partial output rows (run = 1, 2, 4).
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

    // A partial output row otherwise drains one tiny GM segment per element."""

    replace_exact(
        hdr,
        "    // A partial output row otherwise drains one tiny GM segment per element.",
        rect_tail_5hd,
        "G1 add RectTail5HD",
    )

    # 3. Route run=1,2,4 partial rows in RectRange to RectTail5HD
    old_tail_dispatch = """                if (!IsByteRun(run) && run != 2 && run != 4 && pos % run == 0 && n % run == 0) {
                    if constexpr (kPayloadBytes >= 4) RectTail<uint32_t>(pos, n);
                    else if (run == 2) RectTail<uint16_t>(pos, n);
                    else RectTail<uint32_t>(pos, n);
                    indexed = false;
                } else {
                    CopyRange(pos, pos + n);
                }"""
    new_tail_dispatch = """                if (pos % run == 0 && n % run == 0) {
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
                }"""
    replace_exact(hdr, old_tail_dispatch, new_tail_dispatch, "G1 RectRange RectTail5HD dispatch")


def apply_g2(code: pathlib.Path) -> None:
    hdr = code / "op_kernel/confusion_transpose_d.h"
    host = code / "op_host/confusion_transpose_d_tiling.cpp"

    # 1. Host: for CTD_NLAST, cap slots=2 so tileBytes gets full 64KB (instead of 48KB when QueueSlots==4)
    old_nlast_host = """        if (t.runBytes >= 32 && t.runBytes % 32 == 0 && t.totalBytes >= 32768) {
            if (!Store(context, t)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_NLAST));"""
    new_nlast_host = """        if (t.runBytes >= 32 && t.runBytes % 32 == 0 && t.totalBytes >= 32768) {
            const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
            const uint64_t cap2 = (ub - reserve) / 2 / kAlign * kAlign;
            const uint64_t bestTile = std::min<uint64_t>({kMaxTile, std::max(kAlign, cap2),
                (1 + (std::min<uint64_t>(t.totalBytes, kMaxTile) - 1) / kAlign) * kAlign});
            if (bestTile >= t.tileBytes && bestTile >= t.runBytes) {
                t.tileBytes = static_cast<uint32_t>(bestTile);
                t.slots = 2;
                if (t.axisCount && t.srcStride[t.axisCount - 1] - t.runBytes <= UINT32_MAX) {
                    const uint64_t paddedRun = (uint64_t(t.runBytes) + kAlign - 1) / kAlign * kAlign;
                    t.batchRuns = static_cast<uint32_t>(std::max<uint64_t>(1,
                        std::min<uint64_t>({uint64_t(4095), t.extent[t.axisCount - 1], t.tileBytes / paddedRun})));
                }
            }
            if (!Store(context, t)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_NLAST));"""
    replace_exact(host, old_nlast_host, new_nlast_host, "G2 host CTD_NLAST 64KB slots=2")

    # 2. Kernel Init: allocate two independent depth-1 TQueBind (copy_ and copy1_) in CTD_NLAST & CTD_SPANS
    old_init_buf = """        if (!p_->axisCount && end_ - begin_ <= copyBytes_) slots_ = 1;
        pipe_.InitBuffer(copy_, slots_, copyBytes_);"""
    new_init_buf = """        if (!p_->axisCount && end_ - begin_ <= copyBytes_) slots_ = 1;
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
        }"""
    replace_exact(hdr, old_init_buf, new_init_buf, "G2 Init dualCopy_")

    # 3. CopySpan dual-queue ping-pong
    old_copyspan = """    __aicore__ inline void CopySpan(uint64_t src, uint64_t dst, uint64_t bytes)
    {
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        while (bytes) {
            const uint32_t n = static_cast<uint32_t>(Minimum(bytes, copyBytes_));
            const DataCopyExtParams one{1, n, 0, 0, 0};
            auto tile = copy_.AllocTensor<uint8_t>();
            DataCopyPad(tile, x_[src], one, pad);
            copy_.EnQue(tile);
            auto ready = copy_.DeQue<uint8_t>();
            DataCopyPad(y_[dst], ready, one);
            copy_.FreeTensor(ready);
            src += n;
            dst += n;
            bytes -= n;
        }
    }"""
    new_copyspan = """    __aicore__ inline void IssueSpanTo(TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& q,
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
    }"""
    replace_exact(hdr, old_copyspan, new_copyspan, "G2 CopySpan dual-queue PP")

    # 4. Pack & CopyRange dual-queue ping-pong
    old_pack_and_range = """    // Assemble complete output runs in padded UB slots, then drain the tile once.
    __aicore__ inline void Pack(uint64_t dst, uint32_t count, uint32_t run, uint32_t pitch)
    {
        const uint32_t d = p_->axisCount - 1;
        const uint64_t rows = p_->extent[d];
        const uint32_t gap = static_cast<uint32_t>(p_->srcStride[d] - run);
        const uint64_t colStride = d ? p_->srcStride[d - 1] : 0;
        // Batch across columns only when the GM step is no larger than the row step.
        const bool canBatchCols = colStride >= run && colStride <= p_->srcStride[d] &&
                                  colStride - run <= UINT32_MAX;
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        auto tile = copy_.AllocTensor<uint8_t>();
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
        copy_.EnQue(tile);
        auto ready = copy_.DeQue<uint8_t>();
        const bool dense = run == pitch;
        const DataCopyExtParams write{static_cast<uint16_t>(dense ? 1 : count), dense ? count * run : run, 0, 0, 0};
        DataCopyPad(y_[dst], ready, write);
        copy_.FreeTensor(ready);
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
        while (pos < stop) {
            const uint64_t left = stop - pos;
            if (capacity && !inside && left >= run) {
                const uint64_t available = left / run;
                uint32_t n = static_cast<uint32_t>(Minimum(available, capacity));
                const uint64_t rows = p_->extent[d], head = rows - coord_[d];
                if (n < available && n > head) n -= static_cast<uint32_t>((n - head) % rows);
                Pack(pos, n, static_cast<uint32_t>(run), pitch);
                pos += n * run;
            } else {
                const uint64_t n = Minimum(left, run - inside);
                CopySpan(src_ + inside, pos, n);
                pos += n;
                inside = 0;
                if (pos < stop) Advance(d, 1);
            }
        }
    }"""

    new_pack_and_range = """    __aicore__ inline void IssuePackTo(TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& q,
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
    }"""
    replace_exact(hdr, old_pack_and_range, new_pack_and_range, "G2 CopyRange dual-queue PP")

    replace_exact(
        hdr,
        "    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copy_;",
        """    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copy_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copy1_;""",
        "G2 add copy1_",
    )
    replace_exact(
        hdr,
        "    uint32_t cols_ = 0, rectRows_ = 0, rectWidth_ = 0;",
        """    uint32_t cols_ = 0, rectRows_ = 0, rectWidth_ = 0;
    bool dualCopy_ = false;""",
        "G2 add dualCopy_",
    )


def apply_g3(code: pathlib.Path) -> None:
    host = code / "op_host/confusion_transpose_d_tiling.cpp"

    replace_exact(
        host,
        "bool SelectGridHost(const CTDCompact& p, CTDGridMeta& g)",
        "bool SelectGridHost(const CTDCompact& p, uint64_t ub, CTDGridMeta& g)",
        "G3 SelectGridHost signature",
    )
    replace_exact(
        host,
        "    const uint32_t budget = p.tileBytes * p.slots;",
        "    const uint64_t safeUb = ub > 16384 ? std::min<uint64_t>(ub - 16384, 180224ULL) : (ub > 4096 ? ub - 4096 : ub);\n"
        "    const uint32_t budget = static_cast<uint32_t>(std::max<uint64_t>(uint64_t(p.tileBytes) * p.slots, safeUb));",
        "G3 SelectGridHost 176KB safe budget",
    )
    replace_exact(
        host,
        "        uint32_t width = std::min<uint32_t>(rows, 128);",
        "        uint32_t width = std::min<uint32_t>(rows, 256);",
        "G3 SelectGridHost width<=256",
    )
    replace_exact(
        host,
        "        } else if (SelectGridHost(t, grid)) {",
        "        } else if (SelectGridHost(t, ub, grid)) {",
        "G3 SelectGridHost call site",
    )


def main() -> None:
    c1 = copy_from(BASE_F1, "V716_G1_RECTTAIL_WIDE")
    apply_g1(c1)
    print("Built V716_G1_RECTTAIL_WIDE")

    c2 = copy_from(BASE_F1, "V716_G2_NLAST_DUALQ64")
    apply_g2(c2)
    print("Built V716_G2_NLAST_DUALQ64")

    c3 = copy_from(BASE_F1, "V716_G3_GRID_UB176_W256")
    apply_g3(c3)
    print("Built V716_G3_GRID_UB176_W256")

    cm = copy_from(BASE_F1, "V716_G_MASTER")
    apply_g1(cm)
    apply_g2(cm)
    apply_g3(cm)
    print("Built V716_G_MASTER")


if __name__ == "__main__":
    main()
