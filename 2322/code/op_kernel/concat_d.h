#ifndef CONCAT_D_H
#define CONCAT_D_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

namespace NsConcatD {
using namespace AscendC;

__aicore__ inline uint64_t MinBytes(uint64_t a, uint64_t b) { return a < b ? a : b; }

template <uint32_t schMode>
class ConcatD {
public:
    __aicore__ inline ConcatD() {}
    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR output, const ConcatDTilingData* plan)
    {
        plan_ = plan;
        if (plan_->totalBytes == 0 || plan_->rowBytes == 0) return;
        list_.Init(inputs);
        output_.SetGlobalBuffer(output, plan_->totalBytes);
        pipe_.InitBuffer(queue_, 2, plan_->tileBytes);

        // Assign whole physical 512-byte groups at interior core boundaries,
        // including when a contiguous output view has a nonzero storage offset.
        constexpr uint64_t groupBytes = 512;
        const uint64_t bias = reinterpret_cast<uint64_t>(output) % groupBytes;
        const uint64_t groups = (plan_->totalBytes + bias + groupBytes - 1) / groupBytes;
        const uint32_t blocks = plan_->blockCount;
        const uint32_t id = GetBlockIdx();
        const uint64_t base = groups / blocks;
        const uint64_t extra = groups % blocks;
        const uint64_t firstGroup = id * base + MinBytes(id, extra);
        const uint64_t nextGroup = firstGroup + base + (id < extra ? 1 : 0);
        begin_ = id == 0 ? 0 : firstGroup * groupBytes - bias;
        end_ = id + 1 == blocks ? plan_->totalBytes : nextGroup * groupBytes - bias;
    }

    __aicore__ inline void Process()
    {
        if (begin_ >= end_ || plan_->rowBytes == 0) return;
        const uint64_t firstRow = begin_ / plan_->rowBytes;
        const uint64_t lastRow = (end_ - 1) / plan_->rowBytes;
        const bool singleRow = (firstRow == lastRow);
        const uint64_t rowBase = firstRow * plan_->rowBytes;
        uint64_t prefix = 0;
        for (uint32_t i = 0; i < plan_->inputCount; ++i) {
            if (singleRow && rowBase + prefix >= end_) break;
            const uint64_t width = InputWidth(i);
            if (width == 0 || (singleRow && rowBase + prefix + width <= begin_)) {
                prefix += width;
                continue;
            }
            source_.SetGlobalBuffer(list_.GetDataPtr<uint8_t>(i), plan_->outerRows * width);
            Compute(prefix, width, firstRow, lastRow);
            prefix += width;
        }
    }

private:
    __aicore__ inline uint64_t InputWidth(uint32_t index)
    {
        if (index < CONCATD_INLINE_INPUTS) return plan_->inputRowBytes[index];
        uint64_t dims[CONCATD_MAX_RANK];
        TensorDesc<uint8_t> desc;
        desc.SetShapeAddr(dims);
        list_.GetDesc(desc, index);
        return desc.GetShape(plan_->axis) * plan_->innerBytes;
    }

    __aicore__ inline void CopyIn(uint64_t offset, const DataCopyExtParams& params)
    {
        auto tile = queue_.AllocTensor<uint8_t>();
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(tile, source_[offset], params, pad);
        queue_.EnQue(tile);
    }

    __aicore__ inline void CopyOut(uint64_t offset, const DataCopyExtParams& params)
    {
        auto tile = queue_.DeQue<uint8_t>();
        DataCopyPad(output_[offset], tile, params);
        queue_.FreeTensor(tile);
    }

    __aicore__ inline void CopySpan(uint64_t src, uint64_t dst, uint64_t bytes)
    {
        while (bytes != 0) {
            const uint32_t length = static_cast<uint32_t>(MinBytes(bytes, plan_->tileBytes));
            const DataCopyExtParams one{1, length, 0, 0, 0};
            CopyIn(src, one);
            CopyOut(dst, one);
            src += length;
            dst += length;
            bytes -= length;
        }
    }

    __aicore__ inline void CopyIntersection(uint64_t row, uint64_t prefix, uint64_t width)
    {
        const uint64_t start = row * plan_->rowBytes + prefix;
        const uint64_t lo = begin_ > start ? begin_ : start;
        const uint64_t hi = MinBytes(end_, start + width);
        if (lo < hi) CopySpan(row * width + (lo - start), lo, hi - lo);
    }

    // Pack equal-width rows in UB, with hardware padding after each row.
    // The output stride skips the portions belonging to other inputs.
    __aicore__ inline void CopyFullRows(uint64_t row, uint64_t stop, uint64_t prefix,
                                        uint32_t width, uint32_t gap, uint32_t capacity)
    {
        while (row < stop) {
            const uint16_t count = static_cast<uint16_t>(MinBytes(stop - row, capacity));
            const DataCopyExtParams read{count, width, 0, 0, 0};
            const DataCopyExtParams write{count, width, 0, gap, 0};
            CopyIn(row * width, read);
            CopyOut(row * plan_->rowBytes + prefix, write);
            row += count;
        }
    }

    // Computes addresses only. All paths preserve the input bit patterns.
    __aicore__ inline void Compute(uint64_t prefix, uint64_t width, uint64_t first, uint64_t last)
    {
        if (width == plan_->rowBytes) {
            CopySpan(begin_, begin_, end_ - begin_);
            return;
        }
        if constexpr (schMode == CONCATD_BATCH_ROWS) {
            const uint64_t gap = plan_->rowBytes - width;
            const uint64_t padded = (width + 31) / 32 * 32;
            const uint32_t capacity = static_cast<uint32_t>(MinBytes(4095, plan_->tileBytes / padded));
            const uint64_t fullBegin = (begin_ % plan_->rowBytes != 0) ? (first + 1) : first;
            const uint64_t fullEnd = end_ / plan_->rowBytes;
            if (fullEnd > fullBegin && (fullEnd - fullBegin) >= 2 && capacity >= 2 && gap <= UINT32_MAX) {
                if (fullBegin != first) CopyIntersection(first, prefix, width);
                CopyFullRows(fullBegin, fullEnd, prefix, static_cast<uint32_t>(width),
                             static_cast<uint32_t>(gap), capacity);
                if (end_ % plan_->rowBytes != 0) CopyIntersection(last, prefix, width);
                return;
            }
        }
        for (uint64_t row = first; row <= last; ++row) CopyIntersection(row, prefix, width);
    }

    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue_;
    ListTensorDesc list_;
    GlobalTensor<uint8_t> source_;
    GlobalTensor<uint8_t> output_;
    const ConcatDTilingData* plan_ = nullptr;
    uint64_t begin_ = 0;
    uint64_t end_ = 0;
};
}  // namespace NsConcatD
#endif
