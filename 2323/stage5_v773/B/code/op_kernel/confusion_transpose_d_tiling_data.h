#ifndef CONFUSION_TRANSPOSE_D_TILING_DATA_H
#define CONFUSION_TRANSPOSE_D_TILING_DATA_H

#include <stdint.h>

// gert::Shape has 25 dimension slots on the target SDK.
constexpr uint32_t CTD_MAX_RANK = 25;
struct ConfusionTransposeDTilingData {
    uint64_t totalBytes;
    uint64_t runBytes;       // Longest contiguous suffix after removing size-one axes.
    uint32_t axisCount;      // Number of axes outside the run after coalescing.
    uint32_t tileBytes;      // Nominal bytes per buffer, aligned to 32 bytes.
    uint32_t blockCount;     // Must match SetBlockDim.
    uint32_t batchRuns;      // Max complete runs in one legal strided DMA pair.
    uint64_t extent[CTD_MAX_RANK];     // In permuted output order, outermost first.
    uint64_t srcStride[CTD_MAX_RANK];  // Bytes between adjacent source coordinates.
};
static_assert(sizeof(ConfusionTransposeDTilingData) == 432, "Host/kernel tiling ABI");

// Common permutations use 32-bit offsets and at most four coalesced axes.
struct CTDCompact {
    uint32_t totalBytes, runBytes, axisCount, tileBytes, blockCount, batchRuns, slots, packedRuns;
    uint32_t extent[4], srcStride[4];
};
// Single-core DMA schedule for a complete small tensor. GM steps use bytes.
struct CTDSmall {
    uint32_t total, tile, run, srcGap, srcLine, ubLine;
    // CTD_BATCH: srcGap=seed words, srcLine=seed columns, ubLine=word bytes,
    // groups=max batch group, ubStride=batch count; other keys retain DMA units.
    uint16_t groups, lines, blocks, ubStride;
};
static_assert(sizeof(CTDCompact) == 64 && sizeof(CTDSmall) == 32, "Host/kernel short tiling ABI");

// Host-precomputed Grid schedule paired with CTDCompact for runtime unaligned-GM fallback.
struct CTDGridMeta {
    uint32_t span, width, rows, inner, planes, jobs, step, depth, tableRows, pack;
};
struct CTDTinyMap { uint32_t bytes, word, reserved[6], offsets[128]; };
struct CTDExtGrid { ConfusionTransposeDTilingData plan; CTDGridMeta grid; };
struct CTDGrid {
    CTDCompact plan;
    CTDGridMeta grid;
};
static_assert(sizeof(CTDGridMeta) == 40 && sizeof(CTDGrid) == 104, "Host/kernel grid tiling ABI");

// Dense output Gather. Only nonzero mixed-radix coefficients are transferred.
struct CTDFlat {
    uint32_t totalBytes, wordBytes, axisCount, tileWords;
    int32_t coefficient[16];
    float inverse[16];
    uint32_t kind, rank, seedWords, seedAxis, seedGroup, runBytes;
    uint32_t extent[16], srcStride[16];
};
static_assert(sizeof(CTDFlat) == 296, "Host/kernel dense Gather ABI");

#endif

// Host translation units opt in; the kernel only sees the tiling data above.
#if defined(CTD_WITH_HOST_LAYOUT) && !defined(CTD_HOST_LAYOUT_INCLUDED)
#define CTD_HOST_LAYOUT_INCLUDED

#include <limits>
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "graph/types.h"

namespace ctd {
struct Layout {
    gert::Shape permInput;    // Logical source shape at the moment permute is applied.
    gert::Shape output;
    uint32_t axes[CTD_MAX_RANK]{};
    int64_t elements = 0;    // -1 is a graph-time unknown element count.
};

inline uint32_t ElementBytes(ge::DataType type)
{
    switch (type) {
        case ge::DT_INT8: case ge::DT_UINT8: return 1;
        case ge::DT_FLOAT16: case ge::DT_BF16: case ge::DT_INT16: case ge::DT_UINT16: return 2;
        case ge::DT_FLOAT: case ge::DT_INT32: case ge::DT_UINT32: return 4;
        case ge::DT_INT64: case ge::DT_UINT64: return 8;
        default: return 0;
    }
}

inline bool CheckedMultiply(int64_t& value, int64_t factor)
{
    if (factor && value > std::numeric_limits<int64_t>::max() / factor) return false;
    value *= factor;
    return true;
}

inline bool UnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == -2;
}

inline bool ElementCount(const gert::Shape& shape, int64_t& count)
{
    bool zero = false;
    bool unknown = false;
    for (size_t d = 0; d < shape.GetDimNum(); ++d) {
        const int64_t n = shape.GetDim(d);
        if (n < -1) return false;
        zero |= n == 0;
        unknown |= n == -1;
    }
    if (zero || unknown) {
        count = zero ? 0 : -1;
        return true;
    }
    count = 1;  // The empty tuple denotes a scalar.
    for (size_t d = 0; d < shape.GetDimNum(); ++d) {
        if (!CheckedMultiply(count, shape.GetDim(d))) return false;
    }
    return true;
}

inline bool Reshape(const int64_t* dims, size_t rank, int64_t elements, gert::Shape& result)
{
    int infer = -1;
    bool zero = false;
    result.SetDimNum(rank);
    for (size_t d = 0; d < rank; ++d) {
        const int64_t n = dims[d];
        if (n < -1 || (n == -1 && infer != -1)) return false;
        if (n == -1) infer = static_cast<int>(d);
        zero |= n == 0;
        result.SetDim(d, n);
    }
    if (zero) return infer == -1 && elements <= 0;
    int64_t product = 1;
    for (size_t d = 0; d < rank; ++d) {
        if (dims[d] > 0 && !CheckedMultiply(product, dims[d])) return false;
    }
    if (elements < 0) return true;
    if (infer == -1) return product == elements;
    if (elements % product != 0) return false;
    result.SetDim(infer, elements / product);
    return true;
}

inline bool Resolve(const gert::Shape& input, const gert::RuntimeAttrs* attrs, Layout& layout)
{
    if (attrs == nullptr || input.GetDimNum() > CTD_MAX_RANK) return false;
    const auto* perm = attrs->GetListInt(0);
    const auto* shape = attrs->GetListInt(1);
    const bool* first = attrs->GetBool(2);
    if (perm == nullptr || shape == nullptr || first == nullptr) return false;
    const size_t rank = perm->GetSize();
    const size_t targetRank = shape->GetSize();
    if (rank > CTD_MAX_RANK || targetRank > CTD_MAX_RANK ||
        (rank && perm->GetData() == nullptr) || (targetRank && shape->GetData() == nullptr)) return false;
    const bool unknownRank = UnknownRank(input);
    if (*first ? (!unknownRank && input.GetDimNum() != rank) : (targetRank != rank)) return false;
    bool seen[CTD_MAX_RANK]{};
    for (size_t i = 0; i < rank; ++i) {
        const int64_t raw = perm->GetData()[i];
        const int64_t n = static_cast<int64_t>(rank);
        if (raw < -n || raw >= n) return false;
        const auto d = static_cast<uint32_t>(raw < 0 ? raw + n : raw);
        if (seen[d]) return false;
        seen[d] = true;
        layout.axes[i] = d;
    }
    if (unknownRank) {
        layout.elements = (*first && rank == 0) ? 1 : -1;
    } else if (!ElementCount(input, layout.elements)) {
        return false;
    }
    gert::Shape reshaped;
    if (!Reshape(shape->GetData(), targetRank, layout.elements, reshaped)) return false;
    if (*first) {
        layout.permInput = input;
        layout.output = reshaped;
    } else {
        layout.permInput = reshaped;
        layout.output.SetDimNum(rank);
        for (size_t d = 0; d < rank; ++d) layout.output.SetDim(d, reshaped.GetDim(layout.axes[d]));
    }
    return true;
}
}  // namespace ctd
#endif
