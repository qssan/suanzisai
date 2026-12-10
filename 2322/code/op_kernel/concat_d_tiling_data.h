#ifndef CONCAT_D_TILING_DATA_H
#define CONCAT_D_TILING_DATA_H

#include <stddef.h>
#include <stdint.h>

// Cache up to 64 input widths inline in tiling data to avoid slow device-side
// ListTensorDesc GM descriptor walks on multi-tensor concats.
constexpr uint32_t CONCATD_INLINE_INPUTS = 64;
constexpr uint32_t CONCATD_MAX_RANK = 25;  // gert::Shape storage capacity

struct ConcatDTilingData {
    uint64_t totalBytes;
    uint64_t rowBytes;       // Output bytes for one combination of pre-axis indices.
    uint64_t innerBytes;     // Bytes per unit of the concat dimension.
    uint64_t outerRows;      // Precomputed totalBytes / rowBytes (0 if empty).
    uint32_t inputCount;
    uint32_t axis;
    uint32_t tileBytes;      // Per-buffer 32-byte-aligned UB allocation (x2 for double buffer).
    uint32_t blockCount;     // Same value passed to SetBlockDim.
    uint64_t inputRowBytes[CONCATD_INLINE_INPUTS];
};
static_assert(sizeof(ConcatDTilingData) == 560, "Host / kernel tiling ABI");

// Only the host instantiates these rules. Their parameters keep GERT types and
// headers out of the device translation unit.
namespace concat_d_host {
template <typename DataType>
inline uint32_t ElementBytes(DataType type)
{
    switch (type) {
        case DataType::DT_INT8: case DataType::DT_UINT8: return 1;
        case DataType::DT_FLOAT16: case DataType::DT_BF16:
        case DataType::DT_INT16: case DataType::DT_UINT16: return 2;
        case DataType::DT_FLOAT: case DataType::DT_INT32: case DataType::DT_UINT32: return 4;
        case DataType::DT_INT64: case DataType::DT_UINT64: return 8;
        default: return 0;
    }
}

// Getter returns a logical ND shape or nullptr. The same rank/axis/shape rules
// serve graph inference and concrete tiling. A known non-axis size constrains
// every unknown input at that dimension.
template <class Getter, class Shape>
bool InferOutput(size_t count, int64_t rawAxis, Getter getShape, Shape& output, uint32_t& axis)
{
    if (count == 0) return false;
    size_t rank = 0;
    bool axisUnknown = false;
    int64_t axisTotal = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto* shape = getShape(i);
        if (shape == nullptr) return false;
        if (shape->GetDimNum() == 1 && shape->GetDim(0) == -2) {
            axisUnknown = true;
            continue;
        }
        const size_t dims = shape->GetDimNum();
        if (dims == 0 || dims > CONCATD_MAX_RANK) return false;
        if (rank == 0) {
            rank = dims;
            const auto signedRank = static_cast<int64_t>(dims);
            if (rawAxis < -signedRank || rawAxis >= signedRank) return false;
            axis = static_cast<uint32_t>(rawAxis < 0 ? rawAxis + signedRank : rawAxis);
            output.SetDimNum(dims);
            for (size_t d = 0; d < dims; ++d) output.SetDim(d, -1);
        }
        if (dims != rank) return false;
        for (size_t d = 0; d < dims; ++d) {
            const auto value = shape->GetDim(d);
            if (value < -1) return false;
            if (d == axis) {
                if (value == -1) {
                    axisUnknown = true;
                } else {
                    if (value > INT64_MAX - axisTotal) return false;
                    axisTotal += value;
                }
            } else if (value != -1) {
                const auto known = output.GetDim(d);
                if (known != -1 && known != value) return false;
                output.SetDim(d, value);
            }
        }
    }
    if (rank == 0) {
        output.SetDimNum(1);
        output.SetDim(0, -2);
    } else {
        output.SetDim(axis, axisUnknown ? -1 : axisTotal);
    }
    return true;
}
}  // namespace concat_d_host
#endif
