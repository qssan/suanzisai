#ifndef PRELU_GRAD_UPDATE_TILING_DATA_H
#define PRELU_GRAD_UPDATE_TILING_DATA_H
#include <cstdint>

struct PReluGradUpdateTilingData {
    uint64_t totalNum, blockFactor, ubFactor, rank;
    uint64_t channels, channelSpan, weightCount, sameInputs, scalarWeight, vectorAxis, vectorSpan;
    uint64_t dims[25], gradsStrides[25], featureStrides[25], weightStrides[25];
};
#endif

// Only host translation units request the dynamic shape helpers.
#if defined(PRELU_HOST_SHAPE_HELPERS) && !defined(PRELU_HOST_SHAPES_DEFINED)
#define PRELU_HOST_SHAPES_DEFINED
#include "exe_graph/runtime/shape.h"
#include <algorithm>
#include <vector>

namespace PreluShape {
using Dims = std::vector<int64_t>;

inline Dims Read(const gert::Shape& shape) {
    Dims dims(shape.GetDimNum());
    for (size_t i = 0; i < dims.size(); ++i) dims[i] = shape.GetDim(i);
    return dims;
}

inline bool Broadcast(const Dims& a, const Dims& b, Dims& out) {
    const size_t rank = std::max(a.size(), b.size());
    if (rank > 25) return false;
    out.resize(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t x = i < a.size() ? a[a.size()-1-i] : 1;
        const int64_t y = i < b.size() ? b[b.size()-1-i] : 1;
        if (x < -1 || y < -1) return false;
        int64_t value;
        if (x == y || y == 1) value = x;
        else if (x == 1 || x == -1) value = y;
        else if (y == -1) value = x;
        else return false;
        out[rank-1-i] = value;
    }
    return true;
}

inline bool Output(const Dims& g, const Dims& f, const Dims& w, bool blocked,
                   Dims& out, Dims& shaped) {
    if (f.size() < 2 || w.empty()) return false;
    if (w.size() == f.size()-1 && w.size() != 1) {
        shaped = w;
        shaped.insert(shaped.begin(), 1);
    } else if (blocked && f.size() == 5 && w.size() == 5) {
        shaped = w;
    } else if (blocked && f.size() == 5 && w.size() == 1 && w[0] != 1) {
        if (f.back() <= 0 || w[0] < -1) return false;
        const int64_t c1 = w[0] == -1 ? -1 : w[0]/f.back() + (w[0]%f.back() != 0);
        shaped = {1, c1, 1, 1, f.back()};
    } else {
        shaped.assign(f.size(), 1);
        shaped[1] = w[0];
    }
    Dims pair;
    return Broadcast(g, f, pair) && Broadcast(pair, shaped, out);
}
} // namespace PreluShape
#endif
