#pragma once
#include <stdint.h>

constexpr uint32_t LN_MAX_RANK = 25;
struct LayerNormV3TilingData {
    uint64_t rows, width, shape[LN_MAX_RANK];
    uint64_t gammaStride[LN_MAX_RANK], betaStride[LN_MAX_RANK];
    uint64_t gammaPeriod, betaPeriod, xStride[LN_MAX_RANK], outputSize;
    uint32_t expanded;
    uint32_t rank, cores, bf16;
    float epsilon;
    float widthAsFloat;
    uint32_t floatParams;
    uint32_t wideRow;
    uint32_t rowUnit;
    uint32_t statSlotBytes;
    uint32_t useWorkspace;
    uint32_t ubBytes;
    uint32_t rowBroadcastParams;
    uint32_t gammaElems;
    uint32_t betaElems;
};

#ifdef LN_HOST_SHAPES
namespace layer_norm_host {
static inline bool Axis(const gert::Shape& x, int64_t raw, uint32_t& axis)
{
    int64_t rank = x.GetDimNum();
    if (raw < 0) raw += rank;
    if (raw < 0) return false;
    axis = static_cast<uint32_t>(raw < rank ? raw : rank);
    return true;
}
static inline bool Output(const gert::Shape& x, const gert::Shape& g, const gert::Shape& b,
                          uint32_t axis, gert::Shape& y, int& tail)
{
    int nx=x.GetDimNum(), ng=g.GetDimNum(), nb=b.GetDimNum();
    tail = nx - static_cast<int>(axis) - ng;
    if (tail < 0) tail = 0;
    int rank = nx;
    if (ng + tail > rank) rank = ng + tail;
    if (nb + tail > rank) rank = nb + tail;
    if (rank > static_cast<int>(LN_MAX_RANK)) return false;
    y.SetDimNum(rank);
    for (int i=0; i<rank; ++i) {
        int ix=i-rank+nx, ig=i-rank+ng+tail, ib=i-rank+nb+tail;
        int64_t dims[] = {ix>=0 ? x.GetDim(ix) : 1,
                          ig>=0 && ig<ng ? g.GetDim(ig) : 1,
                          ib>=0 && ib<nb ? b.GetDim(ib) : 1};
        int64_t extent=1;
        for (auto d : dims) {
            if (d == 1 || d == extent) continue;
            if (extent == 1 || extent == -1) extent=d;
            else if (d != -1) return false;
        }
        y.SetDim(i,extent);
    }
    return true;
}
}
#endif
