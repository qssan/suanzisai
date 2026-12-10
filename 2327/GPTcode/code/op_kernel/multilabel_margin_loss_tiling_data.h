#pragma once
#include <stdint.h>

struct MultilabelMarginLossTilingData {
    uint64_t rows, classes, labels, reduction, bf16, tile, cores;
};

#ifdef MML_HOST
#include <cstring>
namespace mml {
inline int Reduction(const char* attr)
{
    if (!attr || std::strcmp(attr, "mean") == 0) return 1;
    if (std::strcmp(attr, "none") == 0) return 0;
    if (std::strcmp(attr, "sum") == 0) return 2;
    return -1;
}
}
#endif
