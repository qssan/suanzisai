#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#define CTD_WITH_HOST_LAYOUT
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#undef CTD_WITH_HOST_LAYOUT
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {
namespace {
constexpr uint64_t kGrain = 16 * 1024;
constexpr uint64_t kMaxTile = 64 * 1024;
constexpr uint64_t kAlign = 32;
constexpr uint64_t kUbReserve = 4 * 1024;

uint32_t QueueSlots(uint64_t runBytes, uint64_t extentLast)
{
    const uint64_t padded = (runBytes + kAlign - 1) / kAlign * kAlign;
    uint64_t runs = (extentLast < 4095) ? extentLast : 4095;
    if (runs == 0) runs = 1;
    return padded <= 32768 / runs ? 4 : 2;
}

bool DenseShape(const gert::StorageShape& shape)
{
    const auto& logical = shape.GetOriginShape();
    const auto& physical = shape.GetStorageShape();
    for (size_t d = 0; d < logical.GetDimNum(); ++d) if (logical.GetDim(d) < 0) return false;
    return logical == physical ||
        (logical.GetDimNum() == 0 && physical.GetDimNum() == 1 && physical.GetDim(0) == 1);
}

void CompactAxes(const ctd::Layout& layout, uint32_t width, ConfusionTransposeDTilingData& plan)
{
    const auto& source = layout.permInput;
    const size_t rank = source.GetDimNum();
    uint64_t stride[CTD_MAX_RANK]{};
    uint64_t step = width;
    for (size_t i = rank; i > 0; --i) {
        stride[i - 1] = step;
        step *= static_cast<uint64_t>(source.GetDim(i - 1));
    }
    for (size_t i = 0; i < rank; ++i) {
        const uint32_t axis = layout.axes[i];
        const uint64_t n = static_cast<uint64_t>(source.GetDim(axis));
        if (n == 1) continue;
        uint32_t k = plan.axisCount;
        if (k != 0 && plan.srcStride[k - 1] == n * stride[axis]) {
            plan.extent[k - 1] *= n;
            plan.srcStride[k - 1] = stride[axis];
        } else {
            plan.extent[k] = n;
            plan.srcStride[k] = stride[axis];
            ++plan.axisCount;
        }
    }
    plan.runBytes = width;
    if (plan.axisCount && plan.srcStride[plan.axisCount - 1] == width) {
        --plan.axisCount;
        plan.runBytes *= plan.extent[plan.axisCount];
        plan.extent[plan.axisCount] = 0;
        plan.srcStride[plan.axisCount] = 0;
    }
}

bool MakePlan(gert::TilingContext* context, uint64_t ub, uint32_t cores, ConfusionTransposeDTilingData& plan)
{
    const auto* x = context->GetInputShape(0);
    const auto* y = context->GetOutputShape(0);
    const auto* xt = context->GetInputDesc(0);
    const auto* yt = context->GetOutputDesc(0);
    if (x == nullptr || y == nullptr || xt == nullptr || yt == nullptr ||
        xt->GetStorageFormat() != ge::FORMAT_ND || yt->GetStorageFormat() != ge::FORMAT_ND ||
        yt->GetDataType() != xt->GetDataType() || !DenseShape(*x) || !DenseShape(*y)) return false;
    const uint32_t width = ctd::ElementBytes(xt->GetDataType());
    ctd::Layout layout;
    if (!width || !ctd::Resolve(x->GetOriginShape(), context->GetAttrs(), layout) ||
        !(layout.output == y->GetOriginShape()) || layout.elements < 0) return false;
    int64_t bytes = layout.elements;
    if (!ctd::CheckedMultiply(bytes, width)) return false;
    plan.totalBytes = static_cast<uint64_t>(bytes);
    plan.runBytes = width;
    plan.batchRuns = 1;
    if (bytes != 0) CompactAxes(layout, width, plan);

    const uint64_t used = std::max<uint64_t>(plan.totalBytes, 1);
    uint64_t desired = (1 + (std::min(used, kMaxTile) - 1) / kAlign) * kAlign;
    uint64_t paddedRun = 0;
    if (plan.axisCount && plan.runBytes <= kMaxTile) {
        paddedRun = (plan.runBytes + kAlign - 1) / kAlign * kAlign;
        desired = std::max(desired, paddedRun * std::min<uint64_t>(4095, plan.extent[plan.axisCount - 1]));
    }
    if (paddedRun && used <= kGrain) {
        desired = std::max(desired, paddedRun * std::min<uint64_t>(4095, used / plan.runBytes));
    }
    const uint64_t extentLast = plan.axisCount ? plan.extent[plan.axisCount - 1] : 0;
    const uint32_t slots = QueueSlots(plan.runBytes, extentLast);
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    const uint64_t cap = (ub - reserve) / slots / kAlign * kAlign;
    // A minimum-size tile uses one buffer, including on a reduced-UB test platform.
    plan.tileBytes = static_cast<uint32_t>(std::min({desired, kMaxTile, std::max(kAlign, cap)}));
    uint64_t grain = kGrain;
    if (plan.axisCount >= 2 && plan.runBytes <= 64 && used > kGrain) {
        grain = kGrain / 2;
        const uint32_t last = plan.axisCount - 1;
        if (plan.srcStride[last - 1] == plan.runBytes && extentLast >= 32 &&
            (plan.runBytes == 1 || plan.runBytes == 2 || plan.runBytes == 4 || plan.runBytes == 8)) {
            grain = std::max(grain, std::min<uint64_t>(extentLast, kGrain / 32) * 32);
        }
    }
    if (plan.runBytes >= 32 && used > kGrain) grain = plan.runBytes <= 2048 ? 2048 : std::min<uint64_t>(kGrain, (plan.runBytes + 511ULL) / 512ULL * 512ULL);
    plan.blockCount = static_cast<uint32_t>(std::min<uint64_t>(cores, 1 + (used - 1) / grain));
    if (paddedRun && plan.srcStride[plan.axisCount - 1] - plan.runBytes <= UINT32_MAX) {
        plan.batchRuns = static_cast<uint32_t>(std::max<uint64_t>(1,
            std::min({uint64_t(4095), extentLast, plan.tileBytes / paddedRun})));
    }
    return true;
}

bool SmallPlan(const ConfusionTransposeDTilingData& p, uint64_t ub, CTDSmall& t)
{
    if (p.blockCount != 1 || p.totalBytes > kGrain) return false;
    if (!p.totalBytes) return true;
    t.total = static_cast<uint32_t>(p.totalBytes);
    t.run = static_cast<uint32_t>(p.runBytes);
    const uint32_t pitch = (t.run + 31) / 32 * 32;
    const uint32_t count = t.total / t.run;
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    if (count > 4095 || uint64_t(count) * pitch > ub - reserve) return false;
    t.tile = count * pitch;
    if (!p.axisCount) {
        t.groups = t.lines = t.blocks = 1;
        return true;
    }
    if (p.axisCount != 2 && p.axisCount != 3) return false;
    const uint32_t d = p.axisCount - 1;
    const uint32_t rows = static_cast<uint32_t>(p.extent[d]);
    const uint32_t cols = static_cast<uint32_t>(p.extent[d - 1]);
    if (p.srcStride[d - 1] != t.run || p.srcStride[d] != cols * t.run ||
        (d == 2 && p.srcStride[0] != rows * cols * t.run)) return false;
    if (t.run == 1 && rows >= 16 && rows < 32 && cols >= 32 && ub >= 32768) return false;
    // Regular matrices with enough rows and columns can use the vector tile.
    if ((t.run == 1 || t.run == 2 || t.run == 4 || t.run == 8) && rows >= 32 && cols * t.run >= 32 &&
        std::min(rows, cols) >= 24 && ub >= 32768) return false;
    t.groups = static_cast<uint16_t>(count / (rows * cols));
    const bool readRows = rows <= cols;
    t.lines = static_cast<uint16_t>(readRows ? rows : cols);
    t.blocks = static_cast<uint16_t>(readRows ? cols : rows);
    t.srcGap = readRows ? 0 : (cols - 1) * t.run;
    t.srcLine = readRows ? cols * t.run : t.run;
    t.ubLine = readRows ? pitch : rows * pitch;
    t.ubStride = static_cast<uint16_t>(readRows ? (rows - 1) * (pitch / 32) : 0);
    return true;
}

uint32_t SmallGatherHeight(const CTDSmall& t, uint32_t rows, uint32_t cols, uint32_t wordHint = 0)
{
    if (t.run < 2 || t.run >= 32 || (t.run % 2 != 0) || t.lines < 5 ||
        uint64_t(t.groups) * cols > 4095U) return 0;
    const uint32_t word = wordHint ? wordHint : (t.run % 4 == 0 ? 4U : 2U);
    uint32_t height = rows;
    if (rows % 8 != 0) {
        if (rows > 64) return 0;
        const uint32_t align = word == 2 ? 16U : 8U;
        height = (rows + align - 1U) / align * align;
    }
    const uint64_t outBytes = uint64_t(height) * cols * t.groups * t.run;
    const uint64_t need = ((t.total + 31U) / 32U * 32U) +
                          ((outBytes + 31U) / 32U * 32U) +
                          ((outBytes / word * 4U + 31U) / 32U * 32U);
    return need <= t.tile ? height : 0;
}

// A batch of independent short matrices can use one bounded Gather per core.
bool BatchGatherPlan(const ConfusionTransposeDTilingData& p, uint64_t ub,
                     uint32_t cores, CTDSmall& t, uint32_t wordHint = 0)
{
    // Larger unaligned tensors must retain the existing parallel 512B owners.
    if (p.axisCount != 3 || p.totalBytes < 16384 || p.totalBytes > uint64_t(cores) * 32768ULL ||
        p.extent[0] < 2 || p.extent[0] > cores || p.extent[0] >= 32768 ||
        (p.runBytes != 2 && p.runBytes != 4 && p.runBytes != 8)) return false;
    const uint64_t rows = p.extent[2], cols = p.extent[1];
    const uint64_t batch = rows * cols * p.runBytes;
    if (rows < 4 || rows >= 32 || cols < 8 || cols > 1024 ||
        batch < 2048 || batch > 32768 || batch % 512 ||
        p.srcStride[0] != batch || p.srcStride[1] != p.runBytes ||
        p.srcStride[2] != cols * p.runBytes) return false;
    if (ub <= 8192) return false;
    const uint64_t available = std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U;
    const uint32_t word = wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4U : 2U);
    const uint64_t perBatch = 2 * batch + batch / word * 4;
    if (perBatch > available) return false;
    uint32_t seedCols = 1;
    while ((rows * (p.runBytes / word) * seedCols) % 8) seedCols *= 2;
    if (cols % seedCols || rows * (p.runBytes / word) * seedCols > 256) return false;
    t.total = static_cast<uint32_t>(batch); t.run = static_cast<uint32_t>(p.runBytes);
    t.tile = static_cast<uint32_t>(available);
    t.srcGap = static_cast<uint32_t>(rows * (p.runBytes / word) * seedCols);
    t.srcLine = seedCols; t.ubLine = word;
    t.groups = static_cast<uint16_t>(std::min<uint64_t>(p.extent[0], available / perBatch));
    t.lines = static_cast<uint16_t>(rows); t.blocks = static_cast<uint16_t>(cols);
    t.ubStride = static_cast<uint16_t>(p.extent[0]);
    return t.groups != 0;
}

// Keep the established matrix kernel and dense-feature DMA paths unchanged.
// Flat Gather runs on its own dedicated key so its buffers and registers cannot
// enlarge CTD_SMALL, CTD_COMPACT, or CTD_STRIDED specializations.
bool FlatPlan(const ConfusionTransposeDTilingData& p, uint64_t ub,
              const CTDSmall* small, CTDFlat& f, uint32_t wordHint = 0)
{
    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 16 || p.totalBytes > 131072 ||
        p.runBytes < 2 || p.runBytes % 2 || p.runBytes % 32 == 0) return false;
    const bool smallGather = small && SmallGatherHeight(*small,
        static_cast<uint32_t>(p.extent[p.axisCount - 1]),
        static_cast<uint32_t>(p.extent[p.axisCount - 2]), wordHint);
    // Hundreds of sub-block rows otherwise require hundreds of short writes.
    // Preserve the small kernel when it already has an unpadded height.
    if (smallGather && (p.axisCount != 2 || p.extent[0] < 256 ||
                        p.extent[1] % 8 == 0 || p.extent[1] * p.runBytes >= 32)) return false;
    // Preserve the established matrix/feature paths where A/B found them faster.
    const uint32_t last = p.axisCount - 1;
    if (p.runBytes >= 128) return false;
    if ((p.totalBytes > 16384 || (p.totalBytes == 16384 && p.runBytes <= 4)) && p.axisCount <= 3 && p.extent[last] >= 32 && p.extent[last - 1] >= 24 &&
        p.srcStride[last - 1] == p.runBytes &&
        p.srcStride[last] == p.extent[last - 1] * p.runBytes &&
        (p.totalBytes > 32768 || (p.extent[last] * p.runBytes) % 32 == 0)) return false;
    const uint64_t word = wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4 : 2);
    const uint64_t words = p.totalBytes / word;
    uint64_t maxStride = 0;
    for (uint32_t d = 0; d < p.axisCount; ++d) maxStride = std::max(maxStride, p.srcStride[d]);
    // Every intermediate offset fits signed int32; the final offset is within x.
    if (words * maxStride + p.totalBytes > INT32_MAX) return false;
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    const uint64_t available = std::min<uint64_t>(ub - reserve, 184U * 1024U - 256U);
    const uint64_t newBudget = ub > 8192 ? std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U : 0;
    f.totalBytes = static_cast<uint32_t>(p.totalBytes); f.wordBytes = static_cast<uint32_t>(word);
    f.rank = p.axisCount; f.runBytes = static_cast<uint32_t>(p.runBytes);
    for (uint32_t d = 0; d < p.axisCount; ++d) {
        f.extent[d] = static_cast<uint32_t>(p.extent[d]);
        f.srcStride[d] = static_cast<uint32_t>(p.srcStride[d]);
    }
    uint64_t seed = p.runBytes / word;
    uint32_t axis = p.axisCount, group = 1;
    while (seed % 8 && axis) {
        --axis;
        const uint32_t need = 8 / static_cast<uint32_t>(seed & (0U - seed));
        group = p.extent[axis] % need == 0 ? need : static_cast<uint32_t>(p.extent[axis]);
        seed *= group;
    }
    const uint64_t input = (p.totalBytes + 31) / 32 * 32;
    if (!smallGather && seed % 8 == 0 && seed <= 64 && 2 * input + ((words * 4 + 31) / 32 * 32) <=
        (p.runBytes >= 64 ? newBudget : available)) {
        f.kind = 2; f.seedWords = static_cast<uint32_t>(seed); f.seedAxis = axis;
        f.seedGroup = group; f.tileWords = static_cast<uint32_t>(words); return true;
    }
    const uint64_t row = p.extent[last] * p.runBytes;
    const uint64_t out = p.totalBytes / row * ((row + 31) / 32 * 32);
    uint64_t rowSeed = p.runBytes / word;
    while (rowSeed % 8) rowSeed *= 2;
    const uint64_t validRow = row / word, rowGroups = validRow / rowSeed;
    const uint64_t scalarEntries = (rowGroups > 1 ? rowSeed + validRow % rowSeed : validRow) +
                                  ((row + 31) / 32 * 32 - row) / word;
    const bool cheapRow = smallGather || row >= 32 || (words <= 256 && row >= 16 && p.totalBytes / row <= 16) ||
                          (words <= 128 && row >= 8 && p.totalBytes / row <= 32);
    const uint64_t rowBudget = p.runBytes < 64 && words > 1024 && row >= 32 ? available : newBudget;
    const uint64_t maxScalar = (small && p.totalBytes / p.runBytes >= 64 && p.totalBytes / row * 4 <= p.totalBytes / p.runBytes) ? 384ULL : 192ULL;
    if (words > 32 && cheapRow && (p.runBytes < 64 || scalarEntries <= maxScalar) &&
        input + out + out / word * 4 <= rowBudget && p.totalBytes / row <= 4095) {
        f.kind = 1; f.tileWords = static_cast<uint32_t>(out / word); return true;
    }
    // Wider feature runs may use cheap integer LUTs, never vector quotient Gather.
    if (smallGather || p.runBytes >= 64) return false;
    const uint64_t chunk = 1024;
    const uint64_t scratch = 3 * ((chunk * 4 + 31) / 32 * 32);
    if (available <= input + scratch + 2 * kAlign) return false;
    uint64_t tile = std::min(words, (available - input - scratch) / (word + 4));
    tile -= tile % (32 / word);
    if (tile < 32 / word) return false;
    f.totalBytes = static_cast<uint32_t>(p.totalBytes);
    f.wordBytes = static_cast<uint32_t>(word);
    f.tileWords = static_cast<uint32_t>(tile);
    uint64_t divisor = p.runBytes / word, previous = p.runBytes;
    for (uint32_t d = p.axisCount; d > 0; --d) {
        const int64_t coefficient = static_cast<int64_t>(p.srcStride[d - 1]) -
                                    static_cast<int64_t>(previous);
        if (coefficient) {
            f.coefficient[f.axisCount] = static_cast<int32_t>(coefficient);
            f.inverse[f.axisCount] = 1.0f / static_cast<float>(divisor);
            ++f.axisCount;
        }
        divisor *= p.extent[d - 1];
        previous = p.srcStride[d - 1] * p.extent[d - 1];
    }
    return true;
}

// Experimental whole-UB path for existing SmallPlan DMA shapes only.
bool TinyGatherPlan(const ConfusionTransposeDTilingData& p, uint64_t ub,
                    const CTDSmall& small, CTDFlat& f, uint32_t wordHint = 0)
{
    if (p.totalBytes < 8192 || p.totalBytes > 16384 || p.axisCount < 2 || p.axisCount > 16 ||
        p.runBytes != 32 || ub <= 8192) return false;
    if (SmallGatherHeight(small, static_cast<uint32_t>(p.extent[p.axisCount - 1]),
                          static_cast<uint32_t>(p.extent[p.axisCount - 2]), wordHint)) return false;
    const uint32_t reads = small.groups > small.blocks ? uint32_t(small.lines) * small.blocks :
                                                       uint32_t(small.groups) * small.lines;
    const bool batchSource = small.groups > small.blocks;
    const uint32_t sourceStep = batchSource ? uint32_t(small.lines) * small.blocks * small.run :
                                             small.run + small.srcGap;
    // Contiguous GM bursts and 512B-step reads already favor the DMA path.
    if (reads < 12 || (!batchSource && !small.srcGap) || sourceStep % 512 == 0) return false;
    const uint64_t word = wordHint ? wordHint : (p.runBytes % 4 == 0 ? 4 : 2), words = p.totalBytes / word;
    const uint64_t capacity = ((p.totalBytes + 31) / 32 * 32);
    const uint64_t budget = std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U;
    if (words > 8192 || 2 * capacity + ((words * 4 + 31) / 32 * 32) > budget) return false;
    uint64_t seed = p.runBytes / word;
    uint32_t axis = p.axisCount, group = 1;
    while (seed % 8 && axis) {
        --axis;
        const uint32_t need = 8 / static_cast<uint32_t>(seed & (0U - seed));
        group = p.extent[axis] % need == 0 ? need : static_cast<uint32_t>(p.extent[axis]);
        seed *= group;
    }
    if (seed % 8 || seed > 64) return false;
    f.totalBytes = static_cast<uint32_t>(p.totalBytes); f.wordBytes = static_cast<uint32_t>(word);
    f.rank = p.axisCount; f.runBytes = static_cast<uint32_t>(p.runBytes);
    f.kind = 2; f.seedWords = static_cast<uint32_t>(seed); f.seedAxis = axis;
    f.seedGroup = group; f.tileWords = static_cast<uint32_t>(words);
    for (uint32_t d = 0; d < p.axisCount; ++d) {
        f.extent[d] = static_cast<uint32_t>(p.extent[d]);
        f.srcStride[d] = static_cast<uint32_t>(p.srcStride[d]);
    }
    return true;
}

// Byte payloads widen losslessly to half so the existing 16-bit Gather can
// reorder odd feature widths. Keep proven-fast byte DMA/Rect shapes unchanged.
bool BytePlan(const ConfusionTransposeDTilingData& p, uint64_t ub,
              const CTDSmall* small, CTDFlat& f)
{
    if (p.axisCount < 2 || p.axisCount > 16 || p.totalBytes < 16 || p.totalBytes > 16384 ||
        p.runBytes >= 32 || !(p.runBytes & 1U)) return false;
    if (small && uint64_t(small->groups) * small->lines <= 4) return false;
    const uint32_t last = p.axisCount - 1;
    if (p.runBytes == 1 && p.axisCount <= 3 && p.extent[last] >= 64 && p.extent[last] % 32 == 0 &&
        p.extent[last - 1] >= 32 && p.srcStride[last - 1] == 1 &&
        p.srcStride[last] == p.extent[last - 1]) return false;
    const uint64_t total = p.totalBytes;
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    const uint64_t available = std::min<uint64_t>(ub - reserve, 188U * 1024U);
    const uint64_t bytes = (total + 31) / 32 * 32;
    const uint64_t halfBytes = (total * 2 + 31) / 32 * 32;
    const uint64_t lutBytes = (total * 4 + 31) / 32 * 32;
    const uint64_t buffers = 2 * bytes + 2 * halfBytes + lutBytes;
    uint64_t seed = p.runBytes;
    uint32_t axis = p.axisCount, group = 1;
    while (seed % 8 && axis) {
        --axis;
        const uint32_t need = 8 / static_cast<uint32_t>(seed & (0U - seed));
        group = p.extent[axis] % need == 0 ? need : static_cast<uint32_t>(p.extent[axis]);
        seed *= group;
    }
    const bool useSeed = seed % 8 == 0 && seed <= 64;
    const uint64_t scratch = useSeed ? 0 : 3 * ((std::min<uint64_t>(total, 1024) * 4 + 31) / 32 * 32);
    if (buffers + scratch > available) return false;
    f.totalBytes = static_cast<uint32_t>(total); f.wordBytes = 1;
    f.tileWords = static_cast<uint32_t>(total); f.rank = p.axisCount;
    f.runBytes = static_cast<uint32_t>(p.runBytes); f.kind = useSeed ? 2 : 0;
    f.seedWords = useSeed ? static_cast<uint32_t>(seed) : 0;
    f.seedAxis = axis; f.seedGroup = group;
    for (uint32_t d = 0; d < p.axisCount; ++d) {
        f.extent[d] = static_cast<uint32_t>(p.extent[d]);
        f.srcStride[d] = static_cast<uint32_t>(p.srcStride[d]);
    }
    uint64_t divisor = p.runBytes, previous = p.runBytes;
    for (uint32_t d = p.axisCount; d > 0; --d) {
        const int64_t coefficient = 2 * (static_cast<int64_t>(p.srcStride[d - 1]) -
                                         static_cast<int64_t>(previous));
        if (coefficient) {
            f.coefficient[f.axisCount] = static_cast<int32_t>(coefficient);
            f.inverse[f.axisCount] = 1.0f / static_cast<float>(divisor);
            ++f.axisCount;
        }
        divisor *= p.extent[d - 1];
        previous = p.extent[d - 1] * p.srcStride[d - 1];
    }
    return true;
}

// Exact host-side port of v7.8 SelectGrid for CTDCompact (axisCount <= 4, <= 4GB).
// Runtime y % 512 ownership check remains on device in CTD_GRID.
template<class Plan>
bool SelectGridHost(const Plan& p, CTDGridMeta& g, uint32_t budget)
{
    const uint64_t totalBytes = p.totalBytes;
    if (p.axisCount < 2 || totalBytes < 16384 || totalBytes > UINT32_MAX) return false;
    if (!p.runBytes || p.runBytes >= 32 || (p.runBytes > 1 && p.runBytes % 2)) return false;
    const uint32_t last = p.axisCount - 1, run = p.runBytes;
    uint32_t fast = 0;
    while (fast < last && p.srcStride[fast] != run) ++fast;
    if (fast == last) return false;
    const uint32_t rows = p.extent[fast];
    const uint32_t inner = p.extent[last];
    const uint32_t total = p.totalBytes;
    const uint32_t word = run == 1 ? 1U : (run % 4 == 0 ? 4U : 2U);
    const uint32_t lanes = run / word;

    uint32_t step = run;
    for (uint32_t i = fast + 1; i <= last; ++i) step *= p.extent[i];
    const uint32_t align = p.blockCount == 1 ? 32U : 512U;
    const uint32_t lineUnit = 32U / (run & (0U - run));
    uint64_t best = UINT64_MAX;
    for (uint32_t span = 8; span <= 512; span *= 2) {
        const uint32_t block = span * run;
        if (block % 32 || step % block || (run == 1 && span % 32)) continue;
        // One core owns all writes to a shared 512-byte output region.
        const uint32_t perLine = align / std::min<uint32_t>(align, block & (0U - block));
        const bool wholeRow = block == step && ((rows * step) & (align - 1)) == 0;
        const uint32_t pack = wholeRow ? 1U : perLine;
        if (step % (pack * block)) continue;
        const uint32_t n2 = std::min(span, inner);
        if (span % n2 || inner % n2) continue;
        const uint32_t n1 = span / n2;
        if (n1 > 1 && (fast + 1 == last || p.extent[last - 1] % n1)) continue;
        const uint32_t groups = total / rows / (block * pack);
        if (!groups) continue;
        const uint32_t need = (p.blockCount - 1) / groups + 1;
        uint32_t width = std::min<uint32_t>(rows, 128);
        const uint32_t maxTableRows = 8192 / (span * lanes);
        const uint32_t tableBytes = run == 1 ? 0U : span * lanes * 4U;
        const uint32_t full = budget / (2 * block + tableBytes);
        if (run == 1 || full <= maxTableRows) {
            width = std::min(width, full);
        } else {
            width = std::min(width, (budget - maxTableRows * tableBytes) / (2 * block));
        }
        const uint32_t ownerUnit = wholeRow ? perLine : 1U;
        const uint32_t unit = std::max(ownerUnit, lineUnit);
        if (need > 1) {
            const uint32_t target = (rows - 1) / need + 1;
            width = std::min(width, ((target + unit - 1) / unit) * unit);
        }
        width -= width % unit;
        if (!width || p.srcStride[last] < width * run ||
            (n1 > 1 && p.srcStride[last - 1] < width * run)) continue;
        const uint32_t planes = (rows - 1) / width + 1;
        const uint32_t jobs = groups * planes;
        const uint32_t waves = (jobs - 1) / p.blockCount + 1;
        const uint32_t area = width * span;
        const uint32_t tableRows = std::min(width, maxTableRows);
        const uint32_t depth = waves > 1 && 4 * area * run + tableRows * tableBytes <= budget ? 2U : 1U;
        const uint64_t score = uint64_t(waves) * pack *
            (96 * (1 + std::min(n1, n2)) + span / 2 + width / 4 + area * run / 128 + 12 * (width / tableRows)) *
            (depth == 1 && waves > 1 ? 5ULL : 4ULL);
        if (score < best) {
            best = score;
            g = {span, width, rows, n2, planes, jobs, step, depth, tableRows, pack};
        }
    }
    return best != UINT64_MAX;
}

template<class T>
bool Store(gert::TilingContext* ctx, const T& data)
{
    auto* raw = ctx->GetRawTilingData();
    if (raw->GetCapacity() < sizeof(T)) return false;
    auto* dest = ctx->GetTilingData<T>();
    if (dest == nullptr) return false;
    *dest = data;
    raw->SetDataSize(sizeof(T));
    return true;
}
}  // namespace

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    auto* info = context->GetPlatformInfo();
    auto* raw = context->GetRawTilingData();
    auto* ws = context->GetWorkspaceSizes(1);
    if (info == nullptr || raw == nullptr || ws == nullptr) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(info);
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    ConfusionTransposeDTilingData plan{};
    if (!cores || ub < kAlign || !MakePlan(context, ub, cores, plan)) return ge::GRAPH_FAILED;
    ws[0] = 0;
    context->SetBlockDim(plan.blockCount);
    const uint32_t wordHint = ctd::ElementBytes(context->GetInputDesc(0)->GetDataType()) >= 4 ? 4U : 2U;
const uint32_t unit = ctd::ElementBytes(context->GetInputDesc(0)->GetDataType());
    if (plan.axisCount && plan.totalBytes && (unit == 1U || unit == 2U || unit == 4U) &&
        plan.totalBytes <= 128ULL * unit && raw->GetCapacity() >= sizeof(CTDTinyMap) && ub >= 4096U) {
        CTDTinyMap m{};
        m.bytes = static_cast<uint32_t>(plan.totalBytes);
        m.word = unit;
        for (uint32_t i=0; i<m.bytes; i+=unit) {
            uint64_t index = i / plan.runBytes, offset = i % plan.runBytes;
            for (uint32_t d=plan.axisCount; d && index; --d) {
                offset += (index % plan.extent[d-1]) * plan.srcStride[d-1];
                index /= plan.extent[d-1];
            }
            if (offset + unit > m.bytes) return ge::GRAPH_FAILED;
            m.offsets[i/unit] = static_cast<uint32_t>(unit == 1U ? 2U*offset : offset);
        }
        context->SetBlockDim(1);
        if (!Store(context,m)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_TINY));
        return ge::GRAPH_SUCCESS;
    }
    if (plan.axisCount > 4U && plan.batchRuns > 1U && plan.totalBytes <= 0x7fffffffULL &&
        raw->GetCapacity() >= sizeof(CTDExtGrid) && plan.runBytes <= 4U) {
        CTDExtGrid ext{};
        ext.plan = plan;
        if (SelectGridHost(plan, ext.grid, plan.tileBytes)) {
            if (!Store(context,ext)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_EXTGRID));
            return ge::GRAPH_SUCCESS;
        }
    }

    CTDSmall small{};
    const bool useSmall = SmallPlan(plan, ub, small);
    CTDFlat flat{};
    CTDSmall batch{};
    if (BatchGatherPlan(plan, ub, cores, batch, wordHint)) {
        context->SetBlockDim(batch.ubStride);
        if (!Store(context, batch)) return ge::GRAPH_FAILED;
        context->SetTilingKey(plan.totalBytes>81920?GET_TPL_TILING_KEY(CTD_BATCH_LARGE):GET_TPL_TILING_KEY(CTD_BATCH));
    } else if (FlatPlan(plan, ub, useSmall ? &small : nullptr, flat, wordHint)) {
        context->SetBlockDim(1);
        // A full group forms a 32-byte multiple. Limit setup to long runs
        // of equally spaced output rows with enough work to amortize it.
        if ((flat.kind == 1 || flat.kind == 0) && flat.rank == 2 && flat.extent[0] >= 120) {
            const uint32_t row = flat.extent[1] * flat.runBytes;
            if (row % 32) {
                const uint32_t group = 32U / (row & (0U - row));
                const uint32_t seed = group * row / flat.wordBytes;
                const uint64_t denseIn = (uint64_t(flat.totalBytes) + 31ULL) / 32ULL * 32ULL;
                const uint64_t denseIdx = (uint64_t(flat.totalBytes) / flat.wordBytes * 4ULL + 31ULL) / 32ULL * 32ULL;
                const uint64_t budget = ub > 8192 ? std::min<uint64_t>(ub - 8192, 184U * 1024U) - 256U : 0ULL;
                const uint64_t padOut = uint64_t(flat.extent[0]) * ((uint64_t(row) + 31ULL) / 32ULL * 32ULL);
                if (flat.extent[0] >= group && flat.extent[0] <= 4095 &&
                    2ULL * denseIn + denseIdx <= budget &&
                    denseIn + padOut + padOut / flat.wordBytes * 4ULL <= budget &&
                    seed <= 576 && (seed <= 288 || flat.extent[0] >= 120)) {
                    flat.kind = 3;
                    flat.seedGroup = group;
                    flat.seedWords = seed;
                }
            }
        }
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(flat.kind == 3 ? GET_TPL_TILING_KEY(CTD_MERGED_ROWS) :
                              flat.kind == 2 ? GET_TPL_TILING_KEY(CTD_SEED) :
                              flat.kind == 1 ? GET_TPL_TILING_KEY(CTD_ROW) : GET_TPL_TILING_KEY(CTD_FLAT));
    } else if (BytePlan(plan, ub, useSmall ? &small : nullptr, flat)) {
        context->SetBlockDim(1);
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_BYTE));
    } else if (useSmall && TinyGatherPlan(plan, ub, small, flat, wordHint)) {
        context->SetBlockDim(1);
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_SEED));
    } else if (useSmall) {
        const uint32_t gatherHeight = (small.total && plan.axisCount >= 2)
            ? SmallGatherHeight(small,
                                static_cast<uint32_t>(plan.extent[plan.axisCount - 1]),
                                static_cast<uint32_t>(plan.extent[plan.axisCount - 2]), wordHint)
            : 0U;
        if (gatherHeight && wordHint == 2) small.tile |= 0x80000000U;
        if (!Store(context, small)) return ge::GRAPH_FAILED;
        context->SetTilingKey(gatherHeight ? GET_TPL_TILING_KEY(CTD_SMALL_GATHER)
                                           : GET_TPL_TILING_KEY(CTD_SMALL));
    } else if (plan.axisCount <= 4 && plan.totalBytes <= UINT32_MAX) {
        CTDCompact t{};
        t.totalBytes = static_cast<uint32_t>(plan.totalBytes);
        t.runBytes = static_cast<uint32_t>(plan.runBytes);
        t.axisCount = plan.axisCount;
        t.tileBytes = plan.tileBytes;
        t.blockCount = plan.blockCount;
        t.batchRuns = plan.batchRuns;
        for (uint32_t i = 0; i < t.axisCount; ++i) {
            t.extent[i] = static_cast<uint32_t>(plan.extent[i]);
            t.srcStride[i] = static_cast<uint32_t>(plan.srcStride[i]);
        }
        t.slots = t.tileBytes == 32 ? 1 : QueueSlots(t.runBytes, t.axisCount ? t.extent[t.axisCount - 1] : 1);
        if (t.blockCount == 1 && t.batchRuns > 1) {
            const uint32_t count = t.totalBytes / t.runBytes;
            const uint64_t pitch = (plan.runBytes + 31) / 32 * 32;
            if (count <= 4095 && count * pitch <= t.slots * t.tileBytes) t.packedRuns = count;
        }
        CTDGridMeta grid{};
        if (t.runBytes >= 32 && ((t.runBytes % 32 == 0 && t.totalBytes >= 32768) || (t.totalBytes >= 16384 && t.blockCount > 1))) {
            if (!Store(context, t)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_NLAST));
        } else if (SelectGridHost(t, grid, t.tileBytes*t.slots)) {
            // Retile only standalone dense matrix batches. Never increase UB demand.
            if (t.axisCount == 3U && t.runBytes == 2U && t.srcStride[1] == 2U &&
                t.srcStride[2] == 2ULL * grid.rows && t.srcStride[2] <= 65535U &&
                t.srcStride[0] == uint64_t(grid.rows) * grid.step && grid.step <= 65535U &&
                grid.inner == grid.span && grid.width >= 16U && !(grid.width % 16U) &&
                grid.rows % grid.width && !(grid.rows % 16U) && grid.pack == 1U &&
                grid.step == grid.span * 2U && !(grid.step % 512U)) {
                uint32_t w = grid.width;
                while (w >= 16U && grid.rows % w) w -= 16U;
                if (w >= 16U) {
                    grid.width = w;
                    grid.jobs = (grid.jobs / grid.planes) * (grid.rows / w);
                    grid.planes = grid.rows / w;
                    if (grid.tableRows > w) grid.tableRows = w;
                }
            }
            CTDGrid gt{t, grid};
            if (!Store(context, gt)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_GRID));
        } else if (t.blockCount > 1 && (t.runBytes > 8 || t.axisCount < 2 || t.extent[t.axisCount - 1] < 16 || t.srcStride[t.axisCount - 2] != t.runBytes)) {
            if (!Store(context, t)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_NLAST));
        } else {
            if (!Store(context, t)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_COMPACT));
        }
    } else {
        if (!Store(context, plan)) return ge::GRAPH_FAILED;
        context->SetTilingKey(plan.batchRuns > 1 ? GET_TPL_TILING_KEY(CTD_STRIDED) : GET_TPL_TILING_KEY(CTD_SPANS));
    }
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ConfusionTransposeD).Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(Parse);
}  // namespace optiling
