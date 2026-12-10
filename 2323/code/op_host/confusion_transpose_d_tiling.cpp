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

// For rank 2/3 only, slot 3 is outside the active axes. Zero requests the v2 path.
// extent[3] stores tile height; srcStride[3] packs buffer depth and tile columns.
void SelectMatrixTile(CTDCompact& p, uint64_t ub)
{
    if (p.axisCount < 2 || p.axisCount > 3 || p.totalBytes < 32768) return;
    const uint32_t d = p.axisCount - 1, run = p.runBytes;
    if (run < 2 || run >= 32 || run % 2) return;
    const uint32_t rows = p.extent[d], cols = p.extent[d - 1];
    const uint64_t plane = uint64_t(rows) * cols * run;
    if (p.srcStride[d - 1] != run || p.srcStride[d] != uint64_t(cols) * run ||
        (d == 2 && p.srcStride[0] != plane) || cols < 4 || rows < 16) return;
    const uint32_t batches = static_cast<uint32_t>(p.totalBytes / plane);
    const uint32_t word = run % 4 == 0 ? 4 : 2;
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    uint64_t best = UINT64_MAX;
    for (uint32_t h = 16; h <= 512 && h <= rows; h *= 2) {
        for (uint32_t w = 4; w <= 256 && w <= cols; w *= 2) {
            const uint32_t line = w * run, outLine = h * run;
            if (line < 32 || line % 32) continue;
            const uint32_t size = h * line, indices = run <= 4 ? 0 : size / word * 4;
            if (uint64_t(2) * size + indices > ub - reserve) continue;
            const uint32_t nr = (rows - 1) / h + 1, nc = (cols - 1) / w + 1;
            const bool split = (uint64_t(rows) * run) % 512 == 0 && outLine % 512 == 0;
            if (!split && uint64_t(w) * rows * run % 512) continue;
            if (!split && batches > 1 && plane % 512) continue;
            const uint64_t owners = uint64_t(batches) * nc * (split ? nr : 1);
            if (owners < p.blockCount) continue;
            const uint64_t rounds = (owners + p.blockCount - 1) / p.blockCount;
            const uint64_t tiles = rounds * (split ? 1 : nr);
            // Per busiest core: two descriptors per tile, shorter bursts cost more.
            // Charge the index build once per core and all vector lanes in the row tail.
            const uint32_t depth = tiles > 1 && uint64_t(4) * size + indices <= ub - reserve ? 2 : 1;
            const uint32_t penalty = tiles > 1 && depth == 1 ? 5 : 4;
            const uint32_t vectors = run <= 4 ? std::min(h / 16, line / 32) : 1;
            const uint64_t cost = tiles * (384 + h + w + size / 128 + 48 * vectors) * penalty +
                                  indices / 64 + rounds * 32;
            if (cost < best) {
                best = cost;
                p.extent[3] = h;
                p.srcStride[3] = w | (depth << 16);
            }
        }
    }
}

// Keep the established matrix kernel and dense-feature DMA paths unchanged.
// Flat Gather reuses the full-plan key so its buffers and registers cannot
// enlarge the existing CTD_SMALL/CTD_COMPACT kernel specializations.
bool FlatPlan(const ConfusionTransposeDTilingData& p, uint64_t ub, const CTDSmall* small)
{
    if (p.blockCount != 1 || p.axisCount < 2 || p.totalBytes < 128 || p.totalBytes > kGrain ||
        p.runBytes < 2 || p.runBytes % 2 || p.runBytes % 32 == 0) return false;
    if (!small && p.axisCount < 3 && p.runBytes < 32) return false;
    const uint64_t rowBytes = p.extent[p.axisCount - 1] * p.runBytes;
    const uint64_t pitch = (rowBytes + 31) / 32 * 32;
    const uint64_t count = p.totalBytes / rowBytes;
    const uint64_t word = p.runBytes % 4 == 0 ? 4 : 2;
    const uint64_t output = count * pitch;
    const uint64_t needed = (p.totalBytes + 31) / 32 * 32 + output + output / word * 4;
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    if (count > 4095 || needed > ub - reserve || needed > 188U * 1024U) return false;
    if (small) {
        const uint32_t d = p.axisCount - 1;
        const uint32_t rows = static_cast<uint32_t>(p.extent[d]);
        const uint32_t cols = static_cast<uint32_t>(p.extent[d - 1]);
        if (small->run < 32 && small->lines >= 5 && uint64_t(small->groups) * cols <= 4095) {
            uint32_t height = rows;
            if (rows % 8) {
                if (rows > 64) return true;
                const uint32_t align = small->run % 4 ? 16 : 8;
                height = (rows + align - 1) / align * align;
            }
            const uint64_t out = uint64_t(height) * cols * small->groups * small->run;
            const uint64_t gather = (p.totalBytes + 31) / 32 * 32 + (out + 31) / 32 * 32 +
                                    (out / word * 4 + 31) / 32 * 32;
            if (gather <= small->tile) return false;
        }
    }
    return true;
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
    CTDSmall small{};
    const bool useSmall = SmallPlan(plan, ub, small);
    if (FlatPlan(plan, ub, useSmall ? &small : nullptr)) {
        plan.tileBytes = 0;  // Reserved sentinel: a complete, capacity-checked Gather tile.
        if (!Store(context, plan)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_STRIDED));
    } else if (useSmall) {
        if (!Store(context, small)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_SMALL));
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
        SelectMatrixTile(t, ub);
        if (!Store(context, t)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_COMPACT));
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
