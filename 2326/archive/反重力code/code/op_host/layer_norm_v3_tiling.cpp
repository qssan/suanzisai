#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#define LN_HOST_SHAPES
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"

namespace optiling {
static bool Multiply(uint64_t& n, uint64_t v)
{
    if (v && n > static_cast<uint64_t>(INT64_MAX) / v) return false;
    n *= v;
    return true;
}

static uint64_t Gcd64(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

// The reference appends the same number of singleton dimensions to both parameters.
static bool MapParameter(const gert::Shape& s, int tail, const LayerNormV3TilingData& p,
                         uint64_t* stride, uint64_t& period)
{
    int start = static_cast<int>(p.rank) - tail - static_cast<int>(s.GetDimNum());
    if (start < 0) return false;
    uint64_t size = 1;
    bool dense = true, sawBroadcast = false;
    for (int i = static_cast<int>(p.rank) - 1; i >= 0; --i) {
        int j = i - start;
        int64_t v = j >= 0 && j < static_cast<int>(s.GetDimNum()) ? s.GetDim(j) : 1;
        if (v < 0 || (v != 1 && static_cast<uint64_t>(v) != p.shape[i])) return false;
        stride[i] = v == 1 ? 0 : size;
        if (v == 1 && p.shape[i] > 1) sawBroadcast = true;
        if (v > 1 && sawBroadcast) dense = false;
        if (!Multiply(size, v)) return false;
    }
    period = dense ? size : 0;
    return true;
}

static ge::graphStatus Plan(gert::TilingContext* c)
{
    LayerNormV3TilingData p{};
    const auto* attrs = c->GetAttrs();
    if (!attrs || !attrs->GetInt(0) || !c->GetPlatformInfo()) return ge::GRAPH_FAILED;
    for (int i = 0; i < 3; ++i) {
        if (!c->GetInputShape(i) || !c->GetInputDesc(i)) return ge::GRAPH_FAILED;
    }
    const auto& x = c->GetInputShape(0)->GetStorageShape();
    const auto& gamma = c->GetInputShape(1)->GetStorageShape();
    const auto& beta = c->GetInputShape(2)->GetStorageShape();
    uint32_t axis = 0;
    int tail = 0;
    gert::Shape y;
    if (!layer_norm_host::Axis(x, *attrs->GetInt(0), axis) ||
        !layer_norm_host::Output(x, gamma, beta, axis, y, tail)) return ge::GRAPH_FAILED;
    p.rank = y.GetDimNum();
    p.expanded = !(y == x);
    p.outputSize = 1;
    for (uint32_t i = 0; i < p.rank; ++i) {
        if (y.GetDim(i) < 0) return ge::GRAPH_FAILED;
        p.shape[i] = y.GetDim(i);
        if (!Multiply(p.outputSize, p.shape[i])) return ge::GRAPH_FAILED;
    }
    p.epsilon = attrs->GetFloat(2) ? *attrs->GetFloat(2) : 1e-5f;
    p.rows = p.width = 1;
    for (uint32_t i = 0; i < x.GetDimNum(); ++i) {
        if (x.GetDim(i) < 0) return ge::GRAPH_FAILED;
        if (!Multiply(i < axis ? p.rows : p.width, x.GetDim(i))) return ge::GRAPH_FAILED;
    }
    p.widthAsFloat = static_cast<float>(p.width);
    uint64_t elements = p.rows;
    if (!Multiply(elements, p.width)) return ge::GRAPH_FAILED;
    uint64_t xPeriod = 0;
    if (!MapParameter(x, 0, p, p.xStride, xPeriod)) return ge::GRAPH_FAILED;
    if (!MapParameter(gamma, tail, p, p.gammaStride, p.gammaPeriod) ||
        !MapParameter(beta, tail, p, p.betaStride, p.betaPeriod)) return ge::GRAPH_FAILED;
    auto type = c->GetInputDesc(0)->GetDataType();
    auto paramType = c->GetInputDesc(1)->GetDataType();
    if (paramType != c->GetInputDesc(2)->GetDataType()) return ge::GRAPH_FAILED;
    if (paramType != type && paramType != ge::DT_FLOAT) return ge::GRAPH_FAILED;
    p.floatParams = paramType != type;
    p.bf16 = type == ge::DT_BF16;
    if (type != ge::DT_FLOAT && type != ge::DT_FLOAT16 && !p.bf16) return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    auto cores = platform.GetCoreNumAiv();
    if (!cores || ubBytes < 16384) return ge::GRAPH_FAILED;
    p.ubBytes = static_cast<uint32_t>(std::min<uint64_t>(ubBytes, UINT32_MAX));

    const uint64_t elemSize = (type == ge::DT_FLOAT) ? 4 : 2;
    const uint64_t alignedW = (p.width + 7) / 8 * 8;

    // Check if gamma and beta only depend on normalized axes (identical on every row).
    bool rowOnlyParams = !p.expanded && p.width > 0;
    uint64_t gElems = 1, bElems = 1;
    if (rowOnlyParams) {
        for (uint32_t d = 0; d < p.rank; ++d) {
            if (d < axis) {
                if (p.gammaStride[d] != 0 || p.betaStride[d] != 0) {
                    rowOnlyParams = false;
                    break;
                }
            } else {
                if (p.gammaStride[d] != 0) gElems *= p.shape[d];
                if (p.betaStride[d] != 0) bElems *= p.shape[d];
            }
        }
    }
    const bool simpleParams = !p.expanded && p.width > 0 &&
                              (p.gammaPeriod == 1 || p.gammaPeriod == p.width) &&
                              (p.betaPeriod == 1 || p.betaPeriod == p.width);
    const bool vecParams = simpleParams || (rowOnlyParams && gElems <= p.width && bElems <= p.width);
    p.rowBroadcastParams = (!simpleParams && vecParams) ? 1 : 0;
    p.gammaElems = static_cast<uint32_t>(std::min<uint64_t>(gElems, UINT32_MAX));
    p.betaElems = static_cast<uint32_t>(std::min<uint64_t>(bElems, UINT32_MAX));

    if (vecParams && p.width > 0 && p.width <= 8192) {
        // Check if single-row (wideRow) fits in UB when width > 2048 (or 4096 for fp32).
        const uint64_t gSlots = (p.gammaPeriod == 1) ? 8 : alignedW;
        const uint64_t bSlots = (p.betaPeriod == 1) ? 8 : alignedW;
        const uint64_t ioExtra = (type == ge::DT_FLOAT) ? 0 : 2 * alignedW * 2;
        const uint64_t paramRawExtra = (type == ge::DT_FLOAT && !p.rowBroadcastParams)
                                           ? 0
                                           : (gSlots + bSlots) * (p.floatParams ? 4 : elemSize);
        const uint64_t required = (2 * alignedW + gSlots + bSlots) * 4 + ioExtra + paramRawExtra + 4096 + 12288;
        if (!p.bf16 && p.width > 2048) p.wideRow = required <= ubBytes ? 1 : 0;
    }

    const uint64_t statAlignRows = 512 / elemSize;  // 128 for FP32, 256 for FP16/BF16
    uint64_t wsSize = 0;

    if (p.expanded || p.width == 0) {
        p.rowUnit = 256;
        p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, p.rows ? 1 + (p.rows - 1) / 256 : 1));
    } else {
        const uint64_t rowBytes = p.width * elemSize;
        const uint64_t yRowUnit = 512 / Gcd64(512, rowBytes);
        const uint64_t totalBytes = elements * elemSize;

        if (p.rows <= 1 || totalBytes < 8192) {
            p.rowUnit = static_cast<uint32_t>(std::min<uint64_t>(p.rows ? p.rows : 1, 256));
            p.cores = 1;
        } else if (p.rows >= 2 * statAlignRows && yRowUnit <= statAlignRows &&
                   (p.rows >= statAlignRows * cores || totalBytes <= 262144)) {
            // Direct multi-core partition aligned to statAlignRows (128/256): zero workspace, zero SyncAll!
            const uint64_t unit = (statAlignRows % yRowUnit == 0)
                                      ? statAlignRows
                                      : (statAlignRows / Gcd64(statAlignRows, yRowUnit)) * yRowUnit;
            const uint64_t groups = (p.rows + unit - 1) / unit;
            p.rowUnit = static_cast<uint32_t>(unit);
            p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, groups));
        } else if (vecParams && yRowUnit < p.rows && totalBytes >= 16384) {
            // Medium row count (e.g. 4x4096, 4x8192, 16x2048, 128x256):
            // Partition y on 512B-aligned rowUnit boundaries across cores, gather tiny mean/rstd via workspace.
            const uint64_t groups = (p.rows + yRowUnit - 1) / yRowUnit;
            const uint64_t workPerCore = (p.width >= 1024) ? 4096ULL : 8192ULL;
            const uint64_t maxByWork = std::max<uint64_t>(1, totalBytes / workPerCore);
            const uint64_t workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
            if (workers > 1) {
                const uint64_t groupsPerCore = (groups + workers - 1) / workers;
                const uint64_t maxRowsPerCore = groupsPerCore * yRowUnit;
                const uint64_t slotBytes = ((maxRowsPerCore * elemSize) + 511) / 512 * 512;
                p.rowUnit = static_cast<uint32_t>(yRowUnit);
                p.cores = static_cast<uint32_t>(workers);
                p.statSlotBytes = static_cast<uint32_t>(slotBytes);
                p.useWorkspace = 1;
                wsSize = 2 * workers * slotBytes;
            } else {
                p.rowUnit = 256;
                p.cores = 1;
            }
        } else {
            p.rowUnit = 256;
            p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, 1 + (p.rows - 1) / 256));
        }
    }

    auto* data = c->GetTilingData<LayerNormV3TilingData>();
    auto* raw = c->GetRawTilingData();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!data || !raw || raw->GetCapacity() < sizeof(p) || !ws) return ge::GRAPH_FAILED;
    *data = p;
    raw->SetDataSize(sizeof(p));
    ws[0] = wsSize ? (wsSize + platform.GetLibApiWorkSpaceSize()) : 0;
    c->SetBlockDim(p.cores);
    c->SetTilingKey(type == ge::DT_FLOAT ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_1)
                                         : GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}
struct LayerNormV3CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(LayerNormV3).Tiling(Plan).TilingParse<LayerNormV3CompileInfo>(Parse);
}
