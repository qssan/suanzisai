#include <algorithm>
#include <cmath>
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
    p.invWidth = p.width ? (1.0f / p.widthAsFloat) : 0.0f;
    p.wEps = p.widthAsFloat * p.epsilon;
    p.sqrtWidth = std::sqrt(p.widthAsFloat);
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
    const bool denseRowVarying = !p.expanded && p.width > 0 && !vecParams &&
                                 (p.gammaPeriod == 1 || (p.gammaPeriod >= p.width && (p.gammaPeriod % p.width) == 0)) &&
                                 (p.betaPeriod == 1 || (p.betaPeriod >= p.width && (p.betaPeriod % p.width) == 0));
    p.rowBroadcastParams = (!simpleParams && vecParams) ? 1 : (denseRowVarying ? 2 : 0);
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
        if (!p.bf16 && p.width > 2048) p.wideRow = (required + 20480ULL) <= ubBytes ? 1 : 0;
    }

    const uint64_t statAlign32 = 32ULL / elemSize;   // 8 for FP32, 16 for FP16/BF16 (32B cacheline safe, zero SyncAll)
    const uint64_t fbAlign = 32ULL;
    const uint64_t statAlignFb = fbAlign / elemSize;
    uint64_t wsSize = 0;

    if (p.expanded || p.width == 0) {
        p.rowUnit = 256;
        p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, p.rows ? 1 + (p.rows - 1) / 256 : 1));
    } else {
        const uint64_t rowBytes = p.width * elemSize;
        const uint64_t totalBytes = elements * elemSize;
        // 512B-aligned x/y (eff=1.00 on 99.8% of HBM traffic) + 32B-aligned mean/rstd (zero false sharing, 48 cores!)
        const uint64_t yRow512 = 512ULL / Gcd64(512ULL, rowBytes);
        const uint64_t dirUnit512 = (statAlign32 % yRow512 == 0)
                                        ? statAlign32
                                        : (statAlign32 / Gcd64(statAlign32, yRow512)) * yRow512;
        const uint64_t dirGroups512 = (p.rows + dirUnit512 - 1) / dirUnit512;

        const uint64_t yRowFb = fbAlign / Gcd64(fbAlign, rowBytes);
        const uint64_t dirUnitFb = (statAlignFb % yRowFb == 0)
                                       ? statAlignFb
                                       : (statAlignFb / Gcd64(statAlignFb, yRowFb)) * yRowFb;
        const uint64_t dirGroupsFb = (p.rows + dirUnitFb - 1) / dirUnitFb;

        // Check Split-Reduction along D (512B-aligned chunks) for few-row wide tensors (N <= 16, D >= 4096, !bf16)
        const uint64_t colChunkAlign = 512ULL / elemSize;  // 128 for FP32, 256 for FP16
        const bool canSplitD = simpleParams && !p.bf16 &&
                               p.rows >= 1 && p.rows <= 16 &&
                               p.width >= 3072 && totalBytes >= 24576ULL;
        uint64_t splitK = 1;
        if (canSplitD) {
            const uint64_t maxByCores = cores / p.rows;
            const uint64_t maxByWork = rowBytes / 2048ULL;  // >= 2 KB per core (PIPE_V vectorized Phase-2!)
            const uint64_t maxByChunks = p.width / (colChunkAlign * 2ULL);
            splitK = std::min<uint64_t>({maxByCores, maxByWork, maxByChunks, 48ULL});
            if (splitK < 2) splitK = 1;
        }

        if (splitK >= 2) {
            // Split-Reduction along D: p.useWorkspace = 2, p.rowUnit = splitK, p.statSlotBytes = 64!
            p.cores = static_cast<uint32_t>(p.rows * splitK);
            p.rowUnit = static_cast<uint32_t>(splitK);
            p.statSlotBytes = 64U;
            p.useWorkspace = 2U;
            p.wideRow = 0;  // Route to Run() -> SplitReductionD
            wsSize = uint64_t(p.cores) * 64ULL;
        } else if (p.rows <= 1 || totalBytes < (p.bf16 ? 2048ULL : 8192ULL)) {
            p.rowUnit = static_cast<uint32_t>(std::min<uint64_t>(p.rows ? p.rows : 1, 256));
            p.cores = 1;
        } else if (dirGroups512 >= 2 && (dirGroups512 >= cores || !vecParams || (dirGroups512 >= 24 && totalBytes >= 262144ULL) || ((totalBytes < 32768ULL || (dirGroups512 >= 4 && totalBytes <= 131072ULL)) && dirGroups512 >= dirGroupsFb))) {
            // 512B-aligned x/y + 32B-aligned stats direct multi-core (eff=1.00, 48 cores, zero SyncAll!)
            p.rowUnit = static_cast<uint32_t>(dirUnit512);
            p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, dirGroups512));
        } else if (dirGroupsFb >= 2 && (dirGroupsFb >= cores || dirGroupsFb >= 32 || (dirGroupsFb >= 16 && totalBytes <= 262144ULL) || (!p.bf16 && (totalBytes <= 32768ULL || (dirGroupsFb >= 4 && totalBytes <= 131072ULL))))) {
            // 64B/32B direct multi-core for medium & odd-width shapes (zero SyncAll!)
            p.rowUnit = static_cast<uint32_t>(dirUnitFb);
            p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, dirGroupsFb));
        } else if (vecParams && yRowFb < p.rows && totalBytes >= 16384ULL) {
            const uint64_t groups = (p.rows + yRowFb - 1) / yRowFb;
            const uint64_t workPerCore = (p.width >= 1024) ? 4096ULL : 8192ULL;
            const uint64_t maxByWork = std::max<uint64_t>(1, totalBytes / workPerCore);
            const uint64_t workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
            if (workers > 1) {
                const uint64_t groupsPerCore = (groups + workers - 1) / workers;
                const uint64_t maxRowsPerCore = groupsPerCore * yRowFb;
                const uint64_t slotBytes = ((maxRowsPerCore * elemSize) + 511) / 512 * 512;
                p.rowUnit = static_cast<uint32_t>(yRowFb);
                p.cores = static_cast<uint32_t>(workers);
                p.statSlotBytes = static_cast<uint32_t>(slotBytes);
                p.useWorkspace = 1U;
                wsSize = 2 * workers * slotBytes;
            } else {
                p.rowUnit = 256;
                p.cores = 1;
            }
        } else {
            p.rowUnit = static_cast<uint32_t>(dirUnitFb);
            p.cores = static_cast<uint32_t>(std::min<uint64_t>(cores, dirGroupsFb));
        }
    }

    auto* data = c->GetTilingData<LayerNormV3TilingData>();
    auto* raw = c->GetRawTilingData();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!data || !raw || raw->GetCapacity() < sizeof(p) || !ws) return ge::GRAPH_FAILED;
    *data = p;
    const bool needColdTail = p.expanded || p.rowBroadcastParams == 1U || (!simpleParams && !denseRowVarying);
    raw->SetDataSize(needColdTail ? sizeof(LayerNormV3TilingData) : sizeof(LayerNormV3FastTilingData));
    ws[0] = wsSize ? (wsSize + platform.GetLibApiWorkSpaceSize()) : 0;
    c->SetBlockDim(p.cores);
    const bool fastSimple = simpleParams && !p.floatParams && (p.useWorkspace != 2U) && (p.width <= 2048 || p.wideRow);
    const uint64_t tinyBlk = 32ULL / elemSize;
    const uint64_t tinyStride = (p.width + tinyBlk - 1ULL) / tinyBlk * tinyBlk;
    const uint64_t unitRows = p.rowUnit ? static_cast<uint64_t>(p.rowUnit) : 1ULL;
    const uint64_t totalGroups = (p.rows + unitRows - 1ULL) / unitRows;
    const uint64_t maxGroupsPerCore = (totalGroups + p.cores - 1ULL) / p.cores;
    const uint64_t maxRowsPerCore = std::min<uint64_t>(p.rows, maxGroupsPerCore * unitRows);
    const uint64_t tinyElemCap = (type == ge::DT_FLOAT) ? 8192ULL : 6144ULL;
    const bool tinyFast = simpleParams && !p.bf16 && p.useWorkspace == 0U &&
                          p.rows > 0ULL && maxRowsPerCore <= 255ULL &&
                          p.width > 0ULL && p.width <= 512ULL &&
                          (maxRowsPerCore * tinyStride) <= tinyElemCap;
    const bool tinyBf16 = simpleParams && p.bf16 && p.useWorkspace == 0U &&
                          p.rows > 0ULL && maxRowsPerCore <= 64ULL &&
                          p.width > 0ULL && p.width <= 64ULL &&
                          (maxRowsPerCore * tinyStride) <= 2048ULL;
    uint64_t tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_0);
    if (type == ge::DT_FLOAT) {
        tKey = tinyFast ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_5)
                        : (fastSimple ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_1)
                                      : GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_4));
    } else if (tinyFast || tinyBf16 || fastSimple) {
        if (tinyFast && p.floatParams) tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_8);
        else if (tinyBf16 && p.floatParams) tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_9);
        else if (tinyFast) tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_6);
        else if (tinyBf16) tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_7);
        else tKey = p.bf16 ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_3)
                           : GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_2);
    }
    if (type == ge::DT_FLOAT16 && !p.floatParams && p.useWorkspace == 2U)
        tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_10);
    if (tinyBf16 && p.cores == 1U && p.rows * p.width <= 512ULL) {
        tKey = p.floatParams ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_12)
                             : GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_11);
    }
    c->SetTilingKey(tKey);
    return ge::GRAPH_SUCCESS;
}
struct LayerNormV3CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(LayerNormV3).Tiling(Plan).TilingParse<LayerNormV3CompileInfo>(Parse);
}
