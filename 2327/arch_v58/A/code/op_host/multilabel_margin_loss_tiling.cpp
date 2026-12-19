#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#define MML_HOST
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#undef MML_HOST
#include "../op_kernel/multilabel_margin_loss_tiling_key.h"

namespace optiling {
static uint64_t Gcd64(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

static ge::graphStatus Plan(gert::TilingContext* ctx)
{
    auto xs = ctx->GetInputShape(0);
    auto ts = ctx->GetInputShape(1);
    auto xd = ctx->GetInputDesc(0);
    auto td = ctx->GetInputDesc(1);
    if (!xs || !ts || !xd || !td || !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto& x = xs->GetStorageShape();
    const auto& target = ts->GetStorageShape();
    if (x.GetDimNum() != 2 || target.GetDimNum() != 2 || x.GetDim(0) != target.GetDim(0)) return ge::GRAPH_FAILED;
    const int64_t n = x.GetDim(0), c = x.GetDim(1), k = target.GetDim(1);
    if (n < 0 || c < 0 || k < 0 || n > INT32_MAX || c > INT32_MAX || k > INT32_MAX) return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    const int mode = mml::Reduction(attrs ? attrs->GetStr(0) : nullptr);
    const auto dtype = xd->GetDataType();
    if (mode < 0 || td->GetDataType() != ge::DT_INT32 ||
        (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16)) return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    if (!cores || ub < 2048) return ge::GRAPH_FAILED;

    const uint64_t capacity = std::min<uint64_t>(4096, (ub > 8192 ? ub - 8192 : ub / 2) / 32 / 8 * 8);
    const uint64_t tile = std::max<uint64_t>(8, std::min<uint64_t>(capacity, (static_cast<uint64_t>(c) + 7) / 8 * 8));

    const uint64_t un = static_cast<uint64_t>(n);
    const uint64_t uc = static_cast<uint64_t>(c);
    const uint64_t uk = static_cast<uint64_t>(k);
    const uint64_t elemSize = dtype == ge::DT_FLOAT ? 4 : 2;
    const uint64_t yRowUnit = 32ULL / elemSize;
    uint64_t workers = 1;
    uint64_t wsSize = 0;
    uint64_t maxRowsHost = un;

    if (un > 0 && uc > 0 && ((un >= 8ULL && uc >= 32ULL && un * uc >= 512ULL) || un * uc > 2048ULL || (un >= 2ULL && uc >= 256ULL) || (un >= 4ULL && uc >= 32ULL && un * uc >= 1024ULL) || (mode == 0 && uc < 32ULL && un >= 2ULL * yRowUnit && un * uc >= 512ULL))) {
        const uint64_t countRowBytes = uc * 4ULL;
        const uint64_t rawCountRowUnit = 32ULL / Gcd64(32ULL, countRowBytes);
        const uint64_t rawGroups = (un + rawCountRowUnit - 1ULL) / rawCountRowUnit;
        const uint64_t workDiv = (mode == 0) ? ((uc >= 128ULL) ? 256ULL : 128ULL) : 64ULL;
        const uint64_t maxByWork = std::max<uint64_t>(1ULL, (un * uc) / workDiv);
        const uint64_t targetWorkers = std::min<uint64_t>({static_cast<uint64_t>(cores), un, maxByWork});
        const uint64_t groupsY = (un + yRowUnit - 1ULL) / yRowUnit;
        const bool useDirectYUnit = (mode == 0) && (un >= 2ULL * yRowUnit) &&
            ((uc >= 32ULL && uc <= 512ULL && groupsY * 2ULL >= targetWorkers) || groupsY >= targetWorkers || (groupsY >= 24ULL && groupsY * 2ULL >= targetWorkers) ||
             (groupsY >= 16ULL && un * uc <= 65536ULL) ||
             (groupsY >= 4ULL && uc < 32ULL && un * uc <= 4096ULL));

        uint64_t effRowUnit = rawCountRowUnit;
        if (useDirectYUnit) {
            effRowUnit = yRowUnit;
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groupsY, maxByWork});
        } else {
            const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
                ((un < cores && uc >= 512ULL) || (rawGroups * 2ULL <= targetWorkers));
            effRowUnit = rawLimitsParallel ? 1ULL : rawCountRowUnit;
            if (un < cores && (uc > 4096ULL || (un == 1ULL && uc >= 512ULL)) && effRowUnit == 1ULL) {
                const uint64_t subWorkers = std::min<uint64_t>(cores / un, std::max<uint64_t>(1ULL, uc / 128ULL));
                workers = un * subWorkers;
            } else if (un > effRowUnit) {
                const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
            }
        }

        if (mode != 0 && un >= 8ULL && uc >= 32ULL && uc <= 512ULL && !(uc % 4ULL)) {
            effRowUnit = rawCountRowUnit;
            const uint64_t workCores = std::max<uint64_t>(2ULL, (un * uc) / 64ULL);
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores),rawGroups,workCores});
        }
        if (workers > 1ULL) {
            if (workers <= un) {
                const uint64_t groupsH = (un + effRowUnit - 1ULL) / effRowUnit;
                maxRowsHost = ((groupsH + workers - 1ULL) / workers) * effRowUnit;
            } else {
                maxRowsHost = 1ULL;
            }
            const bool intraRow = (workers > un);
            const bool hostDirectY = (mode == 0 && !intraRow && un >= 2ULL * yRowUnit && workers <= groupsY);
            uint64_t sortWsBytes = 0ULL;
            if (uc > 4096ULL && uc <= 16384ULL) {
                const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
                const uint64_t sortWriters = intraRow ? un : workers;
                sortWsBytes = sortWriters * nTilesWs * 32768ULL;
            }
            if (mode == 0 && !hostDirectY && !intraRow && uc >= 32ULL && uc <= 512ULL && !(uc % 8ULL)) {
                wsSize = workers * ((maxRowsHost * elemSize + 31ULL) / 32ULL * 32ULL);
            } else if (mode != 0 && !intraRow && uc >= 32ULL && uc <= 4096ULL &&
                (!(uc % 8ULL) || (un >= 8ULL && uc <= 512ULL && !(uc % 4ULL)))) {
                wsSize = workers * 32ULL;
            } else if (hostDirectY) {
                wsSize = sortWsBytes;
            } else {
                const uint64_t minWorkerElems = intraRow ? uc : ((un / workers) * uc);
                const bool useFullSlotted = (un * uc <= 1048576ULL && minWorkerElems < 768ULL);
                uint64_t yWsBytes = workers * 512ULL;
                uint64_t maxRowsPerCore = 1ULL;
                if (!intraRow) {
                    const uint64_t groups = (un + effRowUnit - 1ULL) / effRowUnit;
                    maxRowsPerCore = ((groups + workers - 1ULL) / workers) * effRowUnit;
                    if (mode == 0) {
                        const uint64_t ySlotBytes = ((maxRowsPerCore * elemSize) + 511ULL) / 512ULL * 512ULL;
                        yWsBytes = workers * ySlotBytes;
                    }
                }
                uint64_t countsStageBytes = 0ULL;
                if (useFullSlotted) {
                    if (intraRow) {
                        const uint64_t rowSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = un * rowSlotBytes;
                    } else {
                        const uint64_t workerSlotBytes = ((maxRowsPerCore * uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                        countsStageBytes = workers * workerSlotBytes;
                    }
                } else {
                    countsStageBytes = workers * 1536ULL;
                }
                uint64_t histWsBytes = 0ULL;
                if (intraRow && (workers / un) >= 4ULL && uc >= 64ULL && uc <= 4096ULL && uk >= 1024ULL) {
                    const uint64_t histSlotBytes = ((uc * 4ULL + 511ULL) / 512ULL) * 512ULL;
                    histWsBytes = workers * histSlotBytes + workers * 512ULL;
                }
                wsSize = yWsBytes + countsStageBytes + sortWsBytes + histWsBytes;
            }
        }
    }
    if (workers == 1ULL && uc > 4096ULL && uc <= 16384ULL) {
        const uint64_t nTilesWs = (uc + 4095ULL) / 4096ULL;
        wsSize = nTilesWs * 32768ULL;
    }

    auto raw = ctx->GetRawTilingData();
    auto ws = ctx->GetWorkspaceSizes(1);
    if (!raw || !ws || raw->GetCapacity() < sizeof(MultilabelMarginLossTilingData)) return ge::GRAPH_FAILED;
    auto p = ctx->GetTilingData<MultilabelMarginLossTilingData>();
    if (!p) return ge::GRAPH_FAILED;
    *p = {un, uc, uk, static_cast<uint64_t>(mode),
          static_cast<uint64_t>(dtype == ge::DT_BF16), tile, workers};
    raw->SetDataSize(sizeof(*p));
    ws[0] = wsSize ? (wsSize + platform.GetLibApiWorkSpaceSize()) : 0;
    ctx->SetBlockDim(workers);
    const bool useTinySmallKey = (workers == 1ULL && un >= 1ULL && uc > 0ULL && k > 0 &&
                                  ((uc < 16ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) ||
                                   (uc >= 16ULL && uc <= 256ULL && un <= 64ULL &&
                                    un * uc <= 2048ULL && un * uk <= 2048ULL)));
    bool useFastBatchKey = false;
    if (!useTinySmallKey && un >= 1ULL && uc >= 16ULL && uc <= 512ULL && uk > 0ULL && uk <= 2048ULL && workers <= un) {
        if (workers == 1ULL && un <= 255ULL && un * uc <= 2048ULL && un * uk <= 2048ULL) {
            useFastBatchKey = true;
        } else {
            const uint64_t blockElemsH = 32ULL / elemSize;
            const uint64_t cStrideH = (uc + blockElemsH - 1ULL) / blockElemsH * blockElemsH;
            uint64_t capBH = 2048ULL / cStrideH;
            if (2048ULL / uk < capBH) capBH = 2048ULL / uk;
            if (maxRowsHost < capBH) capBH = maxRowsHost;
            if (128ULL < capBH) capBH = 128ULL;
            if (capBH >= 2ULL) useFastBatchKey = true;
        }
    }
    const bool hostHasParHist = (workers > 1ULL && workers > un && (workers / un) >= 4ULL &&
                                 uc >= 64ULL && uc <= 4096ULL && uk >= 1024ULL);
    const bool useSingleTileRowKey = (!useTinySmallKey && !useFastBatchKey && !hostHasParHist &&
                                      uc >= 16ULL && uc <= tile);
    if (useTinySmallKey) {
        if (dtype == ge::DT_FLOAT) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3));
        else if (dtype == ge::DT_BF16) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_5));
        else ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_4));
    } else if (useFastBatchKey) {
        if (dtype == ge::DT_FLOAT) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_6));
        else if (dtype == ge::DT_BF16) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_8));
        else ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_7));
    } else if (useSingleTileRowKey) {
        if (dtype == ge::DT_FLOAT) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_9));
        else if (dtype == ge::DT_BF16) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_11));
        else ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_10));
    } else {
        if (dtype == ge::DT_FLOAT) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_1));
        else if (dtype == ge::DT_BF16) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_2));
        else ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_0));
    }
    return ge::GRAPH_SUCCESS;
}
struct MultilabelMarginLossCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MultilabelMarginLoss).Tiling(Plan).TilingParse<MultilabelMarginLossCompileInfo>(Parse);
}
