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

    // 7 tile-sized buffers (counts, x, optional x32, others/shifted, mask, work, acc) <= 28*tile + 8KB overhead.
    const uint64_t capacity = std::min<uint64_t>(4096, (ub > 8192 ? ub - 8192 : ub / 2) / 32 / 8 * 8);
    const uint64_t tile = std::max<uint64_t>(8, std::min<uint64_t>(capacity, (static_cast<uint64_t>(c) + 7) / 8 * 8));

    const uint64_t un = static_cast<uint64_t>(n);
    const uint64_t uc = static_cast<uint64_t>(c);
    const uint64_t elemSize = dtype == ge::DT_FLOAT ? 4 : 2;
    uint64_t workers = 1;
    uint64_t wsSize = 0;

    // Keep small tensors (<= 2048 elements) single-core with ws[0]=0 to avoid ~3.5us SyncAll overhead.
    if (un > 0 && uc > 0 && (un * uc > 2048 || (un >= 2 && uc >= 256))) {
        const uint64_t countRowBytes = uc * 4;
        const uint64_t rawCountRowUnit = 512 / Gcd64(512, countRowBytes);
        const uint64_t rawGroups = (un + rawCountRowUnit - 1) / rawCountRowUnit;
        const uint64_t maxByWork = std::max<uint64_t>(1, (un * uc) / 256);
        const uint64_t targetWorkers = std::min<uint64_t>({static_cast<uint64_t>(cores), un, maxByWork});
        // Hybrid 512B Staging: parallel slotted for <= 1MB, Boundary-Only (1.00x GM traffic, no cap!) for > 1MB!
        const bool canStageCounts = true;
        const bool useFullSlotted = (un * uc <= 1048576ULL && uc < 2048ULL);
        const bool rawLimitsParallel = (rawCountRowUnit > 1ULL) &&
            ((un < cores && uc >= 512) || (rawGroups * 2ULL <= targetWorkers));
        const uint64_t effRowUnit = (canStageCounts && rawLimitsParallel) ? 1ULL : rawCountRowUnit;

        if (un < cores && uc >= 512 && effRowUnit == 1ULL) {
            const uint64_t subWorkers = std::min<uint64_t>(cores / un, std::max<uint64_t>(1, uc / 128));
            workers = un * subWorkers;
        } else if (un > effRowUnit) {
            const uint64_t groups = (un + effRowUnit - 1) / effRowUnit;
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores), groups, maxByWork});
        }

        if (workers > 1) {
            const bool intraRow = (workers > un);
            uint64_t yWsBytes = workers * 512;
            uint64_t maxRowsPerCore = 1;
            if (!intraRow) {
                const uint64_t groups = (un + effRowUnit - 1) / effRowUnit;
                maxRowsPerCore = ((groups + workers - 1) / workers) * effRowUnit;
                if (mode == 0) {
                    const uint64_t ySlotBytes = ((maxRowsPerCore * elemSize) + 511) / 512 * 512;
                    yWsBytes = workers * ySlotBytes;
                }
            }
            uint64_t countsStageBytes = 0;
            if (useFullSlotted) {
                if (intraRow) {
                    const uint64_t rowSlotBytes = ((uc * 4 + 511) / 512) * 512;
                    countsStageBytes = un * rowSlotBytes;
                } else {
                    const uint64_t workerSlotBytes = ((maxRowsPerCore * uc * 4 + 511) / 512) * 512;
                    countsStageBytes = workers * workerSlotBytes;
                }
            } else {
                // 1536B (384 int32s, 512B aligned) per writer: 192 head + 192 tail -> 32B-aligned interior always!
                countsStageBytes = workers * 1536ULL;
            }
            wsSize = yWsBytes + countsStageBytes;
        }
    }

    auto raw = ctx->GetRawTilingData();
    auto ws = ctx->GetWorkspaceSizes(1);
    if (!raw || !ws || raw->GetCapacity() < sizeof(MultilabelMarginLossTilingData)) return ge::GRAPH_FAILED;
    auto p = ctx->GetTilingData<MultilabelMarginLossTilingData>();
    if (!p) return ge::GRAPH_FAILED;
    *p = {un, uc, static_cast<uint64_t>(k), static_cast<uint64_t>(mode),
          static_cast<uint64_t>(dtype == ge::DT_BF16), tile, workers};
    raw->SetDataSize(sizeof(*p));
    ws[0] = wsSize ? (wsSize + platform.GetLibApiWorkSpaceSize()) : 0;
    ctx->SetBlockDim(workers);
    const bool useTinySmallKey = (workers == 1 && un >= 1 && uc > 0 && uc < 16 &&
                                  k > 0 && un * uc <= 2048 && un * static_cast<uint64_t>(k) <= 2048);
    if (useTinySmallKey) {
        if (dtype == ge::DT_FLOAT) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3));
        else if (dtype == ge::DT_BF16) ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_5));
        else ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_4));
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
