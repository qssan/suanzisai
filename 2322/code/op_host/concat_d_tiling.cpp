#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/shape.h"
#include "graph/types.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {
namespace {
constexpr uint64_t kBytesPerCore = 32 * 1024;
constexpr bool kEnableBatchedRows = true;
constexpr uint64_t kMaxTileBytes = 64 * 1024;
constexpr uint64_t kBlockBytes = 32;

bool Multiply(uint64_t& product, uint64_t factor)
{
    const auto limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    if (factor != 0 && product > limit / factor) return false;
    product *= factor;
    return true;
}

bool PlanLayout(gert::TilingContext* context, ConcatDTilingData& plan)
{
    const auto* port = context->GetIrInputInstanceInfo(0);
    const auto* attrs = context->GetAttrs();
    const auto* rawAxis = attrs == nullptr ? nullptr : attrs->GetInt(0);
    const auto* outShape = context->GetOutputShape(0);
    const auto* outDesc = context->GetOutputDesc(0);
    if (port == nullptr || rawAxis == nullptr || outShape == nullptr || outDesc == nullptr ||
        outDesc->GetStorageFormat() != ge::FORMAT_ND) return false;

    const size_t count = port->GetInstanceNum();
    if (count == 0 || count > std::numeric_limits<uint32_t>::max()) return false;
    plan.inputCount = static_cast<uint32_t>(count);
    const auto type = outDesc->GetDataType();
    const auto bytes = concat_d_host::ElementBytes(type);
    if (bytes == 0) return false;

    const auto concreteInput = [context, type](size_t i) -> const gert::Shape* {
        const auto* input = context->GetDynamicInputShape(0, i);
        const auto* desc = context->GetDynamicInputDesc(0, i);
        if (input == nullptr || desc == nullptr || desc->GetDataType() != type ||
            desc->GetStorageFormat() != ge::FORMAT_ND ||
            !(input->GetOriginShape() == input->GetStorageShape())) return nullptr;
        const auto& shape = input->GetStorageShape();
        for (size_t d = 0; d < shape.GetDimNum(); ++d) {
            if (shape.GetDim(d) < 0) return nullptr;
        }
        return &shape;
    };
    gert::Shape output;
    if (!concat_d_host::InferOutput(count, *rawAxis, concreteInput, output, plan.axis) ||
        !(output == outShape->GetStorageShape()) || !(output == outShape->GetOriginShape())) return false;

    // Detect any zero before multiplication, including a zero after a huge dimension.
    for (size_t d = 0; d < output.GetDimNum(); ++d) {
        if (output.GetDim(d) == 0) return true;
    }
    plan.innerBytes = bytes;
    for (size_t d = plan.axis + 1; d < output.GetDimNum(); ++d) {
        if (!Multiply(plan.innerBytes, output.GetDim(d))) return false;
    }
    plan.rowBytes = plan.innerBytes;
    if (!Multiply(plan.rowBytes, output.GetDim(plan.axis))) return false;
    plan.outerRows = 1;
    for (size_t d = 0; d < plan.axis; ++d) {
        if (!Multiply(plan.outerRows, output.GetDim(d))) return false;
    }
    plan.totalBytes = plan.rowBytes;
    if (!Multiply(plan.totalBytes, plan.outerRows)) return false;
    for (size_t i = 0; i < std::min<size_t>(count, CONCATD_INLINE_INPUTS); ++i) {
        const auto& shape = context->GetDynamicInputShape(0, i)->GetStorageShape();
        plan.inputRowBytes[i] = static_cast<uint64_t>(shape.GetDim(plan.axis)) * plan.innerBytes;
    }
    return true;
}
}  // namespace

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context)
{
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (cores == 0 || ubBytes < kBlockBytes * 2) return ge::GRAPH_FAILED;

    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < sizeof(ConcatDTilingData) || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ConcatDTilingData plan{};
    if (!PlanLayout(context, plan)) return ge::GRAPH_FAILED;
    const uint64_t usedBytes = std::max<uint64_t>(plan.totalBytes, 1);
    const uint64_t rounded = (1 + (usedBytes - 1) / kBlockBytes) * kBlockBytes;
    const uint64_t maxUbTile = ((ubBytes > 16384 ? (ubBytes - 8192) / 2 : ubBytes / 2)) / kBlockBytes * kBlockBytes;
    plan.tileBytes = static_cast<uint32_t>(std::min({rounded, kMaxTileBytes, std::max<uint64_t>(kBlockBytes, maxUbTile)}));
    plan.blockCount = static_cast<uint32_t>(std::min<uint64_t>(cores, 1 + (usedBytes - 1) / kBytesPerCore));

    auto* data = context->GetTilingData<ConcatDTilingData>();
    if (data == nullptr) return ge::GRAPH_FAILED;
    *data = plan;
    raw->SetDataSize(sizeof(plan));
    workspace[0] = 0;
    context->SetBlockDim(plan.blockCount);
    const bool batch = kEnableBatchedRows && plan.inputCount > 1 && plan.tileBytes >= 64 &&
        plan.rowBytes != 0 && plan.outerRows >= 2ULL * plan.blockCount;
    context->SetTilingKey(batch ? GET_TPL_TILING_KEY(CONCATD_BATCH_ROWS)
                                : GET_TPL_TILING_KEY(CONCATD_COPY_SEGMENTS));
    return ge::GRAPH_SUCCESS;
}

struct ConcatDCompileInfo {};
static ge::graphStatus TilingParseForConcatD(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);
}  // namespace optiling
