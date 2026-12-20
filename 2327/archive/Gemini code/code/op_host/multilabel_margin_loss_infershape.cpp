#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#define MML_HOST
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#undef MML_HOST

namespace ops {
static bool UnknownRank(const gert::Shape& s)
{
    return s.GetDimNum() == 1 && s.GetDim(0) == -2;
}
static ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    auto x = ctx->GetInputShape(0);
    auto target = ctx->GetInputShape(1);
    auto y = ctx->GetOutputShape(0);
    auto counts = ctx->GetOutputShape(1);
    if (!x || !target || !y || !counts) return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    const int mode = mml::Reduction(attrs ? attrs->GetStr(0) : nullptr);
    if (mode < 0 || (!UnknownRank(*x) && x->GetDimNum() != 2) ||
        (!UnknownRank(*target) && target->GetDimNum() != 2)) return ge::GRAPH_FAILED;
    const int64_t nx = UnknownRank(*x) ? -1 : x->GetDim(0);
    const int64_t nt = UnknownRank(*target) ? -1 : target->GetDim(0);
    if (nx >= 0 && nt >= 0 && nx != nt) return ge::GRAPH_FAILED;
    const int64_t rows = nx >= 0 ? nx : nt;
    counts->SetDimNum(2);
    counts->SetDim(0, rows);
    counts->SetDim(1, UnknownRank(*x) ? -1 : x->GetDim(1));
    y->SetDimNum(1);
    y->SetDim(0, mode == 0 ? rows : 1);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Types(gert::InferDataTypeContext* ctx)
{
    if (ctx->SetOutputDataType(0,ctx->GetInputDataType(0)) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    return ctx->SetOutputDataType(1,ge::DT_INT32);
}
IMPL_OP_INFERSHAPE(MultilabelMarginLoss).InferShape(Infer).InferDataType(Types);
}
