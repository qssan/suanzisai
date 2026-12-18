#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#define CTD_WITH_HOST_LAYOUT
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#undef CTD_WITH_HOST_LAYOUT

namespace ops {
static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    ctd::Layout layout;
    if (x == nullptr || y == nullptr || !ctd::Resolve(*x, context->GetAttrs(), layout)) return ge::GRAPH_FAILED;
    *y = layout.output;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferTypeConfusionTransposeD(gert::InferDataTypeContext* context)
{
    const auto type = context->GetInputDataType(0);
    if (ctd::ElementBytes(type) == 0) return ge::GRAPH_FAILED;
    return context->SetOutputDataType(0, type);
}
IMPL_OP_INFERSHAPE(ConfusionTransposeD)
    .InferShape(InferShapeConfusionTransposeD).InferDataType(InferTypeConfusionTransposeD);
}  // namespace ops
