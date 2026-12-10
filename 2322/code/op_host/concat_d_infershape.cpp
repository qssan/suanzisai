#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/shape.h"
#include "graph/types.h"
#include "../op_kernel/concat_d_tiling_data.h"

namespace ops {
static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context)
{
    const auto* port = context->GetIrInputInstanceInfo(0);
    const auto* attrs = context->GetAttrs();
    auto* output = context->GetOutputShape(0);
    const auto* axis = attrs == nullptr ? nullptr : attrs->GetInt(0);
    if (port == nullptr || output == nullptr || axis == nullptr) return ge::GRAPH_FAILED;
    uint32_t normalized = 0;
    const auto input = [context](size_t i) { return context->GetDynamicInputShape(0, i); };
    return concat_d_host::InferOutput(port->GetInstanceNum(), *axis, input, *output, normalized)
        ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

static ge::graphStatus InferDataTypeConcatD(gert::InferDataTypeContext* context)
{
    const auto* port = context->GetIrInputInstanceInfo(0);
    if (port == nullptr || port->GetInstanceNum() == 0) return ge::GRAPH_FAILED;
    const auto type = context->GetDynamicInputDataType(0, 0);
    if (concat_d_host::ElementBytes(type) == 0) return ge::GRAPH_FAILED;
    for (size_t i = 1; i < port->GetInstanceNum(); ++i) {
        if (context->GetDynamicInputDataType(0, i) != type) return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, type);
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD).InferDataType(InferDataTypeConcatD);
}  // namespace ops
