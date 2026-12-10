#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

#define LN_HOST_SHAPES
#include "../op_kernel/layer_norm_v3_tiling_data.h"

namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* c)
{
    const auto* x = c->GetInputShape(0);
    auto* y = c->GetOutputShape(0);
    const auto* attrs = c->GetAttrs();
    if (!x || !y || !attrs || !attrs->GetInt(0)) return ge::GRAPH_FAILED;
    *y = *x;
    const int64_t rank = x->GetDimNum();
    uint32_t axis = 0;
    bool unknownRank = rank == 1 && x->GetDim(0) == -2;
    auto* g = c->GetInputShape(1);
    auto* b = c->GetInputShape(2);
    if (!g || !b) return ge::GRAPH_FAILED;
    int tail = 0;
    if (!unknownRank && !layer_norm_host::Axis(*x,*attrs->GetInt(0),axis)) return ge::GRAPH_FAILED;
    if (unknownRank || (g->GetDimNum()==1 && g->GetDim(0)==-2) ||
                       (b->GetDimNum()==1 && b->GetDim(0)==-2)) {
        y->SetDimNum(1);
        y->SetDim(0,-2);
    } else if (!layer_norm_host::Output(*x,*g,*b,axis,*y,tail)) return ge::GRAPH_FAILED;
    for (uint32_t i = 1; i < 3; ++i) {
        auto* out = c->GetOutputShape(i);
        if (!out) continue;
        *out = *x;
        if (!unknownRank)
            for (int64_t d = axis; d < rank; ++d) out->SetDim(d, 1);
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Types(gert::InferDataTypeContext* c)
{
    for (uint32_t i = 0; i < 3; ++i)
        if (c->SetOutputDataType(i, c->GetInputDataType(0)) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LayerNormV3).InferShape(Infer).InferDataType(Types);
}
