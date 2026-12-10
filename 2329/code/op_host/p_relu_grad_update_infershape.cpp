#define PRELU_HOST_SHAPE_HELPERS
#include "../op_kernel/p_relu_grad_update_tiling_data.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* c){
 if (!c) return ge::GRAPH_FAILED;
 const auto *g=c->GetInputShape(0),*f=c->GetInputShape(1),*w=c->GetInputShape(2);
 auto *dx=c->GetOutputShape(0),*up=c->GetOutputShape(1);if(!g||!f||!w||!dx||!up)return ge::GRAPH_FAILED;
 for(auto* shape:{g,f,w})if(shape->GetDimNum()==1&&shape->GetDim(0)==-2){dx->SetDimNum(1);dx->SetDim(0,-2);*up=*dx;return ge::GRAPH_SUCCESS;}
 PreluShape::Dims result,weights;
 bool blocked=c->GetInputDesc(1)&&c->GetInputDesc(1)->GetStorageFormat()==ge::FORMAT_NC1HWC0&&f->GetDimNum()==5;
 if(!PreluShape::Output(PreluShape::Read(*g),PreluShape::Read(*f),PreluShape::Read(*w),blocked,result,weights))return ge::GRAPH_FAILED;
 dx->SetDimNum(result.size());for(size_t d=0;d<result.size();++d)dx->SetDim(d,result[d]);*up=*dx;return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Types(gert::InferDataTypeContext* c){
 if (!c) return ge::GRAPH_FAILED;
 auto t=c->GetInputDataType(0);if((t!=ge::DT_FLOAT&&t!=ge::DT_FLOAT16&&t!=ge::DT_BF16)||c->GetInputDataType(1)!=t||c->GetInputDataType(2)!=t)return ge::GRAPH_FAILED;
 if(c->SetOutputDataType(0,t)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;return c->SetOutputDataType(1,t);
}
IMPL_OP_INFERSHAPE(PReluGradUpdate).InferShape(Infer).InferDataType(Types);
}
