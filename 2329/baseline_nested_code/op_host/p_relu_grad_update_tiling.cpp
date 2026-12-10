#define PRELU_HOST_SHAPE_HELPERS
#include "../op_kernel/p_relu_grad_update_tiling_data.h"
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/p_relu_grad_update_tiling_key.h"
#include <algorithm>
#include <limits>
namespace optiling {
static bool Product(const PreluShape::Dims& shape,uint64_t& n){
 n=1;for(auto v:shape){if(v<0||(v&&n>uint64_t(INT64_MAX)/v))return false;n*=v;}return true;
}
static bool Strides(const PreluShape::Dims& in,const PreluShape::Dims& out,uint64_t* strides){
 if(in.size()>out.size())return false;uint64_t step=1;
 for(size_t k=0;k<out.size();++k){auto j=out.size()-1-k;int64_t d=k<in.size()?in[in.size()-1-k]:1;
  if(d<0||(d!=1&&d!=out[j]))return false;strides[j]=d==1?0:step;
  if(d&&step>uint64_t(INT64_MAX)/d)return false;step*=d;
 }return true;
}
static ge::graphStatus Tiling(gert::TilingContext* c){
 if (!c) return ge::GRAPH_FAILED;
 const auto *g=c->GetInputShape(0),*f=c->GetInputShape(1),*w=c->GetInputShape(2);
 const auto *gd=c->GetInputDesc(0),*fd=c->GetInputDesc(1),*wd=c->GetInputDesc(2);
 auto* t=c->GetTilingData<PReluGradUpdateTilingData>();
 if(!g||!f||!w||!gd||!fd||!wd||!t||!c->GetPlatformInfo())return ge::GRAPH_FAILED;
 auto type=gd->GetDataType();if((type!=ge::DT_FLOAT&&type!=ge::DT_FLOAT16&&type!=ge::DT_BF16)||fd->GetDataType()!=type||wd->GetDataType()!=type)return ge::GRAPH_FAILED;
 auto format=fd->GetStorageFormat();bool blocked=format==ge::FORMAT_NC1HWC0;
 if((format!=ge::FORMAT_ND&&format!=ge::FORMAT_NCHW&&!blocked)||gd->GetStorageFormat()!=format)return ge::GRAPH_FAILED;
 auto gs=PreluShape::Read(g->GetStorageShape()),fs=PreluShape::Read(f->GetStorageShape()),ws=PreluShape::Read(w->GetStorageShape());
 if(blocked&&fs.size()!=5)return ge::GRAPH_FAILED;
 PreluShape::Dims out,wb;
 if(!PreluShape::Output(gs,fs,ws,blocked,out,wb))return ge::GRAPH_FAILED;
 *t={};if(!Product(out,t->totalNum)||!Product(ws,t->weightCount)||(!t->weightCount&&t->totalNum))return ge::GRAPH_FAILED;
 t->rank=out.size();for(size_t d=0;d<out.size();++d)t->dims[d]=out[d];
 if(!Strides(gs,out,t->gradsStrides)||!Strides(fs,out,t->featureStrides)||!Strides(wb,out,t->weightStrides))return ge::GRAPH_FAILED;
 for(size_t i=0;i<2;++i){auto* sh=c->GetOutputShape(i);auto* de=c->GetOutputDesc(i);if(!sh||!de||de->GetDataType()!=type||de->GetStorageFormat()!=format||PreluShape::Read(sh->GetStorageShape())!=out)return ge::GRAPH_FAILED;}
 t->sameInputs=gs==out&&fs==out;t->channels=out.size()>1?out[1]:1;t->channelSpan=1;
 for(size_t d=2;d<out.size();++d)t->channelSpan*=out[d];
 bool shared=true;for(size_t d=0;d<out.size();++d)shared=shared&&t->weightStrides[d]==0;
 bool channel=!blocked&&wb.size()==out.size()&&wb[1]==out[1];
 for(size_t d=0;d<wb.size();++d)if(d!=1&&wb[d]!=1)channel=false;
 t->scalarWeight=shared?1:(channel?2:0);
 t->vectorAxis=out.size()-1;while(t->vectorAxis>0&&out[t->vectorAxis]==1)--t->vectorAxis;
 t->vectorSpan=out[t->vectorAxis];
 platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());uint64_t ub=0;platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
 uint64_t cores=platform.GetCoreNumAiv();if(!cores||ub<16384)return ge::GRAPH_FAILED;
 t->ubFactor=std::min(uint64_t(2048),((ub-8192)/48/64)*64);if(!t->ubFactor)return ge::GRAPH_FAILED;
 // The vector path processes 64 FP32 values per comparison.
 constexpr uint64_t align = 64;
 const bool shortRows = !shared && t->channelSpan < 64;
 const uint64_t grain = (t->sameInputs && !shortRows) ? 512 : align;
 const uint64_t requested = std::max(uint64_t(1), std::min(cores, (t->totalNum+grain-1)/grain));
 t->blockFactor = ((t->totalNum+requested-1)/requested+align-1)/align*align;
 const uint64_t blocks = t->totalNum ? (t->totalNum+t->blockFactor-1)/t->blockFactor : 1;
 t->ubFactor = std::min(t->ubFactor, std::max(align,t->blockFactor));
 const uint64_t key = type == ge::DT_FLOAT ? GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_1)
                     : type == ge::DT_BF16 ? GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_2)
                     : GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_0);
 auto* work=c->GetWorkspaceSizes(1);if(!work)return ge::GRAPH_FAILED;work[0]=0;
 c->SetBlockDim(blocks);c->SetTilingKey(key);return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*){return ge::GRAPH_SUCCESS;}
struct PReluGradUpdateCompileInfo{};
IMPL_OP_OPTILING(PReluGradUpdate).Tiling(Tiling).TilingParse<PReluGradUpdateCompileInfo>(Parse);
}
