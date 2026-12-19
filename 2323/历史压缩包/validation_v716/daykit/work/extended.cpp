#define main regression_main
#include "regression.cpp"
#undef main
int main(){
 uint64_t cases=0,selected=0,guards=0;
 for(auto dt:{ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64})
  for(int64_t r=16;r<32;r++)for(int64_t c=32;c<=256;c++){
   uint64_t batch=r*c*ElemBytes(dt);if(batch<2048||batch>16384||batch%512)continue;
   for(int64_t b:{2,21,48,49})for(uint32_t cores:{40,48})
    for(uint64_t ub:{32768,196608})for(size_t bias:{size_t(0),size_t(32),size_t(512-ElemBytes(dt))}){
     uint64_t key=0;uint32_t blocks=0;
     assert(RunCTDCase({b,r,c},{0,2,1},{b,c,r},true,dt,bias,nullptr,nullptr,nullptr,&blocks,&key,1,ub,cores));++cases;
     if(key==CTD_BATCH)++selected;
    }
  }
 // A launch may have idle cores: they must return before touching data or creating TPipe.
 CTDSmall plan{5120,184*1024,4,40,2,4,7,20,64,7};
 for(uint32_t id:{7,8,39,47,65535}){
   AscendC::g_blockIdx=id;AscendC::g_pipeConstructions=0;
   NsConfusionTransposeD::BatchGather(nullptr,nullptr,plan);
   assert(AscendC::g_pipeConstructions==0);++guards;
 }
 std::cout<<"EXTENDED_CASES="<<cases<<" BATCH_SELECTED="<<selected<<" IDLE_GUARDS="<<guards<<" MAX_UB="<<AscendC::g_maxPeakUb<<"\n";
}
