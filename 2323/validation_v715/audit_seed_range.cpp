#define main regression_main
#include "regression.cpp"
#undef main
int main(){
 gert::TilingContext c;c.raw.buf.assign(4096,0);c.platform.cores=48;c.platform.ubBytes=188192;
 std::vector<int64_t> dims{3,2,3,3,1051},perm{4,3,2,1,0},shape;
 for(auto x:perm)shape.push_back(dims[x]);
 c.attrs.hasListInts[0]=c.attrs.hasListInts[1]=true;c.attrs.listInts[0].data=perm;c.attrs.listInts[1].data=shape;
 c.attrs.hasBools={false,false,true};c.attrs.bools={false,false,true};
 c.inShapes.push_back(MakeS(dims));c.outShapes.push_back(MakeS(shape));
 c.inDescs.push_back({ge::DT_FLOAT16,ge::FORMAT_ND});c.outDescs.push_back({ge::DT_FLOAT16,ge::FORMAT_ND});
 assert(optiling::ConfusionTransposeDTilingFunc(&c)==ge::GRAPH_SUCCESS);assert(c.tilingKey==5);
 CTDFlat p{};std::memcpy(&p,c.raw.buf.data(),sizeof(p));assert(p.inverse[0]==1.0f);
 const int64_t step=p.wordBytes+int64_t(p.coefficient[0]);const uint32_t words=p.totalBytes/p.wordBytes;
 uint32_t over=0;
 for(uint32_t first=0;first<words;first+=p.tileWords){
  const uint32_t active=std::min(p.tileWords,words-first);
  for(uint32_t start=0;start<active;start+=1024)for(uint32_t i=0;i<8;++i){
   const int64_t value=int64_t(first+start+i)*step;
   if(value>INT32_MAX||value<INT32_MIN){++over;std::cout<<"SEED_OVERFLOW index="<<first+start+i<<" value="<<value<<" active="<<active-start<<"\n";}
  }
 }
 std::cout<<"HOST_VALID key=5 ub="<<c.platform.ubBytes<<" words="<<words<<" tileWords="<<p.tileWords<<" step="<<step<<" padded_seed_overflows="<<over<<std::endl;
}
