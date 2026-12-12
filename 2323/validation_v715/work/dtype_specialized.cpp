#define main regression_main
#include "regression.cpp"
#undef main
#include <fstream>
static std::vector<int64_t> ReadDims(std::istream& f) {
    size_t n; f>>n;std::vector<int64_t> v(n);for(auto&x:v)f>>x;return v;
}
int main(){
    const auto dt=static_cast<ge::DataType>(CTD_TEST_DTYPE);
    assert(NsConfusionTransposeD::kPayloadBytes==ElemBytes(dt));
    uint32_t count=0;std::ifstream f("stratified-cases.txt");assert(f);
    std::string name;int type;size_t bias;
    while(f>>name>>type>>bias){
        auto d=ReadDims(f),p=ReadDims(f),s=ReadDims(f);if(type!=CTD_TEST_DTYPE)continue;
        assert(RunCTDCase(d,p,s,true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr));++count;
    }
    for(auto d:std::vector<std::vector<int64_t>>{{13,65},{20,64},{32,32},{200,100},{256,256},{257,131}})
      for(size_t off:{size_t(0),size_t(32),size_t(511),size_t(512-ElemBytes(dt))})
       for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}){
        assert(RunCTDCase(d,{1,0},{d[1],d[0]},true,dt,off,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++count;
      }
    for(int64_t b:{2,7,16,48,49})for(size_t off:{size_t(0),size_t(32),size_t(512-ElemBytes(dt))}){
      assert(RunCTDCase({b,20,64},{0,2,1},{b,64,20},true,dt,off,nullptr,nullptr,nullptr,nullptr,nullptr));++count;
    }
    for(size_t off:{size_t(0),size_t(32),size_t(512-ElemBytes(dt))}){
      assert(RunCTDCase({2,3,4,5},{0,2,1,3},{2,4,3,5},true,dt,off,nullptr,nullptr,nullptr,nullptr,nullptr));++count;
      assert(RunCTDCase({2,3,4,5,7},{4,2,0,3,1},{7,4,2,5,3},true,dt,off,nullptr,nullptr,nullptr,nullptr,nullptr));++count;
    }
    std::cout<<"SPECIALIZED_DTYPE="<<CTD_TEST_DTYPE<<" CASES="<<count<<" MAX_UB="<<AscendC::g_maxPeakUb<<"\n";
}
