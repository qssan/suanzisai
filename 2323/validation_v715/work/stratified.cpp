#define main regression_main
#include "regression.cpp"
#undef main
#include <fstream>
static std::vector<int64_t> ReadDims(std::istream& f) {
    size_t n; f>>n; std::vector<int64_t> v(n);for(auto& x:v)f>>x;return v;
}
int main() {
    std::ifstream f("stratified-cases.txt"); assert(f);
    std::string name;int dt;size_t bias;uint32_t total=0;
    while(f>>name>>dt>>bias){
        auto dims=ReadDims(f),perm=ReadDims(f),shape=ReadDims(f);
        uint64_t key=0;uint32_t blocks=0;
        assert(RunCTDCase(dims,perm,shape,true,static_cast<ge::DataType>(dt),bias,
            nullptr,nullptr,nullptr,&blocks,&key));++total;
        std::cout<<"CASE|"<<name<<"|key="<<key<<"|blocks="<<blocks<<"\n";
    }
    std::cout<<"STRATIFIED_CASES="<<total<<" MAX_UB="<<AscendC::g_maxPeakUb<<"\n";
}
