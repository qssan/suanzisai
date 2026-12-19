struct Obs {unsigned cores,iter,single,dual,four,depth2,fallback,bytetail,newRect;} obs{};
#define main regression_main
#include "regression.cpp"
#undef main
#include <fstream>
static std::vector<int64_t> dims(std::istream& in) {
    size_t n; in >> n; assert(in && n<=64);
    std::vector<int64_t> v(n); for (auto& x:v) in>>x;
    return v;
}
int main(int argc,char** argv){
    assert(argc==2);
    std::ifstream in(argv[1]); assert(in);
    int dt,tf;
    size_t xb,yb;
    uint32_t cores,blocks;
    uint64_t ub,key;
    std::string name;
    std::cout<<"name,key,blocks,grid_cores,iterations,single,dual_fit,four_fit,depth2,fallback,byte_tail_calls,new_rect_cores\n";
    while(in>>name>>dt>>tf>>xb>>yb>>cores>>ub) {
        const auto x=dims(in),perm=dims(in),shape=dims(in);
        assert(in && xb<512 && yb<512 && cores>=1);
        AscendC::SimStats stats{};
        AscendC::g_maxDmaBlocks=0;
        obs={};bool good=RunCTDCase(x,perm,shape,tf!=0,static_cast<ge::DataType>(dt),yb,
            nullptr,nullptr,&stats,&blocks,&key,1,ub,cores,-1,static_cast<int>(xb));
        if(!good){ std::cerr<<"mismatch "<<name<<"\n";return 1; }
        std::cout<<name<<','<<key<<','<<blocks<<','<<obs.cores<<','<<obs.iter<<','<<obs.single<<','<<obs.dual<<','<<obs.four<<','<<obs.depth2<<','<<obs.fallback<<','<<obs.bytetail<<','<<obs.newRect<<std::endl;
    }
    return 0;
}
