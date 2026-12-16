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
    std::cout<<"name,x_bias,y_bias,core_cap,ub_cap,key,blocks,write_cores,read_calls,write_calls,read_segments,write_segments,read_lt32,write_lt32,max_segments_per_core,max_dma_blocks,peak_ub,read_bytes,write_bytes,gather_calls,trans5hd_calls\n";
    while(in>>name>>dt>>tf>>xb>>yb>>cores>>ub) {
        const auto x=dims(in),perm=dims(in),shape=dims(in);
        assert(in && xb<512 && yb<512 && cores>=1);
        AscendC::SimStats stats{};
        AscendC::g_maxDmaBlocks=0;
        bool good=RunCTDCase(x,perm,shape,tf!=0,static_cast<ge::DataType>(dt),yb,
            nullptr,nullptr,&stats,&blocks,&key,1,ub,cores,-1,static_cast<int>(xb));
        if(!good){ std::cerr<<"mismatch "<<name<<"\n";return 1; }
        std::cout<<name<<','<<xb<<','<<yb<<','<<cores<<','<<ub<<','<<key<<','<<blocks
                 <<','<<stats.dayActive<<','<<stats.dmaReadCalls<<','<<stats.dmaWriteCalls
                 <<','<<stats.dayRead<<','<<stats.dayWrite<<','<<stats.dayShortRead
                 <<','<<stats.dayShortWrite<<','<<stats.dayMax<<','<<AscendC::g_maxDmaBlocks
                 <<','<<stats.peakUbBytes<<','<<stats.dmaReadBytes<<','<<stats.dmaWriteBytes
                 <<','<<stats.gatherOps<<','<<stats.trans5hdOps<<std::endl;
    }
    return 0;
}
