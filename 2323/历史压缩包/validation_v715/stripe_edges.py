from pathlib import Path
import sys
tag=sys.argv[1]
exec(Path('validate_local.py').read_text().split('spec=importlib.')[0])
p=R/(tag+'_checked.cpp')
s=p.read_text().split('int main() {')[0].replace('static std::ofstream caseDump;', 'static std::ofstream caseDump;\nstatic uint32_t cores;').replace('c.platform.cores = 48;','c.platform.cores = cores;')
s=s.replace('for (uint32_t id = 0; id < c.blockDim; ++id) {','for (uint32_t rev=c.blockDim; rev>0; --rev) { uint32_t id=rev-1;')
s=s.replace('        AscendC::g_blockIdx = c.blockDim;','        AscendC::g_blockIdx = c.blockDim;\n        auto beforeIdle=RawModel::cur;')
s=s.replace('    assert(x == original);','    for(auto owner: AscendC::g_outputOwners)assert(owner>=0);\n    assert(x == original);')
s+=r'''
int main(){
    size_t multi=0;
    for(cores=48;cores==48;cores++){
        for(size_t bias=0;bias<512;bias++){
            for (auto dt:{ge::DT_FLOAT,ge::DT_FLOAT16,ge::DT_BF16}) {
                auto r=RunCase({3,5,7,9,3},{4,2,0,3,1},dt,(37*bias+29)%512,bias,196608,1475+bias);
                assert(r.key==5 && r.blockDim>1);multi++;
            }
        }
    }
    for(auto ncore:{1u,2u,3u,7u,16u,24u,32u,40u,48u}){
        cores=ncore;
        for(auto bias:{0u,1u,2u,4u,31u,32u,256u,504u,508u,510u,511u}){
            for(auto ub:{32768u,65536u,188192u,196608u}) {
                auto r=RunCase({3,5,7,9,3},{4,2,0,3,1},ge::DT_FLOAT,511-bias,bias,ub,2345+bias);
                assert(r.key==5 && r.blockDim<=cores);multi+=r.blockDim>1;
            }
            for(auto ub:{188192u,196608u}) {
                auto r=RunCase({3,2,3,3,1051},{4,3,2,1,0},ge::DT_FLOAT16,511-bias,bias,ub,56789+bias);
                assert(r.key==5 && r.blockDim<=cores);multi+=r.blockDim>1;
            }
        }
    }
    std::cout<<"stripe-edge-pass "<<totalChecked<<" raw="<<totalRawExecuted<<" key5="<<key5Executed
             <<" multi_plans="<<multi<<" peakUB="<<key5PeakUb<<std::endl;
}
'''
p=R/(tag+'_stripe_edges.cpp');p.write_text(s,encoding='utf-8',newline='\n')
run(p,'stripe_edges',['-DRAW_BODY_INC="'+tag+'_body.inc"'])
