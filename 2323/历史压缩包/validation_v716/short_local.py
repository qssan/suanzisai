"""Enumerate admissible sub-block row lengths and counts in the added host branch."""
from pathlib import Path
import validate716 as v
v.tag='span'
s=Path('span_direct.cpp').read_text().split('int main(')[0]+r'''
int main() {
    using D = std::vector<int64_t>;
    size_t total=0, exact=0;
    std::mt19937 rng(7162026);
    for (int id : {2,4,1,27,6,7,0,3,8}) {
        auto dt=static_cast<ge::DataType>(id);
        const int64_t e=ElemBytes(dt);
        for(int64_t run:{2,4,6}) {
            if(run%e)continue;
            for(int64_t rows=5;rows*run<32;++rows) {
                int64_t stop=std::min<int64_t>(4095/rows,16384/rows/run);
                for(int64_t cols=255;cols<=stop+1;++cols) {
                    const D in = run==e?D{rows,cols}:D{rows,cols,run/e};
                    const D perm = run==e?D{1,0}:D{1,0,2};
                    const D out = run==e?D{cols,rows}:D{cols,rows,run/e};
                    bool first=cols%2;
                    D x=first?in:D{rows*cols*run/e};
                    auto a=RunCase(x,perm,first?out:in,first,dt,rng()%512,rng()%512,196608,rng());
                    ++total;exact+=a.executed;
                    if(a.key==13) {
                        assert(a.executed && a.flat.kind==3 && a.flat.rank==2);
                        assert(a.flat.seedWords%8==0 && a.flat.seedWords<=288);
                        assert(a.cnt.dma_write_blocks==1 && a.cnt.vec_gather_elems*a.flat.wordBytes==a.flat.totalBytes);
                    }
                }
            }
        }
    }
    std::cout<<"checked="<<total<<" exact="<<exact<<" skipped="<<total-exact<<" key13="<<executedByKey[13]<<" UB="<<key8PeakUb<<"\n";
}
'''
p=Path('span_short.cpp')
p.write_bytes(s.encode())
v.run('short',p,['-DRAW_BODY_INC="span_body.inc"'])
