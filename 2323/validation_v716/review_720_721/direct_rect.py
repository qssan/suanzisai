from restore import *
import subprocess
code=r.parent/'round4/cases'
z=zipfile.ZipFile(d/'validation_v721_gemini.zip')
src=get(z,'V21_CHAMP32K')
name='op_kernel/confusion_transpose_d.h'
s=src[name].decode()
a=s.index('        const uint32_t maxTileBytes =')
b=s.index('    }\n\n    // Expand one column',a)
body="""        // With powers of two and h < 2*rows, halving a legal h increases row passes.
        // Width 32 admits the tallest tile. Grow width only when it saves a column pass.
        const bool bytes = IsByteRun(run);
        const uint32_t factor = bytes ? 4U : (word == 2 ? 6U : 5U);
        const uint32_t keep = slots_ * 1024U;
        if (budget < keep + factor * 1024U) return;
        const uint32_t avail = budget - keep;
        const uint64_t bound = bytes ? rows * 2U - 1U : rows;
        const uint32_t h =
            (run != 2 && bound >= 1024 && avail >= factor * 32768U) ? 1024U :
            (bound >= 512 && avail >= factor * 16384U) ? 512U :
            (bound >= 256 && avail >= factor * 8192U) ? 256U :
            (bound >= 128 && avail >= factor * 4096U) ? 128U :
            (bound >= 64 && avail >= factor * 2048U) ? 64U : 32U;
        const uint32_t maxTile = run == 2 ? 16384U : 32768U;
        const uint64_t demand = whole * run;
        const uint32_t w =
            (demand > 64 && h * 128U <= maxTile && avail >= factor * h * 128U) ? 128U :
            (demand > 32 && h * 64U <= maxTile && avail >= factor * h * 64U) ? 64U : 32U;
        const uint32_t size = h * w;
        cols_ = static_cast<uint32_t>(w / run);
        rectRows_ = h;
        rectWidth_ = w;
        copyBytes_ = (budget - factor * size) / slots_ / 32 * 32;
        pipe_.InitBuffer(in_, 2, size);
        pipe_.InitBuffer(out_, 2, size);
        if (!bytes) pipe_.InitBuffer(index_, size / word * sizeof(uint32_t));
"""
t=s[:a]+body+s[b:]
src[name]=t.encode()
def make(tag,f):
 for n,b in f.items():
  dest=code/tag/'code'/n
  dest.parent.mkdir(exist_ok=True,parents=True)
  if dest.exists():assert dest.read_bytes()==b
  else:dest.write_bytes(b)
 (r/(tag+'.patch')).write_bytes(diff(f))
 print(tag,tree(f),flush=True)
make('Direct32',src)
pure=src.copy()
host='op_host/confusion_transpose_d_tiling.cpp'
pure[host]=(code/'M1110/code'/host).read_bytes()
make('DirectCore',pure)
make('M1110',{n:(code/'M1110/code'/n).read_bytes() for n in orig})
# Test the actual two C++ fragments, including effects on buffer reservations.
def fun(n,frag):
 return 'Config '+n+'(uint64_t rows,uint64_t whole,uint64_t run,uint32_t budget,uint32_t slots_) {\n Config x{};uint32_t word=run==2?2:4;\n auto eval=[&](){\n'+frag.replace('cols_','x.cols').replace('rectRows_','x.rows').replace('rectWidth_','x.width').replace('copyBytes_','x.copy').replace('pipe_.InitBuffer','x.init')+'\n };eval();return x;}\n'
prog="""#include <cstdint>
#include <cstdio>
#include <cassert>
#include <set>
struct Config{ unsigned cols,rows,width,copy,q[3];
void init(int i,unsigned n,unsigned size){q[i]=size*n;}
void init(int i,unsigned size){q[i]=size;}
bool operator==(const Config& y)const{return rows==y.rows&&width==y.width&&copy==y.copy&&cols==y.cols&&q[0]==y.q[0]&&q[1]==y.q[1]&&q[2]==y.q[2];}};
constexpr int in_=0,out_=1,index_=2;
bool IsByteRun(uint64_t run){return run==1;}
"""+fun('slow',s[a:b])+fun('fast',body)+"""
int main(){long long n=0;
 for(unsigned run:{1u,2u,4u,8u})for(unsigned slots:{1u,2u,4u}){
 std::set<unsigned> budgets={0u,32u,32768u,98304u,188416u,192512u};
 for(unsigned size=1024; size<=32768;size*=2)for(int b=-1;b<=1;b++)budgets.insert(size*(run==1?4:run==2?6:5)+slots*1024+b);
 for(auto budget:budgets)for(unsigned rows=16;rows<=1050;rows++)for(unsigned whole=1;whole<=132;whole++){
 auto x=slow(rows,whole,run,budget,slots),y=fast(rows,whole,run,budget,slots);
 if(!(x==y)){printf("mismatch %u %u %u %u %u\\n",run,slots,budget,rows,whole);return 2;}
 n++;
 }
 }
 printf("matched %lld\\n",n);
}
"""
(r/'equiv.cpp').write_bytes(prog.encode())
subprocess.run(['g++','-std=c++17','-O3','equiv.cpp','-o','equiv.exe'],cwd=r,check=True)
subprocess.run([str(r/'equiv.exe')],cwd=r,check=True)
