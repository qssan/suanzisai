from build import *
# Use the actual split entry and body. Emulate the cross-core barrier with C++20.
exec((D/'verify.py').read_text(encoding='utf8').split("for v in 'AC':")[0])
scalar=False
def part(h):
 return between(h,'    // 48-core 512B-aligned Split-Reduction','    template<class P>\n    __aicore__ inline void LoadRvBatch')
with zipfile.ZipFile(D/names[0]) as z:
 h=z.read(H).decode()
with zipfile.ZipFile(D/names[2]) as z:
 b=z.read(H).decode()
assert part(h)==part(b)==part(base[H].decode())
def entry(h):return between(h,'    __aicore__ inline void RunHalfSplit','    __aicore__ inline void Run(GM_ADDR xp')
assert entry(h)==entry(b)
x=mk(h).split('using namespace NsLayerNormV3;')[0]
x=x[:x.rindex('};\n}')]+part(h)+entry(h)+'};\n}\n'
x=x.replace('template<class... A>void VecRowSum(A...){assert(false);}',between(h,'    __aicore__ inline void VecRowSum','    __aicore__ inline void VecDivWidth'))
x='#include <thread>\n#include <barrier>\n'+x
x=x.replace('unsigned GetBlockIdx(){return 0;}','thread_local int worker;unsigned GetBlockIdx(){return worker;} std::barrier gate(40);template<bool>void SyncAll(){gate.arrive_and_wait();}')
x=x.replace('static int event','thread_local int event').replace('alignas(32) uint8_t ub','alignas(512) uint8_t banks[40]')
x=x.replace('void check(const void* p', 'thread_local uint8_t* ub;void check(const void* p').replace('used<=sizeof ub','used<=sizeof banks[0]')
x+=r'''
using namespace NsLayerNormV3;
using namespace std;
constexpr int N=8,W=8192;
alignas(512) half X[N*W],Y[N*W],G[W],B[W],M[N],R[N];
alignas(512) uint8_t scratch[40*64];
LayerNormV3TilingData p{};
int used[40];
void run(int i){
 worker=i;AscendC::ub=AscendC::banks[i];LayerNormV3<half> op{};
 op.RunHalfSplit((GM_ADDR)X,(GM_ADDR)G,(GM_ADDR)B,(GM_ADDR)Y,(GM_ADDR)M,(GM_ADDR)R,scratch,&p);
 used[i]=AscendC::peak;
 for(int e:AscendC::event)assert(!e);
}
int main(){
 p.rows=N;p.width=W;p.epsilon=1.e-5f;p.gammaPeriod=p.betaPeriod=W;p.cores=40;
 p.useWorkspace=2;p.rowUnit=5;p.invWidth=1.f/W;p.statSlotBytes=64;
 for(int j=0;j<W;j++){G[j]=half(0.75f+(j%4)*0.125f);B[j]=half((j%3-1)*0.125f);}
 for(int i=0;i<W*N;i++)X[i]=half(((i*43)%128-64)*0.03125f);
 vector<thread> pool;
 for(int i=0;i<40;i++)pool.emplace_back(run,i);
 for(auto& t:pool)t.join();
 float worst=0;
 for(int r=0;r<N;r++){
 double m=0,var=0;
 for(int j=0;j<W;j++)m+=float(X[r*W+j])/W;
 for(int j=0;j<W;j++){double d=float(X[r*W+j])-m;var+=d*d/W;}
 double inv=1./sqrt(var+1.e-5);
 assert(abs(float(M[r])-m)<=.001 && abs(float(R[r])-inv)<=.001);
 for(int j=0;j<W;j++){
   double ref=(float(X[r*W+j])-m)*inv*float(G[j])+float(B[j]);
   float err=abs(float(Y[r*W+j])-ref)/(1+abs(ref));assert(err<=.001f);
   worst=max(worst,err);
 }}
 printf("PASS FP16 8x8192 workers=40 splitK=5 normalized=%.8g UB=%d\n",worst,*max_element(used,used+40));}
'''
with tempfile.TemporaryDirectory(dir=D) as td:
 p=Path(td)
 (p/'layer_norm_v3_tiling_data.h').write_bytes(base[F])
 (p/'split.cpp').write_bytes(x.encode())
 subprocess.run('g++ -pthread -std=c++20 -O1 -fno-strict-aliasing -ffp-contract=off split.cpp -o split.exe'.split(),cwd=p,check=True)
 subprocess.run([str(p/'split.exe')],cwd=p,check=True,timeout=20)
