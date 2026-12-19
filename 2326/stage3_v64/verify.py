from build import *
s=(S/'verify_bf16_exact.py').read_text(encoding='utf8')
s=s[s.index('def make(h)'):s.index("if __name__")]
s=s.replace("'    // Fast tiled vectorized path for ultra-wide'","'    // Unified zero-stall vectorized Batches'")
s=s.replace("        print(v,r.stdout.decode().strip())","        print(names['ABC'.index(v)],r.stdout.decode().strip())")
base_inc=inc
def inc(n):
 code=base_inc(n).replace('op.WideTiledBf16(i,ag,ab)','op.WideTiled(i,ag,ab)').replace('p.rows=rows;', 'p.ubBytes=196608;p.rows=rows;')
 if not scalar:return code
 code=code.replace('conditional_t<is_same_v<T,P>,LayerNormV3TinyBf16,MixedTinyBf16> op;op.RunTinyBf16(X,G,B,Y,M,R,&p);','''assert(n<=512 && workers==1);
        int old=barriers,og=gathers;
        allocSize=3072;
        memset(ub,0xab,allocSize);
        RawFold<!is_same_v<T,P>>(X,G,B,Y,M,R,p);
        assert(old==barriers && og==gathers);++rawRuns;''')
 code=code.replace('int cases=0;', 'int cases=0,rawRuns=0;')
 code=code.replace('int main(){','''int main(){
 unsigned seed=0;
 for(unsigned i=0;i<1000000;i++){
    seed=seed*1664525U+1013904223U;
    unsigned v=seed&0x7fffffffU;
    if(v>=0x7f800000U)v=1;
    float f=fp(v);
    assert(bits(TinyInvStd(f))==bits(1.f/std::sqrt(f)));
 }
 for(unsigned e=0;e<255;e++)for(unsigned m:{0U,1U,2U,0x7ffffeU,0x7fffffU}){
    float f=fp((e<<23)|m);assert(bits(TinyInvStd(f))==bits(1.f/std::sqrt(f)));
 }
 printf("inverse sqrt binary32 PASS 1001275\\n");
''')
 code=code.replace('tested,peak);','''tested,peak);
 printf("main raw calls %d\\n",rawRuns);assert(rawRuns==12);
 for(int w=1;w<=64;w++)for(int r:{1,4,std::min(64,512/w)})for(int kind:{0,1}){
   trial<uint16_t,uint16_t>(r,w,kind,1);trial<uint16_t,float>(r,w,kind,1);
 }
 printf("including raw sweep cases=%d values=%lld mismatch=0\\n",cases,tested);''')
 return code
exec(s)
mk=make
def make(h):
 x=mk(h)
 if scalar:
  x=x.replace('enum{PIPE_V,','enum{PIPE_MTE2,PIPE_V,')
  x=re.sub(r'\*\)uint64_t\((256|1280|1536|1792|2816|2944)U\);',r'*)(ub+\1U);',x)
  assert 'RawFold<!is_same_v' in x and x.count('*)(ub+')>=6
 return x
for v in 'AC':
 scalar=v=='C'
 work(v)
