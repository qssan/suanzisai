from build import *
import concurrent.futures
v=(D.parent/'stage4_v65/verify.py').read_text(encoding='utf8')
exec(v[v.index('def inc('):v.index('src=(S/')])
old=inc
def inc(n):
 s=old(n)
 if n!='check.cpp':return s
 s=s.replace('w<=64&&kind!=3','w<=512&&kind!=3&&rows*((w+15)/16*16)<=6144&&workers==1')
 s=s.replace('Batches<P,1,false>', 'Batches<P,is_same_v<T,uint16_t>?1:0,false>')
 s=s.replace('m=bf?q(t):t;', 'm=t;').replace('q(m*p.invWidth)','m/float(w)').replace('q(v*p.invWidth)','v/float(w)').replace('if(bf)d=q(d);v=bf?q(v+q(d*d)):v+d*d;', 'v+=d*d;')
 s=replace_span(s,'ref=(kind==1','+val(b[l]);','ref=d*inv*val(g[l])')
 s=s.replace('int cases=0;', 'long long bitsOff=0; int cases=0;')
 s=s.replace('if((bf&&got!=enc<T>(ref))','''if(bf && got!=enc<T>(ref))bitsOff++;
            if((bf&&got!=enc<T>(ref)&&abs(val(got)-val(enc<T>(ref)))>.01f*(1+abs(ref)))''')
 s=s.replace('fclose(record);','''for(int w:{65,127,192,255,511,512,513,767,769,1025,2047,2048,2049,4095,4097,65536}){
 trial<uint16_t,float>(3,w,0,1);trial<uint16_t,uint16_t>(3,w,1,1);}
 printf("BF16 linear-order FP32 final-bit differences=%lld\\n",bitsOff);
 fclose(record);''')
 s=s.replace('template<class T,class P>void trial',r'''
float tree(const vector<float>& x, bool tiny, bool row){
 int w=x.size();
 float total=0;
 for(int o=0;o<w;o+=4096){
  int n=min(4096,w-o);
  if(row){
   float u[8]={}; for(int j=0;j<n;j++)u[j%8]+=x[o+j];
   return ((u[0]+u[1])+(u[2]+u[3]))+((u[4]+u[5])+(u[6]+u[7]));
  }
  int block=tiny&&n>=128&&n<=512&&n%64==0?8:64;
  vector<float> parts;
  for(int i=0;i<n;i+=block){
   float acc=0;for(int j=i;j<min(n,i+block);j++)acc+=x[o+j];
   parts.push_back(acc);
  }
  if(tiny&&block==64){
   while(parts.size()>1){
    int m=(parts.size()+1)/2;for(int j=m;j<int(parts.size());j++)parts[j-m]+=parts[j];
    parts.resize(m);
   }
  }
  float v=0;for(float z:parts)v+=z;total+=v;
 }
 return total;
}
template<class T,class P>void trial''')
 s=s.replace('kind==3?6:w','kind==3?6:kind==4?n:w').replace('kind>=2?0:ng','(kind==2||kind==3)?0:ng').replace('kind!=3&&','kind!=3&&kind!=4&&').replace('if(w>2048)op.', 'if(kind==4)op.RowVaryingVec(i,ag,ab);else if(w>2048)op.').replace('kind==2?i*8+j%8:j/8','kind==2?i*8+j%8:kind==4?k+j:j/8')
 s=s.replace('float inv=1.f/sqrt', '''float em=0,ei=0;
        if(bf){
         bool tiny=w<=512&&kind<2&&rows*((w+15)/16*16)<=8192&&workers==1;
         vector<float> z(w);for(int j=0;j<w;j++)z[j]=val(a[k+j]);
         em=tree(z,tiny,kind==2)/w;for(auto& t:z){t-=em;t*=t;}
         ei=1.f/sqrt(tree(z,tiny,kind==2)/w+p.epsilon);
        }
        float inv=1.f/sqrt''').replace('if(bf && got!=enc<T>(ref))bitsOff++;','''if(bf){
             int l=kind==0?j:kind==1?0:kind==2?i*8+j%8:kind==4?k+j:j/8;
             float want=j==-2?em:j==-1?ei:(val(a[k+j])-em)*ei*val(g[l])+val(b[l]);
             if(got!=enc<T>(want)){fprintf(stderr,"tree diff %d %d kind=%d row=%d col=%d got=%g exp=%g\\n",rows,w,kind,i,j,val(got),q(want));abort();}
             if(got!=enc<T>(ref))bitsOff++;
            }''')
 s=s.replace('fclose(record);','''for(int w:{48,768,2048}){trial<uint16_t,float>(9,w,4,1);trial<uint16_t,uint16_t>(9,w,4,1);}
 fclose(record);''')
 return s
src=(S/'verify_bf16_exact.py').read_text(encoding='utf8')
src=src[src.index('def make(h)'):src.index('def work(v)')].replace("'    // Batched PIPE_V Gather path for wide','    // Fast tiled vectorized path for ultra-wide'","'    // Fast tiled vectorized path for ultra-wide','    // Unified zero-stall vectorized Batches'")
src=src.replace('L(811,914)+L(1051,1112)',"between(h,'    __aicore__ inline void Expanded(', '    __aicore__ inline void GatherOneStat(')").replace('template<class... A>void VecRowSum(A...){assert(false);}','')
exec(src)
gen=make
def make(h):
 s=gen(h).replace('190*1024','180*1024')
 j=h.index('    __aicore__ inline void LoadRvBatch')
 s=s.replace('};\n}\nusing namespace NsLayerNormV3;',h[h.rindex('    template<class P>',0,j):h.index('public:',j)]+'};\n}\nusing namespace NsLayerNormV3;')
 s=s.replace('void BlockReduceSum(F,F,int,int,int,int,int){assert(false);}', 'void BlockReduceSum(F a,F b,int n,int w,int,int,int){assert(w==64);for(int i=0;i<n*8;i++){float x=0;for(int j=0;j<8;j++)x+=b.a[i*8+j];a.a[i]=x;}}')
 return s
exec(v[v.index('def test('):v.index("if __name__")])
def run(d):
 p=D/names['AB'.index(d)]
 if p.exists():
  with zipfile.ZipFile(p) as z:f={n:z.read(n) for n in parent}
 else:f={n:(D/d/n).read_bytes() for n in parent}
 return test(d,f)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
 out=list(pool.map(run,sys.argv[1:] or 'AB'))
 if len(out)==2:assert out[0]==out[1]
