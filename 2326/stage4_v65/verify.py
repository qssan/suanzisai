from build import *
orig_inc=inc
def inc(n):
 s=(S/n).read_text(encoding='utf8')
 if n!='check.cpp':return s
 s=s.replace('LayerNormV3TinyBf16 op;', 'conditional_t<is_same_v<T,P>,LayerNormV3TinyBf16,MixedTinyBf16> op;').replace('LayerNormV3Tiny<T> op;', 'conditional_t<is_same_v<T,P>,LayerNormV3Tiny<T>,MixedTiny<T>> op;')
 s=s.replace('op.WideTiledBf16(i,ag,ab)','op.WideTiled(i,ag,ab)').replace('p.rows=rows;', 'p.ubBytes=196608;p.rows=rows;')
 s=s.replace('int cases=0;', '''int cases=0;
 FILE* record;
 bool nostats=false;
 int seqMismatch=0, seqChecks=0;
 ''').replace('    if(kind==2){','''    if(nostats) M=R=nullptr;
    int old=barriers,oldG=gathers,oldT=transposes;
    if(kind==2){''')
 s=s.replace('    for(int i=0;i<rows;i++){','''    if((cases<12 || w>=768)&&!nostats)
       printf("N=%d W=%d kind=%d BF=%d mixed=%d bar=%d gather=%d hd=%d UB=%d\\n",rows,w,kind,bf,int(!is_same_v<T,P>),barriers-old,gathers-oldG,transposes-oldT,allocSize);
    fwrite(out.data(),sizeof(T),nostats?n:n+2*rows,record);
    for(int i=0;i<rows;i++){''')
 s=s.replace('for(int j=-2;j<w;j++){','for(int j=nostats?0:-2;j<w;j++){')
 s=s.replace('ref=(bf?q(d):d)*inv*val(g[l])+val(b[l]);','ref=(kind==1&&bf?q(d)*(inv*val(g[l])):(bf?q(d):d)*inv*val(g[l]))+val(b[l]);')
 s=s.replace('q(m/float(w))','q(m*p.invWidth)').replace('q(v/float(w))','q(v*p.invWidth)')
 s=s.replace('int main(){','int main(){record=fopen("outputs.bin","wb");assert(record);')
 s=s.replace(' printf("PASS cases=', ''' printf("initial cases=%d values=%lld peak=%d\\n",cases,tested,peak);
 for(int r=1;r<=64;r++){
    for(int w: {1,3,7,8,15,16,17,24,31,32,33,47,48,49,63,64}){
      if(r*((w+15)/16*16)>2048)continue;
      for(int kind:{0,1}){
       nostats=((r+w+kind)%5==0);
       trial<uint16_t,uint16_t>(r,w,kind,1);
       trial<uint16_t,float>(r,w,kind,1);
       trial<float,float>(r,w,kind,1);
       trial<half,half>(r,w,kind,1);
       trial<half,float>(r,w,kind,1);
      }
    }
 }
 nostats=false;
 for(int r:{2,3,4,8,9,13,16,17,23,24,31,32,33,47,48,63,64}){
    for(int w:{96,128,256,768,1024,4096})trial<uint16_t,uint16_t>(r,w,0,1);
 }
 for(int w:{8192,32768})for(int workers:{1,2,8})trial<uint16_t,uint16_t>(8,w,0,workers);
 fclose(record);
 printf("PASS cases=''')
 return s
src=(S/'verify_bf16_exact.py').read_text(encoding='utf8')
exec(src[src.index('def make(h)'):src.index('def work(v)')].replace("'    // Fast tiled vectorized path for ultra-wide'","'    // Unified zero-stall vectorized Batches'"))
def test(d,f):
 w=D/d
 w.mkdir(exist_ok=True)
 code=make(f[H].decode()).replace('p.repeatTimes==1?0:16','p.repeatTimes==1?0:p.dstRepStride')
 code=code.replace('++transposes;', 'assert(p.repeatTimes==1 || (p.dstRepStride>=16 && p.dstRepStride<=64 && p.dstRepStride%16==0));++transposes;')
 code=code.replace('a.a[i]=b.a[(idx.a[i]+bias)/4];','{assert((uint8_t*)(b.a+(idx.a[i]+bias)/4+1)<=ub+allocSize);a.a[i]=b.a[(idx.a[i]+bias)/4];}')
 (w/'run.cpp').write_bytes(code.encode())
 (w/'layer_norm_v3_tiling_data.h').write_bytes(f[F])
 subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fno-strict-aliasing','run.cpp','-o','check.exe'],cwd=w,check=True)
 r=subprocess.run([str(w/'check.exe')],cwd=w,capture_output=True)
 (w/'counts.log').write_bytes((r.stdout+r.stderr).replace(b'\r',b''))
 print(d,r.stdout[-140:],r.stderr[:530],flush=True)
 r.check_returncode()
 return (w/'outputs.bin').read_bytes()
if __name__=='__main__':
 for d in sys.argv[1:] or ['PB','A','B']:
  if d=='PB':f=parent
  else:
   p=D/names['AB'.index(d)]
   if not p.exists():
    f={n:(D/d/n).read_bytes() for n in parent}
   else:
    with zipfile.ZipFile(p) as z:f={n:z.read(n) for n in z.namelist()}
  data=test(d,f)
  if d!='PB':
   pb=(D/'PB/outputs.bin').read_bytes()
   print('byte mismatch',sum(a!=b for a,b in zip(data,pb)),len(data),flush=True)
   assert data==pb
