from build import *
import concurrent.futures
orig=(D.parent/'stage4_v61/run.py').read_text(encoding='utf8')
orig=orig.replace("name='2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip' if bold else '2327_S4A_ZERO_TPIPE_ALLDTYPE_V2_CLEAN38.zip'","name=names[int(bold)]").replace("'S3B' if parent","'PB' if parent").replace("if parent:ts=original","")
orig=orig.replace("(vd/'test.cpp').write_bytes(ts.encode())",'''
ts=ts.replace('  test<T>("k7"',extra+'  test<T>("k7"')
ts=ts.replace('      assert(abs(f-g)', """      if(dt==1 && g>=65520.0){
        cout<<setprecision(17)<<"fp16 overflow "<<name<<" N="<<n<<" C="<<c<<" dtype=fp16 reduction="<<red<<" v="<<v<<" f="<<f<<" g="<<g<<endl;
        assert(isfinite(g)&&isinf(f)&&f>0&&isinf(decode(encode<T>(float(g)))));continue;
      }
      if(!(abs(f-g)<=max(1.,abs(g))*(dt==0?1.e-5:dt==1?0.001:0.008)))cerr<<setprecision(17)<<"FAIL "<<name<<" N="<<n<<" C="<<c<<" dtype="<<dt<<" reduction="<<red<<" v="<<v<<" f="<<f<<" g="<<g<<endl;
      assert(abs(f-g)""")
(vd/'test.cpp').write_bytes(ts.encode())
p=vd/'mock.hpp'
s=p.read_text().replace('T* p=nullptr;', 'T* p=nullptr;T* GetPhyAddr(){return p;}').replace('m.ub=7936;', 'if(!m.pipe)m.ub=8704;')
s=s.replace('#include "generated.inc"', 'template<class A,class B>void CastImpl(A* a,B* b,AscendC::RoundMode,int n){m.vec++;m.cast++;for(int i=0;i<n;i++)a[i]=float(b[i]);}\\n#include "generated.inc"')
p.write_bytes(s.encode())
''').replace("'-O0'","'-O1'")
extra='''  for(auto dims:vector<pair<int,int>>{{1024,64},{2048,128},{512,256},{1024,512},{256,1024},{64,4096},{32,256},{64,256}}){
    for(int t:{2,16,min(150,dims.second*3/4)}){
      string tag="proxy_"+to_string(dims.first)+"x"+to_string(dims.second)+"_"+to_string(t)+"_"+to_string(r)+"_"+to_string(is_same_v<T,float>?0:is_same_v<T,half>?1:2);
      test<T>(tag,dims.first,dims.second,r,15,t,true);
    }
  }
'''
if '--one' in sys.argv:
 exec(orig)
else:
 def worker(v):
  p=subprocess.run([sys.executable,'-B','-X','utf8','run.py','--one',v,*sys.argv[1:]],cwd=D,capture_output=True)
  (D/(v+'.log')).write_bytes((p.stdout+p.stderr).replace(b'\r',b''))
  print(v,p.returncode,p.stdout[-580:],p.stderr[:740],flush=True)
  return p.returncode
 with concurrent.futures.ThreadPoolExecutor(3) as pool:assert not any(list(pool.map(worker,['--parent','--a','--bold'])))
