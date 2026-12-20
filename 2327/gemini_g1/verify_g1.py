from pathlib import Path
import sys, subprocess, concurrent.futures
sys.dont_write_bytecode = True

D = Path(__file__).resolve().parent
S6 = D.parent / 'stage6_v62'
sys.path.insert(0, str(S6))
from build import *

# Override D and names to point to gemini_g1 zips!
D_G1 = Path(__file__).resolve().parent
names_g1 = ['2327_G1A_FIXED_S6A_CLEAN38.zip', '2327_G1B_FIXED_S6B_CLEAN38.zip']

orig = (S6.parent / 'stage4_v61' / 'run.py').read_text(encoding='utf8')
orig = orig.replace("name='2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip' if bold else '2327_S4A_ZERO_TPIPE_ALLDTYPE_V2_CLEAN38.zip'", "name=names_g1[int(bold)]")
orig = orig.replace("if path.exists():assert path.read_bytes()==out.getvalue()", "out=io.BytesIO(path.read_bytes())")
orig = orig.replace("D/name", "D_G1/name")
orig = orig.replace("D/('B' if bold else 'A')", "D_G1/('G1B' if bold else 'G1A')")
orig = orig.replace("'S3B' if parent", "'PB' if parent").replace("if parent:ts=original", "")
orig = orig.replace("(vd/'test.cpp').write_bytes(ts.encode())", '''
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
p.write_bytes(s.encode())
''').replace("'-O0'", "'-O1'")
extra = '''  for(auto dims:vector<pair<int,int>>{{1024,64},{2048,128},{512,256},{1024,512},{256,1024},{64,4096},{32,256},{64,256}}){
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
        p = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(D_G1 / 'verify_g1.py'), '--one', v], cwd=D_G1, capture_output=True)
        (D_G1 / (v + '.log')).write_bytes((p.stdout + p.stderr).replace(b'\r', b''))
        print(v, p.returncode, p.stdout.decode('utf8', 'ignore')[-500:], p.stderr.decode('utf8', 'ignore')[:600], flush=True)
        return p.returncode
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rc = list(pool.map(worker, ['--a', '--bold']))
    assert not any(rc), f'Verification failed: {rc}'
    print('ALL 2327 G1A + G1B PASSED!')
