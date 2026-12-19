from build import *
import shutil
bold='--bold' in sys.argv
parent='--parent' in sys.argv
vd=D/('S3B' if parent else ('B' if bold else 'A'))
name='2327_S4B_NO_SYNCALL_AND_DENSE_VEC_V2_CLEAN38.zip' if bold else '2327_S4A_ZERO_TPIPE_ALLDTYPE_V2_CLEAN38.zip'
out=io.BytesIO()
with zipfile.ZipFile(out,'w') as f:
    for n,x in sorted(make(bold).items()):
        f.writestr(zipfile.ZipInfo(n),x,compress_type=8,compresslevel=9)
path=D/name
if parent:
    path=source
    name=path.name
    out=io.BytesIO(path.read_bytes())
if '--publish' in sys.argv and not path.exists():
    with path.open('xb') as f:f.write(out.getvalue())
if path.exists():assert path.read_bytes()==out.getvalue()
with zipfile.ZipFile(path if path.exists() else out) as f:
    assert f.testzip() is None and len(f.namelist())==38 and set(f.namelist())==set(base)
    b={n:f.read(n) for n in f.namelist()}
    assert all(n.startswith('code/') and not n.endswith(('/','.orig','.rej')) and b'\r' not in x for n,x in b.items())
    assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in b.values())==1
    assert set(map(int,re.findall(rb'GET_TPL_TILING_KEY\(MULTILABELMARGINLOSS_TPL_SCH_MODE_(\d+)', b[T])))==set(range(12))
    f.extractall(vd/'A')
print(name,len(out.getvalue()),hashlib.sha256(out.getvalue()).hexdigest(),flush=True)
for n in b:
    if b[n]==base[n]:continue
    diff=list(difflib.unified_diff(base[n].decode().splitlines(),b[n].decode().splitlines(),lineterm=''))
    print(n,sum(l.startswith('+') for l in diff)-1,sum(l.startswith('-') for l in diff)-1)
    (vd/(Path(n).name+'.diff')).write_bytes(('\n'.join(diff)+'\n').encode())
subprocess.run([sys.executable,'-X','utf8',D.parents[1]/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',vd/'A/code'],check=True)
# Use the PB and device/host adapters from stage 2, including synthetic UB and multicore barrier.
import inspect
a=ref.a
chunk=ref.chunk
adapter=inspect.getsource(ref.verify_cpu)
adapter=adapter[:adapter.index("    vd = D /")]+"    return out\n"
exec(adapter)
(vd/'generated.inc').write_bytes(verify_cpu(b).encode())
for n in ('mock.hpp','cases.inc'):
    (vd/n).write_bytes((S/'verify_b'/n).read_bytes().replace(b'\r',b''))
original=ts=(S/'verify_b/test.cpp').read_text()
route=make(False)[T].decode().split('    if (useTinySmallKey) {')[1].split('p->tile = elemSize;')[0].strip().removeprefix('if (').split(') {')[0]
ts=ts.replace('else if constexpr(dtype==0){if(((MultilabelMarginLossTilingData*)plan)->classes<=16)kernelD<3>(x,t,y,c,w,plan);else kernelD<4>(x,t,y,c,w,plan);}else kernelD<5>(x,t,y,c,w,plan);','''else {
 auto *q=(MultilabelMarginLossTilingData*)plan;
 auto un=q->rows,uc=q->classes,uk=q->labels;
 if ('''+route+'''){q->tile=dtype?2:4;kernelD<3>(x,t,y,c,w,plan);}
 else if constexpr(dtype==0) kernelD<4>(x,t,y,c,w,plan);else kernelD<5>(x,t,y,c,w,plan);}''')
assert 'q->tile' in ts
if parent:ts=original
ts=ts.replace('  auto b=gold.data()', '''  if(kind==13){a[0]=1;a[1]=1;a[2]=c+1;}
  if(kind==14){for(int j=0;j<k;j++)a[j]=j<(r%6)?(r+j*3)%c:-1;}
  if(kind==15){for(int j=0;j<k;j++)a[j]=j<density?(r*7+j*17)%c:-1;}
  if(kind==16){for(int j=0;j<k;j++)a[j]=j<density?(r*7+j*7919)%c:-1;}
  auto b=gold.data()''')
ts=ts.replace('  test<T>("k7"', '''  for(int c=1;c<=64;c++)for(int kind:{0,1,2,3,6,7,8,11,14})
    test<T>("thin",4,c,r,kind,3,false,4);
  for(int c:{16,32,64,96,128})for(int n:{2,4,8,16})if(n*c<=512)
    test<T>("ragged",n,c,r,14,5,true);
  test<T>("dup_oob",4,16,r,13,3,true);
  test<T>("none_direct",96,256,r,15,4,true);
  test<T>("none_direct16",192,256,r,15,4,true);
  test<T>("none_offset",96,256,r,3,4,true);
  test<T>("B512_sparse",32,512,r,15,2,true);
  test<T>("B256_real",32,256,r,15,150,true);
  test<T>("B512_real",32,512,r,15,16,true);
  test<T>("R4096",8,4096,r,15,200,true);
  test<T>("M16384",2,16384,r,15,200,true);
  test<T>("Mscatter",2,16384,r,16,200,true);
  test<T>("k7"''')
ts=ts.replace('sizeof(T),48','sizeof(T),40')
ts=ts.replace('  if(!v){copy', '''  if(kind>=13){
    vector<double> exact(y.size(),0.0);
    for(int r=0;r<n;r++){
      double row=0;
      for(int j=0;j<k&&l[r*k+j]>=0;j++){
        int u=l[r*k+j];if(u>=c)continue;
        for(int q=0;q<c;q++)if(!gold[r*c+q])
          row+=max(0.f,(1.f+decode(x[r*c+q]))-decode(x[r*c+u]));
      }
      exact[red?0:r]+=row/c/(red==1?n:1);
    }
    for(size_t idx=0;idx<y.size();idx++){
      double g=exact[idx],f=decode(y[idx]);
      assert(abs(f-g)<=max(1.,abs(g))*(dt==0?1.e-5:dt==1?0.001:0.008));
    }
  }
  if(!v){copy''')
(vd/'test.cpp').write_bytes(ts.encode())
subprocess.run(['g++','-std=c++20','-O0','-fno-strict-aliasing','-ffp-contract=off','-pthread','-I','.','test.cpp','-o','test.exe'],cwd=vd,check=True)
res=subprocess.run([str(vd/'test.exe')],cwd=vd,capture_output=True)
(vd/'diff.log').write_bytes(res.stderr.replace(b'\r',b''))
print(res.stdout.decode(),res.stderr[-500:].decode(errors='replace'))
res.check_returncode()
(vd/'metrics.csv').write_bytes((vd/'metrics.csv').read_bytes().replace(b'\r',b''))
assert int(res.stdout.split()[-1])<=184320
