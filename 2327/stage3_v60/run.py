from build import *
bold='--bold' in sys.argv
b=make(bold)
oldD=D
zname=D/('2327_S3B_BITMAP_STRIPE_CLEAN38.zip' if bold else '2327_S3A_SPLIT_TINY_DENSE8_CLEAN38.zip')
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
 for n,x in sorted(b.items()):z.writestr(zipfile.ZipInfo(n),x,zipfile.ZIP_DEFLATED,compresslevel=9)
with zipfile.ZipFile(zname if zname.exists() and '--publish' not in sys.argv else buf) as z:
 assert len(z.namelist())==38 and z.testzip() is None
 assert all(n.startswith('code/') and b'\r' not in z.read(n) and z.read(n)==b[n] for n in z.namelist())
 b={n:z.read(n) for n in z.namelist()}
 tree=D/('B' if bold else 'candidate');z.extractall(tree)
assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in b.values())==1
assert set(map(int,re.findall(rb'GET_TPL_TILING_KEY\(MULTILABELMARGINLOSS_TPL_SCH_MODE_(\d+)',b[T])))==set(range(12))
subprocess.run([sys.executable,'-X','utf8',D.parents[1]/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',tree/'code'],check=True)
s=(S/'build_s2d.py').read_text(encoding='utf8')
s=s[s.index('def verify_cpu'):s.index("if __name__")]
s=s.replace("    (vd / 'test.cpp')",'''    ts=ts.replace('if(path==3){CALL(3+dtype)}','if(path==3){if constexpr(v==0)kernelPB<3+dtype>(x,t,y,c,w,plan);else if constexpr(dtype==0){if(((MultilabelMarginLossTilingData*)plan)->classes<=16)kernelD<3>(x,t,y,c,w,plan);else kernelD<4>(x,t,y,c,w,plan);}else kernelD<5>(x,t,y,c,w,plan);}')
    ts=ts.replace('for(int c=1;c<=256;c++)','for(int c=1;c<=256;c++)')
    ts=ts.replace('  test<T>("k7"',extra_tests+'  test<T>("k7"')
    ts=ts.replace('peakUB"', 'peakUB,sortCalls"').replace('all.ub=max','all.sort+=q.sort;all.ub=max').replace('<<all.ub<<endl','<<all.ub<<","<<all.sort<<endl')
    (vd / 'test.cpp')''').replace("'-O2'","'-O0','-fno-strict-aliasing','-ffp-contract=off'").replace('capture_output=True, text=True, check=True','capture_output=True, text=True').replace("    print('S2D_2327_CPU:', res.stdout.strip())","    print(res.stdout,res.stderr[-400:]);(vd/'diff.log').write_bytes(res.stderr.encode());res.check_returncode()")
extra_tests="""  for(int c:{5,16,17,32,64,96,127,128,129,256})for(int h:{0,1,2,6,7,8}) test<T>("extra",min(16,512/c),c,r,h,min(23,c));
  for(int h:{2,3,6,7,8,11,12})test<T>("density_guard",64,256,r,h,160,false,201);
  test<T>("E2_allneg",8,64,r,0,0,true);
  test<T>("B512_t2",32,512,r,1,2,true);
  test<T>("B256_t150",64,256,r,1,150,true);
  test<T>("DENSE_17K",2,16385,r,1,520,true,600);
  test<T>("DENSE_32K",2,32768,r,1,520,true,600);
"""
if bold:s=s.replace('verify_s2d_tmp','verify_b')
import shutil
chunk=old.chunk
a=old.a
exec(s)
verify_cpu(b)
if '--publish' in sys.argv:
 tmp=zname.with_suffix('.tmp');tmp.write_bytes(buf.getvalue());tmp.replace(zname)
assert old.read(zname)==b
print(zname,len(buf.getvalue()),hashlib.sha256(buf.getvalue()).hexdigest())
