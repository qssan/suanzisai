from build import D,source,K,lines
from pathlib import Path
import subprocess,sys,tempfile
code=Path(sys.argv[1])
t=(code/'op_host/confusion_transpose_d_tiling.cpp').read_text()
k=(code/'op_kernel/confusion_transpose_d.cpp').read_text()
assert 'RawNonLast(' not in k and 'usePad' not in k and 'RawGridTranspose' not in k
assert ('RawByteGather(' in k)==('HalfGrid(' in k)==(sys.argv[2]=='767')
assert '180U * 1024U - 256U' in t and '184U * 1024U' not in t
old=source(765)[K].decode()
raw=lines(old,877,1036).replace('__aicore__','').replace('__gm__','').replace('__ubuf__','')
assert raw.count('(256ULL +')==3
raw=raw.replace('(256ULL +','(ubuf + 256ULL +')
host=lines(t,11,22)+lines(t,156,461)
with tempfile.TemporaryDirectory() as td:
    path=Path(td)/'probe.cpp'
    path.write_text((D/'probe.cpp').read_text(encoding='utf-8-sig').replace('// SOURCE',host+raw))
    exe=path.with_suffix('.exe')
    subprocess.run(['g++','-std=c++17','-O2','-I',code,path,'-o',exe],check=True)
    subprocess.run([exe],check=True)
def a(x):return (x+31)&~31
peak=0
for n in range(16,16385):
    end=256
    for part in [n,n,2*n,2*n,4*n]+[4*min(1024,n)]*3:
        assert end%32==0
        end+=a(part)
    peak=max(peak,end)
assert peak==176384
cases=0
for span in (16,32,64,128,256,512):
    for width in range(16,129,16):
        for active in range(1,width+1):
            c=(active-1)//16*16
            for i in range(16):
                assert (span-16+i)*width*2+c*2+32<=span*width*2
                assert (c+i)*span*2+(span//16-1)*32+32<=span*width*2
                cases+=1
for n in [0,1,16384,16385,2**31-1,2**31,2**32-1,2**32,2**32+1,2**40]:
    for bias in range(512):
        for cores in {1,min(48,max(1,(n+2047)//2048))}:
            groups=(n+bias+511)//512
            base,extra=divmod(groups,cores)
            cuts=[0]+[(i*base+min(i,extra))*512-bias for i in range(1,cores)]+[n]
            assert cuts==sorted(cuts) and all((x+bias)%512==0 for x in cuts[1:-1])
for rank in (1,2,4,6,8,16,25):
    for w in (1,2,4,8):
        for run in (w,32,33*w,65535*w,65536*w,2**32):
            for rows in (1,2,1024,4095,4096,2**24):
                slots=4 if a(run)*min(4095,rows)<=32768 else 2
                cap=min(65536,184064//slots)
                assert cap%32==0 and 256+slots*cap<=184320
                count=min(4095,cap//a(run))
                assert count<=2048 and count*a(run)<=cap
print('PASS byte peak',peak,'half lane bounds',cases,'ownership biases 0..511')
# Check the guarded 2-D seed expansion against a direct inverse permutation.
if sys.argv[2]=='767':
    seeds=0
    for r in range(8,8193,8):
        for c in range(2,16384//r+1):
            if r*c%128 or (r>=64 and r%32==0 and c>=32):continue
            if min(r,c)<=4 and r*c<=4095:continue
            index=[2*i*c for i in range(8)]
            for count,delta in [(r//8,16*c),(c,2)]:
                step=1
                while step<count:
                    index.extend([x+step*delta for x in index[:min(step,count-step)*(len(index)//step)]])
                    step*=2
            assert len(index)==r*c
            assert all(x==2*((i%r)*c+i//r) for i,x in enumerate(index))
            seeds+=1
    print('PASS guarded seed inverse maps',seeds)
