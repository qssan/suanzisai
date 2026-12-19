"""Compile the real host + kernel header and source against the workspace DMA/5HD model."""
from build import *
import shutil,os,concurrent.futures
mock=P/'validation_v716/round4/work'
def matrix(half):
    C=[]
    def add(tag,dtype,shape,perm,target,tf=1,cores=48):
        if (dtype in (1,27))==half:C.append((tag,dtype,shape,perm,target,tf,cores))
    for i,(s,p,t,dt,tf) in enumerate([
        ([2,3,4,5],[0,2,1,3],[2,4,3,5],0,1),([2,3,4,5],[0,2,1,3],[2,4,3,5],1,0),
        ([3,4,5],[0,2,1],[3,5,4],27,1),([3,4,5],[0,2,1],[3,5,4],4,0),
        ([2,3],[1,0],[3,2],0,1)]):add('T'+str(i+1),dt,s,p,t,tf)
    for r,c,dt in [(512,512,0),(1024,512,0),(256,1024,1),(1024,2048,1),
                   (256,257,0),(128,511,0),(512,513,1),(256,260,1),(256,512,4),
                   (1024,32,0),(128,704,1),(64,128,4),(32,64,4),(8,128,4),(8,2048,4),(24,512,4)]:
        add(f'mat{r}x{c}',dt,[r,c],[1,0],[c,r])
    for dt,width in [(0,4),(1,2),(27,2),(4,1)]:
        for size in (65536,65568,81920,98304,130944,131072):
            n=size//width
            add(f'RE_{dt}_{size}',dt,[2,4,n//8],[1,0,2],[4,2,n//8])
            add(f'unit_{dt}_{size}',dt,[2,2,n],[1,0,2],[2,2,n])
    add('rank5',0,[2,3,4,128,128],[2,0,1,4,3],[4,2,3,128,128],1,48)
    add('rank6',1,[2,3,4,2,128,256],[2,1,0,3,5,4],[4,3,2,2,256,128],1,48)
    add('bank',0,[128,3072],[1,0],[3072,128],1,48)
    add('bankHalf',1,[256,6144],[1,0],[6144,256],1,48)
    for cores in (3,17,40,48):
        add('planes'+str(cores),0,[3,128,257],[0,2,1],[3,257,128],1,cores)
        add('packed'+str(cores),1,[512,128,3],[1,0,2],[128,512,3],1,cores)
        add('short'+str(cores),0,[64,1024],[1,0],[1024,64],1,cores)
    return C
def arr(v):return '{'+','.join(map(str,v))+'}'
def work(v,half):
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        w=Path(tmp)
        if '--draft' in sys.argv:
            for n,x in build(v).items():
                (w/n).parent.mkdir(exist_ok=True,parents=True)
                (w/n).write_bytes(x)
        else:
            with zipfile.ZipFile(D/names['ABC'.index(v)]) as z:
                assert z.testzip() is None
                z.extractall(w)
        shutil.copytree(mock/'mock_inc',w/'inc')
        s=(mock/'mock_ascend.hpp').read_text(encoding='utf8')
        s='''#include <vector>
#include <cassert>
static std::vector<unsigned char> hits;
'''+s.replace('for(uint64_t k=(begin-', '''for(uint64_t j=0;j<p.blockLen;++j)assert(hits[begin-origin+j]++==0);
            for(uint64_t k=(begin-''')
        assert 'hits[begin' in s
        (w/'mock_ascend.hpp').write_bytes(s.encode())
        r=(mock/'regression.cpp').read_text(encoding='utf8').split('#ifdef NEXT_ARM')[0]
        k=(w/K).read_text(encoding='utf8')
        parts=[('void RawRepeat(', 'template<class T>'),('void RawRead(', 'template<class T>'),
               ('void RawScalarReady()', '__aicore__ inline void RawSeedGeneral'),
               ('void RawSmall(', '__aicore__ inline void RawSmallGather'),
               ('template<class T>\n__aicore__ inline void RawReorderByte', '#endif')]
        raw=''.join(segment(k,a,b) for a,b in parts)
        raw=raw.replace('__ubuf__','').replace('__gm__','')
        import re
        raw=re.sub(r'uint64_t\((256[^;]*)\);',r'uint64_t(ub + \1);',raw)
        assert raw.count('uint64_t(ub + ')==6
        r=r.replace('static gert::StorageShape',inc('raw_model.inc').replace('// EXTRACT',raw)+'\nstatic gert::StorageShape')
        r=r.replace('    AscendC::g_checkedOutput=yPtr;', '    raw_model::verify(ctx.tilingKey,ctx.raw.buf.data(),xPtr,ref);\n    AscendC::g_checkedOutput=yPtr;')
        r=r.replace('AscendC::g_checkedOutput=yPtr;', 'hits.assign(totalBytes,0);AscendC::g_checkedOutput=yPtr;')
        r=r.replace('assert(xRaw==originalInput);','''assert(xRaw==originalInput);
    assert(totalStats.dmaWriteBytes==totalBytes);
    for(auto h:hits)assert(h==1);
    for(auto owner:AscendC::g_outputOwners)assert(owner>=0);''')
        r+=r'''
int main(){
 auto trial=[](const char* tag,int dt,std::vector<int64_t> x,std::vector<int64_t> perm,std::vector<int64_t> out,int tf,int cores){
 for(int bias=0;bias<512;bias+=32){
   uint64_t key=0;uint32_t blocks=0;AscendC::SimStats stats{};
   assert(RunCTDCase(x,perm,out,tf,static_cast<ge::DataType>(dt),bias,nullptr,nullptr,&stats,&blocks,&key,1,196608,cores,-1,0));
   std::cout<<tag<<","<<bias<<","<<key<<","<<blocks<<","<<stats.dayActive<<","<<stats.dmaWriteBytes<<","<<stats.peakUbBytes<<","<<stats.trans5hdOps<<","<<stats.gatherOps<<std::endl;
 }};
'''
        for tag,dt,x,p,o,tf,cores in matrix(half):
            r+=f'trial("{tag}",{dt},{arr(x)},{arr(p)},{arr(o)},{tf},{cores});\n'
        if not half:r+='assert(raw_model::runs && raw_model::seedRuns);\n'
        (w/'test.cpp').write_bytes((r+'}\n').encode())
        cmd=['g++','-std=c++17','-O2','-DCTD_SOFT_MOCK','-I.','-Iinc','-Icode','test.cpp','-o','test.exe']
        if half:cmd.insert(1,'-DDTYPE_X=uint16_t')
        p=subprocess.run(cmd,cwd=w,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[:1800])
        p=subprocess.run([str(w/'test.exe')],cwd=w,capture_output=True)
        if p.returncode:raise RuntimeError((v,half,p.stdout[-180:],p.stderr[-700:]))
        return p.stdout.decode().splitlines()
def main():
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        jobs={(v,h):pool.submit(work,v,h) for v in 'ABC' for h in (0,1)}
        for v in 'ABC':
            lines=jobs[v,0].result()+jobs[v,1].result()
            rows=[l.split(',') for l in lines]
            assert len(rows)==sum(len(matrix(h)) for h in (0,1))*16
            for n,bias,k,cores,used,nbytes,peak,hd,gather in rows:
                if n in ('mat512x512','mat1024x512','mat256x1024','mat1024x2048'):
                    assert k=='6'
                    if v!='A' and bias!='0':
                        assert int(peak)<172*1024
                        assert int(used)==48,(v,n,bias,cores,used,hd)
                        if n=='mat1024x2048':assert int(hd)>0
            if v=='C':assert all(r[2]=='3' for r in rows if r[0].startswith('T'))
            print(v,'PASS cases',len(rows),'bytes',sum(int(r[5]) for r in rows),'peak',max(int(r[6]) for r in rows))
            print([l for l in lines if l.split(',')[0] in ('T1','T2','T3','T4','T5','mat512x512','mat1024x512','mat256x1024','mat1024x2048','RE_1_65568') and l.split(',')[1]=='32'])
            (D/(v+'.csv')).write_bytes(('tag,bias,key,blocks,writers,bytes,ub,hd,gather\n'+'\n'.join(lines)+'\n').encode())
if __name__=='__main__':main()
