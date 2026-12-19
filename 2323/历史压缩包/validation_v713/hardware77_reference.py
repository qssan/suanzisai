import csv, json, os, shutil, statistics, subprocess, sys
from pathlib import Path
import numpy as np

DRIVER = r'''
#include "sample_support.h"
#include "aclnn_confusion_transpose_d.h"
#include <memory>
static std::vector<int64_t> dims(std::ifstream& f) {
    int n; f>>n; std::vector<int64_t> d(n); for(auto&v:d)f>>v; return d;
}
int main(int argc,char**argv) {
 try {
    check(aclInit(nullptr)); check(aclrtSetDevice(0));
    aclrtStream stream; check(aclrtCreateStream(&stream));
    std::ifstream suite(argv[1]); std::string root;
    while(std::getline(suite,root)) {
        std::cout<<"case "<<root<<std::endl;
        std::ifstream spec(root+"/spec.txt");
        int type,transpose; spec>>type>>testBias>>transpose;
        auto xShape=dims(spec),perm=dims(spec),shape=dims(spec),yShape=dims(spec);
        size_t size=1; for(auto d:xShape)size*=d;
        const aclDataType dt=static_cast<aclDataType>(type);
        size*=dt==ACL_UINT8?1:dt==ACL_FLOAT16||dt==ACL_BF16?2:dt==ACL_INT64?8:4;
        Tensor x(xShape,dt,size,"x.bin",true,false,root);
        Tensor y(yShape,dt,size,"y.bin",false,false,root);
        auto* p=aclCreateIntArray(perm.data(),perm.size());
        auto* sh=aclCreateIntArray(shape.data(),shape.size());
        if(!p||!sh)throw std::runtime_error("attribute allocation");
        for(int repeat=0;repeat<std::stoi(argv[2]);++repeat) {
            uint64_t wsSize=0; aclOpExecutor* executor=nullptr;
            check(aclnnConfusionTransposeDGetWorkspaceSize(x.tensor,p,sh,transpose,y.tensor,&wsSize,&executor));
            void* ws=nullptr; if(wsSize)check(aclrtMalloc(&ws,wsSize,ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnConfusionTransposeD(ws,wsSize,executor,stream));
            check(aclrtSynchronizeStream(stream));
            if(ws)check(aclrtFree(ws));
        }
        x.save(root);y.save(root);x.checkGuards();y.checkGuards();
        aclDestroyIntArray(p);aclDestroyIntArray(sh);
    }
    check(aclrtDestroyStream(stream));check(aclrtResetDevice(0));check(aclFinalize());
 } catch(const std::exception&e) { std::cerr<<e.what()<<std::endl;return 2; }
}
'''

def cases():
    # ACL enum, storage dtype, byte size. Arbitrary bytes test pure data movement.
    types=[(4,'u1'),(1,'u2'),(27,'u2'),(0,'u4'),(9,'u8')]
    shapes=[
        ([2,3,4,5],[0,2,1,3],[2,4,3,5],True,'public1'),
        ([2,3,4,5],[0,2,1,3],[2,4,3,5],False,'public2'),
        ([3,4,5],[0,2,1],[3,5,4],True,'public3'),
        ([3,4,5],[0,2,1],[3,5,4],False,'public4'),
        ([2,3],[1,0],[3,2],True,'public5'),
        ([2,3,4,5,6],[0,2,1,4,3],[2,4,3,6,5],True,'public8'),
    ]
    for dt,storage in types:
        for dims,p,sh,tf,name in shapes:yield name+'_'+storage+'_'+str(dt),dims,p,sh,tf,dt,storage,0
        for rows,cols in [(16,64),(32,32),(32,64),(64,64),(20,64),(13,65),(33,63),(64,128),(128,128),(256,256),(512,512),(257,131)]:
            for bias in [0,32]:
                yield f'mat_{rows}x{cols}_dt{dt}_off{bias}',[rows,cols],[1,0],[cols,rows],True,dt,storage,bias
        for dims,p in [([3,17,19],[0,2,1]),([7,20,64],[0,2,1]),([8,16,64,64],[0,2,1,3]),([3,4,5,17],[2,0,3,1]),([2,3,4,5,7],[4,2,0,3,1])]:
            for bias in [0,32]:
                sh=[dims[a] for a in p]
                yield 'perm_'+'x'.join(map(str,dims))+f'_dt{dt}_off{bias}',dims,p,sh,True,dt,storage,bias

def execute(cmd,env,cwd,log):
    with log.open('w') as f:subprocess.run(cmd,env=env,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    variant=Path(sys.argv[1]).resolve();tag=sys.argv[2];code=variant/'code'
    work=variant/('verify_'+tag);work.mkdir(exist_ok=False)
    rng=np.random.default_rng(232376);items=[]
    for name,dims,p,sh,tf,dt,storage,bias in cases():
        folder=work/name;(folder/'input').mkdir(parents=True);(folder/'output').mkdir()
        count=int(np.prod(dims));nbytes=count*np.dtype(storage).itemsize
        raw=rng.integers(0,256,nbytes,dtype=np.uint8);x=raw.view(storage).reshape(dims)
        gold=x.transpose(p).reshape(sh) if tf else x.reshape(sh).transpose(p)
        raw.tofile(folder/'input/x.bin')
        fmt=lambda d:' '.join([str(len(d)),*map(str,d)])
        (folder/'spec.txt').write_text('\n'.join([f'{dt} {bias} {int(tf)}',fmt(dims),fmt(p),fmt(sh),fmt(gold.shape)]))
        items.append((folder,raw,gold.tobytes()))
    (work/'suite.txt').write_text('\n'.join(str(f) for f,_,_ in items))
    support=(code/'examples/sample_support.h').read_text()
    support=support.replace('struct Tensor {','inline size_t testBias=0;\nstruct Tensor {\n    void* allocation=nullptr;\n    size_t allocSize=0;')
    old='check(aclrtMalloc(&device, std::max(size_t(1), size), ACL_MEM_MALLOC_HUGE_FIRST));'
    assert support.count(old)==1
    support=support.replace(old,'''allocSize=size+2048;
        check(aclrtMalloc(&allocation,allocSize,ACL_MEM_MALLOC_HUGE_FIRST));
        device=reinterpret_cast<void*>(((reinterpret_cast<uintptr_t>(allocation)+511)&~uintptr_t(511))+testBias);
        std::vector<char> initial(allocSize,char(0xa5));
        check(aclrtMemcpy(allocation,allocSize,initial.data(),allocSize,ACL_MEMCPY_HOST_TO_DEVICE));''')
    support=support.replace('aclrtFree(device);','aclrtFree(allocation);')
    support=support.replace('    ~Tensor() {',r'''    void checkGuards() {
        std::vector<unsigned char> data(allocSize);
        check(aclrtMemcpy(data.data(),allocSize,allocation,allocSize,ACL_MEMCPY_DEVICE_TO_HOST));
        const size_t first=reinterpret_cast<uintptr_t>(device)-reinterpret_cast<uintptr_t>(allocation);
        for(size_t i=0;i<allocSize;++i)
            if((i<first||i>=first+bytes)&&data[i]!=0xa5)throw std::runtime_error("GM guard overwritten");
    }
    ~Tensor() {''')
    (work/'sample_support.h').write_text(support)
    (work/'test_aclnn_confusion_transpose_d.cpp').write_text(DRIVER)
    shutil.copy(code/'examples/CMakeLists.txt',work)
    opp=code/'build/packages/vendors/confusion_transpose_d_custom'
    env=os.environ.copy()
    for key,value in [('ASCEND_CUSTOM_OPP_PATH',opp),('LD_LIBRARY_PATH',opp/'op_api/lib')]:env[key]=str(value)+':'+env.get(key,'')
    execute(['cmake','-S','.','-B','build','-DOPP_ROOT='+str(opp)],env,work,work/'config.log')
    execute(['cmake','--build','build','-j4'],env,work,work/'compile.log')
    application=f'{work}/build/sample {work}/suite.txt 15'
    execute(['msprof','--application='+application,'--output='+str(work/'profile')],env,work,work/'profile.log')
    records=[]
    for path in (work/'profile').rglob('op_summary*.csv'):
        with path.open(encoding='utf-8-sig') as f:
            records.extend(r for r in csv.DictReader(f) if r['Op Name'].lower().replace('_','')=='confusiontransposed')
    assert len(records)==15*len(items),(len(records),len(items))
    report={}
    for i,(folder,raw,gold) in enumerate(items):
        actual=(folder/'output/y.bin').read_bytes()
        unchanged=(folder/'output/x.bin').read_bytes()==raw.tobytes()
        timings=records[i*15+5:(i+1)*15]
        times=[float(r['Task Duration(us)']) for r in timings]
        report[folder.name]={'bytes':len(gold),'bad_bytes':sum(a!=b for a,b in zip(actual,gold))+abs(len(actual)-len(gold)),
            'input_unchanged':unchanged,'gm_guards':'pass','median_us':statistics.median(times),'samples_us':times,
            'blocks':sorted({r['Block Num'] for r in timings})}
    (variant/(tag+'.json')).write_text(json.dumps(report,indent=1))
    failures={k:v for k,v in report.items() if v['bad_bytes'] or not v['input_unchanged']}
    print(variant.name,len(report),'cases','failed',len(failures),flush=True)
    if failures:print(json.dumps(failures));sys.exit(2)

previous_cases=cases
def cases():
    yield from previous_cases()
    for dt,storage in [(4,'u1'),(1,'u2'),(27,'u2'),(0,'u4'),(9,'u8')]:
        for c in [3,6,12,24,48,80,96,100]:
            for perm in [[0,2,1,3],[0,3,1,2]]:
                d=[2,7,11,c];sh=[d[a] for a in perm]
                for bias in [0,32]:
                    yield f'nhwc_c{c}_p{perm[1]}_dt{dt}_off{bias}',d,perm,sh,True,dt,storage,bias
        for batch,seq,heads,dim in [(1,17,3,8),(2,17,6,8),(2,7,12,3),(1,33,6,16),(2,7,3,16)]:
            d=[batch,seq,heads,dim];perm=[0,2,1,3];sh=[d[a] for a in perm]
            for bias in [0,32]:
                yield 'attn_'+'x'.join(map(str,d))+f'_dt{dt}_off{bias}',d,perm,sh,True,dt,storage,bias
        for a,b,c in [(7,11,8),(7,11,12),(7,11,24),(17,6,8),(13,17,16)]:
            for bias in [0,32]:
                yield f'run_{a}x{b}x{c}_dt{dt}_off{bias}',[a,b,c],[1,0,2],[b,a,c],True,dt,storage,bias
if __name__=='__main__':main()

