from pathlib import Path
import hashlib,io,zipfile,json,subprocess,sys
R=Path(__file__).resolve().parent
D=R/'round3'
files=set()
def sha(b):return hashlib.sha256(b).hexdigest()
def add(n,data):
 p=D/n;p.parent.mkdir(exist_ok=True,parents=True)
 p.write_bytes(data)
 files.add(n)
def pack(out,parts):
 with zipfile.ZipFile(out,'w') as z:
  for n,data in sorted(parts.items()):
   i=zipfile.ZipInfo(n,(2026,12,14,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED
   z.writestr(i,data)
def dump(a):return (json.dumps(a,indent=1,sort_keys=True,ensure_ascii=False)+'\n').encode()
b='ConfusionTransposeD_2323_v7.16.zip'
with zipfile.ZipFile(R/'Gemini_2323_Round2.zip') as z:
 for n in z.namelist():
  if n in (b,'package.json','training500.json','baseline_500.csv','day.py') or n.startswith(('raw/','work/')):
   add(n,z.read(n))
assert sha((D/b).read_bytes())=='b5f57cee92de1ddef7cd36645601a0e06f8adf2e61d921100884fd52058a1241'
with zipfile.ZipFile(D/b) as z:
 base={n[5:]:z.read(n) for n in z.namelist()}
 assert z.testzip() is None and len(base)==38
with zipfile.ZipFile(Path.home()/'Downloads/validation_v718_gemini.zip') as z:
 meta={};parts={}
 for i in range(1,19):
  for k in 'ABCD':
   tag=f'G{i:02}{k}'
   d={n:z.read('cases/'+tag+'/code/'+n) for n in base}
   changed=sorted(n for n in d if d[n]!=base[n])
   assert set(changed)<= {'op_host/confusion_transpose_d_tiling.cpp','op_kernel/confusion_transpose_d.cpp','op_kernel/confusion_transpose_d.h'}
   for n in changed:parts[tag+'/'+n]=d[n]
   meta[tag]={'tree':sha(json.dumps({n:sha(v) for n,v in d.items()},sort_keys=True,separators=(',',':')).encode()),'changed':changed}
 parts['manifest.json']=dump(meta)
 stream=io.BytesIO();pack(stream,parts)
 add('v718_source_only.zip',stream.getvalue())
 print(len(meta),'legacy tags,',len({x['tree'] for x in meta.values()}),'unique trees,',sum(not v['changed'] for v in meta.values()),'unchanged')
s=(D/'raw/direct.cpp').read_text(encoding='utf8').split('int main(int argc')[0].replace('c.platform.cores = 48;', 'c.platform.cores = dayCores;').replace('static ExecReport RunCase(', 'static uint32_t dayCores=48;\nstatic ExecReport RunCase(')
s=s.replace('uint64_t dma_reads = 0;', 'uint64_t raw_bytes=0, raw_blocks=0, dma_reads = 0;')
s=s.replace('++cur.dma_reads;', '++cur.dma_reads;cur.raw_bytes+=uint64_t(blocks)*bytes;cur.raw_blocks+=blocks;')
s=s.replace('ExecReport rep{};', 'ExecReport rep{}; AscendC::g_stats={};')
s=s.replace('rep.executed = true;', '''for (auto own:AscendC::g_outputOwners) assert(own>=0);
    rep.executed = true;''')
s+='\n#include <set>\nstatic std::vector'+(D/'work/replay500.cpp').read_text(encoding='utf8').split('static std::vector',1)[1].split('int main(')[0]
s+=r'''int main(int argc, char** argv){
    assert(argc==2);
    std::ifstream in(argv[1]); assert(in);
    std::string name;
    int dt,tf;
    size_t xb,yb; uint64_t ub;
    std::cout<<"name,key,executed,peak_ub,vec_gather_elems,vec_gather_calls,vec_cast,pipe_barriers,sv_waits,vs_waits,dma_reads,dma_writes,dma_write_blocks,read_bytes,read_blocks,write_cores,high_write_blocks\n";
    while(in>>name>>dt>>tf>>xb>>yb>>dayCores>>ub){
        const auto x=dims(in),perm=dims(in),shape=dims(in);
        assert(in && dayCores && xb<512 && yb<512);
        uint32_t seed=2166136261U;
        for(unsigned char ch:name) seed=(seed^ch)*16777619U;
        auto r=RunCase(x,perm,shape,tf!=0,static_cast<ge::DataType>(dt),xb,yb,ub,seed);
        auto c=r.cnt;
        std::cout<<name<<','<<r.key<<','<<int(r.executed)<<',';
        if(!r.executed) std::cout<<std::string(13,',');
        else {
            auto& a=AscendC::g_stats;
            std::set<int> owners(AscendC::g_outputOwners.begin(),AscendC::g_outputOwners.end());
            std::cout<<std::max<uint64_t>(c.peak_ub,a.peakUbBytes)<<',';
            if(r.key==10 || a.dayWrite)std::cout<<std::string(6,',');
            else std::cout<<c.vec_gather_elems<<','<<c.vec_gather_calls<<','<<c.vec_cast<<','<<c.pipe_barriers<<','<<c.sv_waits<<','<<c.vs_waits<<',';
            std::cout<<c.dma_reads+a.dmaReadCalls<<','<<c.dma_writes+a.dmaWriteCalls<<','<<c.dma_write_blocks+a.dayWrite
                     <<','<<c.raw_bytes+a.dmaReadBytes<<','<<c.raw_blocks+a.dayRead<<','<<owners.size()<<','<<a.dayWrite;
        }
        std::cout<<std::endl;
    }
    return 0;
}
'''
add('raw/raw_sweep.cpp',s.encode())
files.update(['sweep.py','families.py','ALGORITHMS.md'])
for n in ('roofline.py','jobs.py'):
 if (D/n).is_file():
  subprocess.run([sys.executable,n],cwd=D,check=True)
  files.add(n)
for n in ('START_HERE.md','ROOFLINE.md','TASKS.csv','large_proxy.txt','roofline500.csv','strata.json','audit.py','HOW_TO_RUN.md','PROFILES.csv','PROBES.md'):
 if (D/n).is_file():files.add(n)
add('KIT_SHA256.txt',''.join(sha((D/n).read_bytes())+'  '+n+'\n' for n in sorted(files)).encode())
out=R/'Gemini_2323_Round3.zip'
pack(out,{n:(D/n).read_bytes() for n in files})
with zipfile.ZipFile(out) as z:
 assert len(files)==len(z.namelist()) and z.testzip() is None
 for n in z.namelist():
  data=z.read(n)
  assert b'jt_' not in data and b'@113.47.' not in data
print(len(files),out.stat().st_size,sha(out.read_bytes()))
