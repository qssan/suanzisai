from pathlib import Path
import os,sys,subprocess,re,importlib.util
sys.stdout.reconfigure(encoding='utf-8')
R=Path(__file__).resolve().parent;W=R/'work';tag=sys.argv[1];code=W/tag/'code'
g='C:/msys64/ucrt64/bin/g++.exe';env=dict(os.environ);env['PATH']=str(Path(g).parent)+';'+env.get('PATH','')
def run(source,name,flags=(),environment=None):
 exe=W/(tag+'-'+name+'.exe');log=R/(tag+'-'+name+'.log')
 cmd=[g,'-O3','-std=c++17','-DCTD_SOFT_MOCK','-I'+tag+'/code','-I.','-Imock_inc','-I..',*flags,os.path.relpath(source,W),'-o',exe.name]
 built=subprocess.run(cmd,env=env,cwd=W,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (R/(tag+'-'+name+'-compile.log')).write_bytes(built.stdout)
 if built.returncode:
  print(built.stdout.decode('utf-8',errors='replace'),flush=True);raise RuntimeError('compile failed')
 with log.open('w',encoding='utf-8') as f:subprocess.run([str(exe)],check=True,env=environment or env,cwd=W,stdout=f,stderr=subprocess.STDOUT)
 print(tag,name,'PASS',flush=True)
spec=importlib.util.spec_from_file_location('extract',R/'gemini/scripts/make_v715_raw_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
body=R/(tag+'_body.inc');m.extract_raw_body(code/'op_kernel/confusion_transpose_d.cpp',body)
s=(R/'gemini/scripts/direct_raw_v715_test.cpp').read_text()
s=s.replace('#include <array>','#include <array>\n#include <fstream>\n#include <cstdlib>')
s=s.replace('assert(end <= 188416 || ubLimit <= 188416 ? end <= ubLimit : true);','assert(end <= std::min(ubLimit, size_t(188416)));')
s=s.replace('NsConfusionTransposeD::SmallGatherAlignedRows(t.run, rows)','((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows))')
s=s.replace('static CaseResult RunCase(', 'static std::ofstream caseDump;\nstatic CaseResult RunCase(',1)
s=s.replace('c.tilingKey == 12);','c.tilingKey == 12\n#ifdef CTD_PADDED\n || c.tilingKey == 13\n#endif\n);')
s=s.replace('            case 5: RawModel::RawFlat', '#ifdef CTD_PADDED\n            case 13: RawModel::RawPadded(xp,yp,p);break;\n#endif\n            case 5: RawModel::RawFlat')
marker='    CaseResult res{};'
emit='''    if(caseDump && c.tilingKey==5 && ub==196608){
        caseDump<<"["<<int(dt)<<","<<yBias<<","<<xBias<<",[";
        for(size_t i=0;i<dims.size();++i){if(i)caseDump<<",";caseDump<<dims[i];}
        caseDump<<"],[";for(size_t i=0;i<perm.size();++i){if(i)caseDump<<",";caseDump<<perm[i];}caseDump<<"]]\\n";
    }
'''
s=s.replace(marker,emit+marker,1)
s=s.replace('int main() {','int main() {\n    if(const char* f=std::getenv("CTD715_CASES"))caseDump.open(f);',1)
s=s.replace('    // 4. 600 Fixed-Seed', '''    for(auto dt:{ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64}){
        std::vector<int64_t> dims(16,2),perm(16);std::iota(perm.rbegin(),perm.rend(),0);
        RunCase(dims,perm,dt,511,32,196608,99901);
    }
    // 4. 600 Fixed-Seed''')
if tag.endswith('_safe'):
 s=s.replace('    // 4. 600 Fixed-Seed','    RunCase({3,2,3,3,1051},{4,3,2,1,0},ge::DT_FLOAT16,511,32,188192,99123);\n    // 4. 600 Fixed-Seed',1)
s=s.replace('AscendC::g_blockIdx = 1;', 'AscendC::g_blockIdx = c.blockDim;')
test=R/(tag+'_checked.cpp');test.write_text(s,encoding='utf-8',newline='\n')
e=dict(env);e['CTD715_CASES']='../'+tag+'-key5-cases.jsonl'
run(test,'direct',['-DRAW_BODY_INC="'+body.name+'"'],e)
if len(sys.argv)>2 and sys.argv[2]=='direct':raise SystemExit()
for name in ['regression','extended','stratified']:run(W/(name+'.cpp'),name)
mp={0:'uint32_t',1:'uint16_t',27:'uint16_t',2:'int8_t',4:'uint8_t',6:'int16_t',7:'uint16_t',3:'int32_t',8:'uint32_t',9:'int64_t',10:'uint64_t'}
for dt,ty in mp.items():run(W/'dtype_specialized.cpp','dtype'+str(dt),['-DCTD_TEST_DTYPE='+str(dt),'-DDTYPE_X='+ty])
# Original V7.14 direct model additionally runs the new, extracted body.
t=(R/'raw_model.cpp').read_text().replace('"raw_model_body.inc"','"'+body.name+'"')
t=t.replace('c.tilingKey!=12','c.tilingKey!=12\n#ifdef CTD_PADDED\n &&c.tilingKey!=13\n#endif\n')
t=t.replace('  case 5:RawModel::RawFlat', '#ifdef CTD_PADDED\n  case 13:RawModel::RawPadded(xp,yp,p);break;\n#endif\n  case 5:RawModel::RawFlat')
t=t.replace('NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows)','((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows))')
p=R/(tag+'_v714_model.cpp');p.write_text(t,encoding='utf-8',newline='\n');run(p,'raw2614')
