from pathlib import Path
import sys,os,subprocess,importlib.util
R=Path(__file__).resolve().parent;W=R/'work';g='C:/msys64/ucrt64/bin/g++.exe'
env=dict(os.environ);env['PATH']=str(Path(g).parent)+';'+env['PATH']
def run(name,src,flags=[],args=[]):
 exe=tag+'-'+name+'.exe'
 cmd=[g,'-O3','-std=c++17','-DCTD_SOFT_MOCK','-I'+tag+'/code','-I.','-Imock_inc','-I..',*flags,os.path.relpath(src,W),'-o',exe]
 with (R/(exe[:-4]+'-compile.log')).open('wb') as f:subprocess.run(cmd,cwd=W,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
 with (R/(exe[:-4]+'.log')).open('wb') as f:subprocess.run([str(W/exe),*args],cwd=W,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
 print(tag,name,'pass',flush=True)
def direct():
 spec=importlib.util.spec_from_file_location('extract',R/'gemini/scripts/make_v716_raw_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 body=R/(tag+'_body.inc');m.extract_raw_body(W/tag/'code/op_kernel/confusion_transpose_d.cpp',body)
 s=(R/'gemini/scripts/direct_v716_test.cpp').read_text(encoding='utf-8')
 if 'RawMergedRows(' in body.read_text():
  s=s.replace('c.tilingKey == 12);','c.tilingKey == 12 || c.tilingKey == 13);')
  s=s.replace('case 8: RawModel', 'case 13: RawModel::RawMergedRows(xp,yp,p);break;\n                case 8: RawModel')
  s=s.replace('if (c.tilingKey == 8 || c.tilingKey == 9)', 'if (c.tilingKey == 8 || c.tilingKey == 9 || c.tilingKey == 13)')
  s=s.replace('if (c.tilingKey == 8) RawModel::RawRows', 'if (c.tilingKey == 13) RawModel::RawMergedRows(xp,yp,p);else if (c.tilingKey == 8) RawModel::RawRows')
  s=s.replace('if (r.key == 8)', 'if (r.key == 8 || r.key == 13)').replace('if (c.tilingKey == 8) {','if (c.tilingKey == 8 || c.tilingKey == 13) {')
 s=s.replace('NsConfusionTransposeD::SmallGatherAlignedRows(t.run, rows)','((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows))')
 s=s.replace('AscendC::g_maxPeakUb = 0;', 'AscendC::g_stats.peakUbBytes = 0;')
 s=s.replace('AscendC::g_maxPeakUb','AscendC::g_stats.peakUbBytes').replace('assert(AscendC::g_stats.peakUbBytes <= ub','assert(AscendC::g_stats.peakUbBytes > 0 && AscendC::g_stats.peakUbBytes <= ub')
 test=R/(tag+'_direct.cpp');test.write_text(s,encoding='utf-8',newline='\n')
 run('direct',test,['-DRAW_BODY_INC="'+body.name+'"'],['../gemini/results/bench_210.txt'])
def full():
 s=(R.parent/'validation_v715/raw_model.cpp').read_text(encoding='utf-8').replace('"raw_model_body.inc"','"'+tag+'_body.inc"')
 if 'RawMergedRows(' in (R/(tag+'_body.inc')).read_text():
  s=s.replace('c.tilingKey!=12','c.tilingKey!=12&&c.tilingKey!=13').replace('case 8:RawModel','case 13:RawModel::RawMergedRows(xp,yp,p);break;case 8:RawModel')
 s=s.replace('NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows)','((t.tile&0x80000000U)?(rows%8?(rows+15U)/16U*16U:rows):NsConfusionTransposeD::SmallGatherAlignedRows(t.run,rows))')
 src=R/(tag+'_raw.cpp');src.write_text(s,encoding='utf-8',newline='\n')
 run('raw',src)
 for n in ['regression','extended','stratified']:run(n,W/(n+'.cpp'))
 for dt,ty in {0:'uint32_t',1:'uint16_t',27:'uint16_t',2:'int8_t',4:'uint8_t',6:'int16_t',7:'uint16_t',3:'int32_t',8:'uint32_t',9:'int64_t',10:'uint64_t'}.items():
  run('dtype'+str(dt),W/'dtype_specialized.cpp',['-DCTD_TEST_DTYPE='+str(dt),'-DDTYPE_X='+ty])
if __name__=='__main__':
 for tag in sys.argv[1:]:
  direct()
  if tag not in ['k8','k9','k10','base']:full()
