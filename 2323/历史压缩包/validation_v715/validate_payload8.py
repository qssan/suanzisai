from pathlib import Path
import os,subprocess,sys
R=Path(__file__).resolve().parent;W=R/'work';tag=sys.argv[1] if len(sys.argv)>1 else 'mix';s=(R/(tag+'_checked.cpp')).read_text(encoding='utf-8')
marker='                          uint32_t patternSeed, bool requireNonKey5 = false) {'
assert marker in s
s=s.replace(marker,marker+'\n    if(dt!=ge::DT_INT64 && dt!=ge::DT_UINT64)return CaseResult{};',1)
p=R/(tag+'_payload8.cpp');p.write_text(s,encoding='utf-8',newline='\n')
env=dict(os.environ);env['PATH']='C:/msys64/ucrt64/bin;'+env.get('PATH','');env.pop('CTD715_CASES',None)
cmd=['C:/msys64/ucrt64/bin/g++.exe','-O3','-std=c++17','-DCTD_SOFT_MOCK','-DDTYPE_X=uint64_t','-DRAW_BODY_INC="'+tag+'_body.inc"','-I'+tag+'/code','-I.','-Imock_inc','-I..','../'+tag+'_payload8.cpp','-o',tag+'-payload8.exe']
subprocess.run(cmd,cwd=W,env=env,check=True)
with (R/(tag+'-payload8.log')).open('w',encoding='utf-8') as f:subprocess.run([str(W/(tag+'-payload8.exe'))],cwd=W,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
print(tag.upper()+'_PAYLOAD8_ACTUAL_COMPILETIME_PATH_PASS')
