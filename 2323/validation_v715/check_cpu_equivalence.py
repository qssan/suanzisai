from pathlib import Path
import subprocess,os,json,hashlib
R=Path(__file__).resolve().parent;W=R/'work';env=dict(os.environ);env['PATH']='C:/msys64/ucrt64/bin;'+env.get('PATH','')
out={}
for before,after in [('fold','fold_safe'),('mix','mix_safe')]:
 blobs=[]
 for tag in [before,after]:
  cmd=['C:/msys64/ucrt64/bin/g++.exe','-E','-P','-std=c++17','-DCTD_SOFT_MOCK','-I'+tag+'/code','-I.','-Imock_inc','regression.cpp']
  p=subprocess.run(cmd,cwd=W,env=env,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  b=p.stdout.replace((after+'/code').encode(),(before+'/code').encode());blobs.append(b)
 assert blobs[0]==blobs[1],(before,after)
 out[after]={'reference':before,'preprocessed_cpu_path_identical':True,'normalization':'Only candidate include-directory strings in __FILE__ assertions normalized','bytes':len(blobs[0]),'sha256':hashlib.sha256(blobs[0]).hexdigest()}
(R/'cpu-equivalence.json').write_text(json.dumps(out,indent=2)+'\n');print('CPU_EQUIVALENCE_PASS',list(out))
