from pathlib import Path
import subprocess,os
R=Path(__file__).resolve().parent;W=R/'work';env=dict(os.environ);env['PATH']='C:/msys64/ucrt64/bin;'+env.get('PATH','')
subprocess.run(['C:/msys64/ucrt64/bin/g++.exe','-O3','-std=c++17','-DCTD_SOFT_MOCK','-Ifold/code','-I.','-Imock_inc','../audit_seed_range.cpp','-o','audit-seed.exe'],cwd=W,env=env,check=True)
with (R/'seed-range-audit.log').open('w') as f:subprocess.run([str(W/'audit-seed.exe')],cwd=W,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
print((R/'seed-range-audit.log').read_text())
