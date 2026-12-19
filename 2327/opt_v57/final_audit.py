import zipfile,glob,hashlib,subprocess,sys,tempfile,re
from pathlib import Path
for v in ['V767','V768','V62A','V62B','V62C','v57_01','v57_02']:
 p=next(Path('.').glob('23*/历史压缩包/*_'+v+'_*CLEAN38.zip'))
 with zipfile.ZipFile(p) as z,tempfile.TemporaryDirectory() as td:
  assert not z.testzip() and len(z.namelist())==len(set(z.namelist()))==38
  for n in z.namelist():
   assert n.startswith('code/') and not n.endswith(('/','.orig','.rej')) and b'\r' not in z.read(n)
   if v.startswith('v57'):assert (Path('2327/opt_v57')/('A' if v.endswith('1') else 'B')/n).read_bytes()==z.read(n)
  assert sum(z.read(n).count(b'REGISTER_TILING_DEFAULT(') for n in z.namelist())==1
  z.extractall(td)
  subprocess.run([sys.executable,'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',Path(td)/'code'],check=True,stdout=subprocess.PIPE)
  print(p.as_posix(),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),'PASS')

