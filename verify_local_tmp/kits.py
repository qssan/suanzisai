from pathlib import Path
import zipfile as z,io
D=Path('verify_local_tmp')
f=z.ZipFile(next(Path('2323').glob('*KIT.zip')))
for p in [*D.glob('wave/*.zip'),*D.glob('g2/*.zip')]:
 b=p.read_bytes()
 if p.parent.name=='wave':
  a=f.read(p.name)
  with z.ZipFile(io.BytesIO(a)) as src,z.ZipFile(p) as dst:print(p.name,[i for i in src.namelist() if src.read(i)!=dst.read(i)])
  b=a
 (D/('3'+p.name.split('_')[1]+(p.name.split('_')[2] if '_W5_' in p.name else '')+'.zip')).write_bytes(b)
