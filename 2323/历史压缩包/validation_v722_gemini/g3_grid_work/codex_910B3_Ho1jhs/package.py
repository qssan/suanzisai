from zipfile import ZipFile
from pathlib import Path
from hashlib import sha256
root=Path('../../..')
out=root/'ConfusionTransposeD_2323_V717_CODEX_G3.zip'
with ZipFile(next(root.glob('*V716_H2*zip'))) as base:
 files=base.namelist()
 assert len(files)==len(set(files))==38
 payload={f:Path(f).read_bytes() for f in files}
 assert all(b'\r' not in b and b.endswith(b'\n') for b in payload.values())
 assert [f for f in files if base.read(f)!=payload[f]]==['code/op_host/confusion_transpose_d_tiling.cpp','code/op_kernel/confusion_transpose_d.cpp']
 with ZipFile(out,'x') as z:
  for i in base.infolist():z.writestr(i,payload[i.filename],compresslevel=9)
with ZipFile(out) as z:
 assert z.testzip() is None and z.namelist()==files and all(z.read(f)==payload[f] for f in files)
print(out.stat().st_size,sha256(out.read_bytes()).hexdigest())
