import struct,hashlib,json
from pathlib import Path
w=Path('/workspace/ctd_v78_hw');roots={k:w/v/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d' for k,v in [('v76','v76'),('v78','routecompact')]}
def functions(p):
 b=p.read_bytes();off=struct.unpack_from('<Q',b,40)[0];ent,num,si=struct.unpack_from('<HHH',b,58);hs=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(num)];h=hs[si];strings=b[h[4]:h[4]+h[5]];names=[strings[h[0]:].split(b'\0',1)[0].decode() for h in hs];h=hs[names.index('.symtab')];st=hs[h[6]];sn=b[st[4]:st[4]+st[5]];out={}
 for i in range(h[4],h[4]+h[5],h[9]):
  n,info,other,sec,addr,size=struct.unpack_from('<IBBHQQ',b,i)
  if info&15!=2:continue
  name=sn[n:].split(b'\0',1)[0].decode();src=hs[sec];out[name.rsplit('_',1)[1]]={'bytes':size,'sha256':hashlib.sha256(b[src[4]+addr:src[4]+addr+size]).hexdigest()}
 return out
rows={}
for p in roots['v78'].glob('*.o'):
 a,b=functions(roots['v76']/p.name),functions(p);rows[p.stem]={'dtype':json.loads(p.with_suffix('.json').read_text())['supportInfo']['inputs'][0]['dtype'],'identical_keys':[k for k in a if a[k]==b[k]]}
(w/'disasm78/all-dtype-comparison.json').write_text(json.dumps(rows,indent=2));print('ALL_DTYPE_BINARY_CHECK',len(rows),[(v['dtype'],v['identical_keys']) for v in rows.values()])
