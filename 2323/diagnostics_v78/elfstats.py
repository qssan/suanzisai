import subprocess,re,json,hashlib,struct
from pathlib import Path
w=Path('/workspace/ctd_v78_hw');obj='/usr/local/Ascend/cann/aarch64-linux/bin/llvm-objdump';result={}
for tag,folder in [('v6A','v6A'),('v76','v76'),('v77','v77'),('v78','routecompact')]:
 root=w/folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b';meta=next(p for p in root.rglob('*.json') if json.loads(p.read_text()).get('supportInfo',{}).get('inputs',[{}])[0].get('dtype')=='float32');p=meta.with_suffix('.o');b=p.read_bytes()
 off=struct.unpack_from('<Q',b,40)[0];ent,num,stridx=struct.unpack_from('<HHH',b,58);headers=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(num)];h=headers[stridx];strings=b[h[4]:h[4]+h[5]];sec={strings[h[0]:].split(b'\0',1)[0].decode():b[h[4]:h[4]+h[5]] for h in headers};text=sec['.text'];symbols=subprocess.check_output([obj,'-t',str(p)],text=True)
 rows=[]
 for line in symbols.splitlines():
  m=re.match(r'([0-9a-f]+)\s+g\s+F\s+\.text\s+([0-9a-f]+)\s+(.*)',line)
  if m:
   at,size=int(m[1],16),int(m[2],16);rows.append({'key':int(m[3].rsplit('_',1)[1]),'start':at,'bytes':size,'sha256':hashlib.sha256(text[at:at+size]).hexdigest()})
 result[tag]={'object':str(p),'functions':rows,'stack_record_hex':sec['.ascend.stack.size.record'].hex()}
 (w/f'disasm78/{tag}-symbols.txt').write_text(symbols)
(w/'disasm78/elfstats.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=1))
