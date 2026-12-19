"""Recover previously checked source trees in isolated local cases. Does not compile them."""
import day,sweep,zipfile,json,sys
from pathlib import Path
def load(t):
 ref=day.baseline()
 if t=='base':return ref
 with zipfile.ZipFile(day.ROOT/'sources.zip') as z:
  item=json.loads(z.read('manifest.json'))[t]
  for n in item['changed']:
   day.need(n in ref and n.endswith(('.cpp','.h')),'invalid source')
   ref[n]=z.read(t+'/'+n)
  day.need(sweep.fingerprint(ref)==item['tree'],'tree mismatch')
 return ref
def create(t):
 d=load(t)
 here=day.ROOT/'cases'/t/'code'
 if here.exists():day.need(day.source(here,day.baseline())==d,'existing tree differs, keep it under its own name')
 else:
  here.mkdir(exist_ok=False,parents=True)
  for n,b in d.items():
   f=here/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
 print(t,sweep.fingerprint(d)[:16])
if __name__=='__main__':
 sweep.check()
 for t in sys.argv[1:]:
  if t=='matrix':
   for k in range(16):create('base' if not k else f'M{k:04b}')
  else:create(t)
