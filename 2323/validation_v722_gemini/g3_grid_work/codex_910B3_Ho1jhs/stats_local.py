import json,statistics as s,sys
from pathlib import Path
for f in sys.argv[1:]:
 a=json.loads(Path(f).read_text())
 for tag,x in a.items():
  ts=x.pop('columns')
  for i,t in enumerate(ts[1:],1):
   print(tag,t)
   for k in ('main','o0','o32','bench','mat_','other'):
    vals=[v[0]/v[i] for n,v in x.items() if (n.startswith('bench_') if k=='bench' else not n.startswith('bench_') and (k=='main' or k=='o0' and n.endswith('_off0') or k=='o32' and n.endswith('_off32') or k=='mat_' and n.startswith('mat_') or k=='other' and not n.startswith('mat_')))]
    if vals:print(k,len(vals),round(s.geometric_mean(vals),6))
