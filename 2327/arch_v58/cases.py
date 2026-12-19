from old import *
import re
cases=[]
for key in json.loads(next((D.parent/'wave5_v54_v55_pending').glob('SUMMARY*json')).read_text(encoding='utf8'))['median_us']['v54_00_BASE_V51_1']:
 if key[0]=='E':continue
 name,shape,dt,end=key.split('_')
 n,c=shape.split('x')
 red={'none':0,'mean':1,'sum':2}.get(end,1)
 den=int(end[1:]) if end.startswith('t') else 2
 ty={'f32':'float','f16':'half','bf16':'uint16_t'}[dt]
 cases.append(f'test<{ty}>("{name}",{n},{c},{red},1,{den},true);')
(D/'cases.inc').write_text('\n'.join(cases))
