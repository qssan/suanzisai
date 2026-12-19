"""Empirical V7.16 device medians + supplied nominal bandwidth. No ML or synthetic performance."""
import csv, json, statistics as st, math
from pathlib import Path
D=Path(__file__).resolve().parent
BANDWIDTH=1600.0
def route(r):
 a=r['x_shape'] if r['transpose_first'] else r['shape_attr']
 strides=[math.prod(a[j+1:]) for j in range(len(a))]
 L=1
 for j in reversed(r['perm']):
  if a[j]==1:continue
  if strides[j]!=L:break
  L*=a[j]
 return ('F' if L==math.prod(a) else 'R' if L>1 else 'T'),L
def main():
 rows=json.loads((D/'training500.json').read_bytes())
 with (D/'baseline_500.csv').open(encoding='utf8',newline='') as f: soft={x['name']:x for x in csv.DictReader(f)}
 assert len(rows)==len(soft)==len(set(r['name'] for r in rows))==500
 table=[]
 for r in rows:
  name=r['name'];p=soft[name]
  b=r['total_bytes'];t=r['b3_v716_us'];path,tail=route(r)
  assert b>0 and t>0 and int(p['key'])==r['key'] and int(p['y_bias'])==r['y_bias']
  f=2*b/(1000*BANDWIDTH)
  table.append(dict(name=name,key=r['key'],frt=path,tail_elements=tail,dtype=r['dtype_id'],
    y_bias=r['y_bias'],bytes_in=b,ideal_bytes=2*b,b3_v716_us=t,
    floor_us=round(f,8),eff_GBps=round(2*b/(1000*t),5),util_pct=round(100*f/t,6),
    at60pct_us=round(f/0.6,8),model_limit_pct=round(100*f/max(f,1.2),5),
    mock_write_cores=int(p['write_cores']),mock_write_segments=int(p['write_segments']),
    mock_write_lt32=int(p['write_lt32']),mock_read_amp=round(int(p['read_bytes'])/b,5)))
 with (D/'roofline500.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=table[0].keys(),lineterminator='\n');w.writeheader();w.writerows(table)
 def summarize(g):
  return dict(n=len(g),medians={k:round(st.median(x[k] for x in g),6) for k in
      ('b3_v716_us','floor_us','eff_GBps','util_pct')} if g else {})
 result={k:summarize([r for r in table if pred(r['bytes_in'])]) for k,pred in [
    ('<=32KiB',lambda b:b<=32768),('<128KiB',lambda b:b<131072),('>=128KiB',lambda b:b>=131072),
    ('=128KiB',lambda b:b==131072),('>=1MiB',lambda b:b>=1048576),('4MiB',lambda b:b==4194304)]}
 print(result)
 for k in ['frt','key']:
  result[k]={str(v):summarize([r for r in table if r[k]==v]) for v in sorted({r[k] for r in table})}
 (D/'strata.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
if __name__=='__main__':main()
