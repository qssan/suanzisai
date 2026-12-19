import csv,json,statistics as s
from pathlib import Path
w=Path('/workspace/ctd_v78_hw');names=['nhwc_c12_p3_dt1_off0','perm_2x3x4x5x7_dt9_off0','perm_7x20x64_dt0_off0','mat_257x131_dt0_off0','mat_256x256_dt1_off32','mat_512x512_dt0_off0','mat_20x64_dt0_off0','mat_32x32_dt0_off0','public3_u4_0']
keys=['Task Duration(us)','aiv_time(us)','aiv_scalar_time(us)','aiv_scalar_ratio','aiv_vec_time(us)','aiv_vec_ratio','aiv_mte2_time(us)','aiv_mte2_ratio','aiv_mte3_time(us)','aiv_mte3_ratio','aiv_icache_miss_rate']
combined={k:[] for k in names}
for tag in ['route78a','route78b']:
 root=w/'routecompact'/('verify_'+tag);ordered=Path(root/'suite.txt').read_text().splitlines();records=[]
 for p in (root/'profile').rglob('op_summary*.csv'):
  records += [r for r in csv.DictReader(p.open(encoding='utf-8-sig')) if r['Op Name'].lower().replace('_','')=='confusiontransposed']
 assert len(records)==len(ordered)*15
 for i,path in enumerate(ordered):
  k=Path(path).name
  if k in combined:combined[k]+=records[i*15+5:(i+1)*15]
result={k:{field:s.median(float(r[field]) for r in rows) for field in keys} for k,rows in combined.items()}
(w/'disasm78/pipelines.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=1))
