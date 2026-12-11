from pathlib import Path
import json,statistics,math,ast,struct,hashlib
r=Path('/workspace/ctd_v713_hw');base=Path('/workspace/ctd_v712_hw/selected');new=r/'dtype'
read=lambda p:json.loads(p.read_text())
def med(a,b):return {k:statistics.median(a[k]['samples_us']+b[k]['samples_us']) for k in a}
a=med(read(base/'dtype713a.json'),read(base/'dtype713b.json'));b=med(read(new/'a.json'),read(new/'b.json'))
g=math.exp(statistics.mean(math.log(a[k]/b[k]) for k in a));print('DTYPE500_GEO',g)
cold={}
for n in ['public1_b0','small32_b0','grid512_b0','batch7_b32']:
 vals=[]
 for folder,tags in [(base,['dtype713ca','dtype713cb']),(new,['a_cold','b_cold'])]:
  x=[read(folder/(t+'.json'))[n]['samples_us'] for t in tags];vals.append({'prefix40mean':statistics.mean(x[0][:40]+x[1][:40]),'tail50median':statistics.median(x[0][-50:]+x[1][-50:])})
 cold[n]=vals;print('COLD',n,vals)
ns={'struct':struct,'hashlib':hashlib}
for node in ast.parse(Path('/workspace/ctd_v78_hw/disasm78/compare_all.py').read_text()).body:
 if isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'elf','exec'),ns)
def objects(v):
 out={}
 for p in (v/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.o'):
  dt=str(read(p.with_suffix('.json'))['supportInfo']['inputs'][0]['dtype']);out[dt]=ns['functions'](p)
 return out
e={'old':objects(base),'new':objects(new)}
(r/'dtype-elf.json').write_text(json.dumps(e,indent=2))
print('FP32_TEXT', {k:v['bytes'] for k,v in e['new']['float32'].items()})
s={'geomean_vs_v712':g,'cases':{k:{'v712':a[k],'dtype':b[k]} for k in a},'cold':cold};(r/'dtype-summary.json').write_text(json.dumps(s,indent=2))
