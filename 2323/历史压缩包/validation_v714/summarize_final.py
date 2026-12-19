from pathlib import Path
import json,math,statistics,struct,re,ast,hashlib
R=Path('/workspace/ctd_v714_hw');C=R/'work/final';B=Path('/workspace/ctd_v713_hw/final')
read=lambda p:json.loads(p.read_text())
def med(folder,tags):
 ds=[read(folder/(t+'.json')) for t in tags]
 assert all(d.keys()==ds[0].keys() for d in ds)
 return {k:statistics.median([s for d in ds for s in d[k]['samples_us']]) for k in ds[0]}
def compare(a,b,raw):
 assert a.keys()==b.keys()
 rows={k:{'baseline_us':a[k],'candidate_us':b[k],'bytes':raw[k]['bytes'],'speedup':a[k]/b[k]} for k in a}
 def subset(items):
  return {'cases':len(items),'geomean_speedup':math.exp(statistics.mean(math.log(v['speedup']) for v in items)),
          'faster':sum(v['speedup']>1 for v in items),'slower':sum(v['speedup']<1 for v in items),
          'equal':sum(v['speedup']==1 for v in items),'regress_over_10pct':sum(v['speedup']<1/1.1 for v in items)}
 return {'all':subset(list(rows.values())),'le32K':subset([v for v in rows.values() if v['bytes']<=32768]) if any(v['bytes']<=32768 for v in rows.values()) else None,
         'worst':sorted(rows.items(),key=lambda z:z[1]['speedup'])[:10],'cases':rows}
assert (R/'final-build.exit').read_text().strip()=='0'
assert (R/'final-run.exit').read_text().strip()=='0'
m=read(R/'final-source-manifest.json')
assert len(m)==38 and all(hashlib.sha256((C/'code'/n).read_bytes()).hexdigest()==h for n,h in m.items())
checks={}
for p in C.glob('*.json'):
 d=read(p)
 if not d or not isinstance(d,dict) or not isinstance(next(iter(d.values())),dict) or 'bad_bytes' not in next(iter(d.values())):continue
 assert all(x['bad_bytes']==0 and x['input_unchanged'] and x['gm_guards']=='pass' for x in d.values()),p.name
 checks[p.stem]={'configurations':len(d),'failures':0}
out={'board':'Ascend910B2','cann':'9.1.0','native_build':'PASS','source_manifest':m,
     'source_manifest_sha256':hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
     'checks':checks,'total_configuration_executions':sum(v['configurations'] for v in checks.values()),
     'comparison500_vs_v713':compare(med(B,['final714a','final714b']),med(C,['a','b']),read(C/'a.json')),
     'batch675_vs_v713':compare(med(B,['final714batcha','final714batchb']),med(C,['batcha','batchb']),read(C/'batcha.json')),
     'holdout400_vs_v713':compare(med(B,['gem714hold']),med(C,['holdout']),read(C/'holdout.json')),
     'timing':'500/batch: interleaved 2 rounds, 15 launches per round, discard first5, median20; holdout median10; startup40/tail50 are ordered windows, not flushed I-cache',
     'original_gemini_patches_available':False,'pmu':'Not obtained; no I-cache or register-stall causal claim'}
cold={};a=read(B/'final714cold.json');b=read(C/'cold.json')
a.update(read(B/'final714coldlarge.json'));b.update(read(C/'coldlarge.json'))
assert a.keys()==b.keys()
for k in a:
 assert len(a[k]['samples_us'])==128 and len(b[k]['samples_us'])==128
 cold[k]={'bytes':b[k]['bytes'],'baseline_first40_mean_us':statistics.mean(a[k]['samples_us'][:40]),
          'candidate_first40_mean_us':statistics.mean(b[k]['samples_us'][:40]),
          'baseline_last50_median_us':statistics.median(a[k]['samples_us'][-50:]),
          'candidate_last50_median_us':statistics.median(b[k]['samples_us'][-50:])}
out['startup_and_steady']=cold
ns={'struct':struct,'re':re}
for node in ast.parse((R/'analyze714.py').read_text()).body:
 if isinstance(node,ast.FunctionDef) and node.name=='elf':exec(compile(ast.Module(body=[node],type_ignores=[]),'elf','exec'),ns)
elf={}
for p in (C/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.json'):
 dt=read(p)['supportInfo']['inputs'][0]['dtype'];elf[dt]=ns['elf'](p.with_suffix('.o'))
assert len(elf)==11
out['elf']=elf
(R/'hardware-summary.json').write_text(json.dumps(out,indent=2)+'\n')
print('FINAL_NATIVE_CONFIGS',out['total_configuration_executions'],checks)
print('500',out['comparison500_vs_v713']['all'],'SMALL',out['comparison500_vs_v713']['le32K'])
print('HOLD',out['holdout400_vs_v713']['all'],'BATCH',out['batch675_vs_v713']['all'])
print('ELF', {dt:{k:elf[dt]['entries'][k]['symbol_bytes'] for k in ['1','3','4','5','8','9','11','12']} for dt in ['float32','float16','int8']})
