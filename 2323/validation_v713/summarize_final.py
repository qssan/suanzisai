from pathlib import Path
import ast, hashlib, json, math, statistics, struct

ROOT = Path('/workspace/ctd_v713_hw')
FINAL = ROOT / 'final'
BASE = Path('/workspace/ctd_v712_hw/selected')
V79 = Path('/workspace/ctd_v78_hw/v79final')
read = lambda p: json.loads(p.read_text())

def load(root, tag):
    return read(root / (tag + '.json'))

def med2(root, a, b):
    x,y = load(root,a),load(root,b)
    assert x.keys() == y.keys()
    return {k: statistics.median(x[k]['samples_us'] + y[k]['samples_us']) for k in x}

def compare(a, b):
    assert a.keys() == b.keys()
    rows = {k:{'baseline_us':a[k], 'final_us':b[k], 'speedup':a[k]/b[k]} for k in a}
    ratios = [v['speedup'] for v in rows.values()]
    return {'count':len(rows), 'geomean_speedup':math.exp(statistics.mean(map(math.log,ratios))),
            'faster':sum(v>1 for v in ratios), 'slower':sum(v<1 for v in ratios),
            'over_10pct_regression':sum(v<1/1.1 for v in ratios),
            'worst':sorted(rows.items(),key=lambda z:z[1]['speedup'])[:12], 'cases':rows}

tags=['all11','cold_a','cold_b','cold_c','a','b','holdout','strat','cube','stress','bias','edges','narrow','bytes','batch']
checks={}
for tag in tags:
    data=load(FINAL,tag)
    failed={k:v for k,v in data.items() if v.get('bad_bytes')!=0 or v.get('input_unchanged') is not True or v.get('gm_guards')!='pass'}
    assert not failed,(tag,failed)
    checks[tag]={'cases':len(data),'failures':len(failed)}

new=med2(FINAL,'a','b'); old=med2(BASE,'final713a','final713b'); v79=med2(V79,'final713a','final713b')
summary={'board':'Ascend910B2','cann':'9.1.0','physical_910B3':False,
    'checks':checks,'total_configuration_executions':sum(v['cases'] for v in checks.values()),
    'all11_changed_input_repeats_per_configuration':5,
    'comparison500_vs_v712':compare(old,new),'comparison500_vs_v79':compare(v79,new)}
summary['holdout400_vs_v712']=compare({k:v['median_us'] for k,v in load(BASE,'final713hold').items()},
                                        {k:v['median_us'] for k,v in load(FINAL,'holdout').items()})
summary['cold128']={}
for name in load(FINAL,'cold_a'):
    item={}
    for version,folder,ctags in [('v712',BASE,['final713ca','final713cb','final713cc']),('v713',FINAL,['cold_a','cold_b','cold_c'])]:
        samples=[load(folder,t)[name]['samples_us'] for t in ctags]
        assert all(len(x)==128 for x in samples)
        item[version]={'first_us_by_round':[x[0] for x in samples],
            'prefix40_mean_us':statistics.mean(v for x in samples for v in x[:40]),
            'tail50_median_us':statistics.median(v for x in samples for v in x[-50:])}
    summary['cold128'][name]=item

# The static helper is intentionally internal; record its body as well as entry sizes.
ns={'struct':struct,'hashlib':hashlib}
for node in ast.parse(Path('/workspace/ctd_v78_hw/disasm78/compare_all.py').read_text()).body:
    if isinstance(node,ast.FunctionDef):
        exec(compile(ast.Module(body=[node],type_ignores=[]),'elf','exec'),ns)
elf={}
layouts={}
for version,folder in [('v712',BASE),('v713',FINAL)]:
    entries={}
    version_layout={}
    for p in (folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.o'):
        dt=str(read(p.with_suffix('.json'))['supportInfo']['inputs'][0]['dtype'])
        entries[dt]=ns['functions'](p)
        data=p.read_bytes();off=struct.unpack_from('<Q',data,40)[0]
        ent,num,si=struct.unpack_from('<HHH',data,58)
        headers=[struct.unpack_from('<IIQQQQIIQQ',data,off+i*ent) for i in range(num)]
        h=headers[si];strings=data[h[4]:h[4]+h[5]]
        names=[strings[h[0]:].split(b'\0',1)[0].decode() for h in headers]
        text=headers[names.index('.text')];sym=headers[names.index('.symtab')];st=headers[sym[6]]
        strings=data[st[4]:st[4]+st[5]];symbols=[]
        for at in range(sym[4],sym[4]+sym[5],sym[9]):
            n,info,other,sec,addr,size=struct.unpack_from('<IBBHQQ',data,at)
            if info&15==2:
                name=strings[n:].split(b'\0',1)[0].decode();symbols.append((addr,name.rsplit('_',1)[1],size))
        symbols.sort()
        version_layout[dt]={'total_text_bytes':text[5],'entries':{}}
        for i,(addr,key,size) in enumerate(symbols):
            stop=symbols[i+1][0] if i+1<len(symbols) else text[5]
            version_layout[dt]['entries'][key]={'symbol_bytes':size,'until_next_entry_bytes':stop-addr,
                'post_symbol_gap_bytes':stop-addr-size}
    assert len(entries)==11
    elf[version]=entries
    layouts[version]=version_layout
(ROOT/'final-elf.json').write_text(json.dumps(elf,indent=2)+'\n')
(ROOT/'final-elf-layout.json').write_text(json.dumps(layouts,indent=2)+'\n')

baseline=read(ROOT/'final-source-manifest.json')
actual={k:hashlib.sha256((FINAL/'code'/k).read_bytes()).hexdigest() for k in baseline}
assert baseline==actual
summary['source_manifest']=actual
summary['source_manifest_sha256']=hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest()
(ROOT/'final-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for key in ['comparison500_vs_v712','comparison500_vs_v79','holdout400_vs_v712']:
    v=summary[key];print(key,v['count'],v['geomean_speedup'],'regress>10%',v['over_10pct_regression'])
print('FINAL_CONFIGURATIONS',summary['total_configuration_executions'])
for k,v in summary['cold128'].items():
    if k in ['public1_b0','small32_b0','grid512_b0','raw32_b0','raw32_b32','batch7_b32']:
        print('COLD',k,v)
print('FP32_ENTRIES',{k:v['bytes'] for k,v in elf['v713']['float32'].items()})
print('WORST',summary['comparison500_vs_v712']['worst'][:4])
