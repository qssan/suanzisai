from pathlib import Path
import json,math,statistics,struct,re
R=Path('/workspace/ctd_v714_hw');B=Path('/workspace/ctd_v713_hw/final')
read=lambda p:json.loads(p.read_text())
def data(folder,tag):return read(folder/(tag+'.json'))
def med(folder,tags):
    sets=[data(folder,t) for t in tags]
    assert all(d.keys()==sets[0].keys() for d in sets)
    return {k:statistics.median([v for d in sets for v in d[k]['samples_us']]) for k in sets[0]}
def compare(a,b,raw):
    assert a.keys()==b.keys()
    rows={k:{'baseline_us':a[k],'candidate_us':b[k],'bytes':raw[k]['bytes'],'speedup':a[k]/b[k]} for k in a}
    def subset(limit):
        q=[v for v in rows.values() if limit is None or v['bytes']<=limit]
        if not q:return {'cases':0,'geo':None,'regress_over_10pct':0}
        return {'cases':len(q),'geo':math.exp(statistics.mean(math.log(v['speedup']) for v in q)),
                'regress_over_10pct':sum(v['candidate_us']>1.1*v['baseline_us'] for v in q)}
    return {'all':subset(None),'le32K':subset(32768),'cases':rows,
            'worst':sorted(rows.items(),key=lambda z:z[1]['speedup'])[:8]}
def elf(path):
    b=path.read_bytes();off=struct.unpack_from('<Q',b,40)[0];ent,num,si=struct.unpack_from('<HHH',b,58)
    hs=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(num)]
    h=hs[si];strings=b[h[4]:h[4]+h[5]];names=[strings[h[0]:].split(b'\0',1)[0].decode() for h in hs]
    text=hs[names.index('.text')];h=hs[names.index('.symtab')];st=hs[h[6]];sn=b[st[4]:st[4]+st[5]];rows=[];helpers=[]
    for i in range(h[4],h[4]+h[5],h[9]):
        n,info,other,sec,addr,size=struct.unpack_from('<IBBHQQ',b,i)
        if info&15!=2:continue
        name=sn[n:].split(b'\0',1)[0].decode();m=re.fullmatch(r'ConfusionTransposeD_[0-9a-f]+_(\d+)',name)
        if m:rows.append((addr,m[1],size))
        else:helpers.append({'name':name,'bytes':size,'addr':addr})
    rows.sort();entries={}
    for i,(addr,key,size) in enumerate(rows):
        end=rows[i+1][0] if i+1<len(rows) else text[5]
        entries[key]={'symbol_bytes':size,'span_to_next_entry':end-addr,'post_symbol_gap':end-addr-size}
    return {'text_bytes':text[5],'sum_entry_bytes':sum(v['symbol_bytes'] for v in entries.values()),'entries':entries,'named_helpers':helpers}

out={'board':'Ascend910B2','cann':'9.1.0','original_gemini_patches_available':False,'variants':{}}
descriptors=[('raw',['v714a','v714b'],['a','b']),('word2',['word714a','word714b'],['a','b']),
             ('broad',['word714a','word714b'],['a']),('paired',['pair714a','pair714b'],['a','b'])]
descriptors += [(t,['gem714a','gem714b','gem714c'],['a']) for t in ['r01_key1','r02_key2','r03_flat','r04_row','r05_batch']]
for tag,baseTags,tags in descriptors:
    folder=R/'work'/tag;v={'comparison500':compare(med(B,baseTags),med(folder,tags),data(folder,tags[0])),
        'baseline_rounds':len(baseTags),'candidate_rounds':len(tags),'elf':{}}
    for p in (folder/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d').glob('*.json'):
        dt=read(p)['supportInfo']['inputs'][0]['dtype'];v['elf'][dt]=elf(p.with_suffix('.o'))
    reports={}
    for p in folder.glob('*.json'):
        d=read(p)
        if d and isinstance(d,dict) and isinstance(next(iter(d.values())),dict) and 'bad_bytes' in next(iter(d.values())):
            assert all(x['bad_bytes']==0 and x['input_unchanged'] and x['gm_guards']=='pass' for x in d.values()),(tag,p.name)
            reports[p.stem]={'configurations':len(d),'failures':0}
    v['checks']=reports;v['configuration_executions']=sum(x['configurations'] for x in reports.values())
    if tag=='r01_key1':v['targeted_key1']=compare(med(B,['gem714k1']),med(folder,['key1']),data(folder,'key1'))
    if tag=='r02_key2':v['targeted_key2']=compare(med(B,['gem714k2']),med(folder,['key2']),data(folder,'key2'))
    out['variants'][tag]=v
    print(tag,'GEO',v['comparison500']['all']['geo'],'SMALL',v['comparison500']['le32K']['geo'],'CASES',v['configuration_executions'])
    if tag.startswith('r0'):
        print('ELF',tag,{k:v['elf']['float32']['entries'][k] for k in ['1','2','6']})
        if 'targeted_key1' in v:print('KEY1_TARGET_GEO',v['targeted_key1']['all']['geo'])
        if 'targeted_key2' in v:print('KEY2_512_FP32_B32',v['targeted_key2']['cases']['key2_s0_dt0_b32'])
(R/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
