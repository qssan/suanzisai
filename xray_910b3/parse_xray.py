import csv, json, re, statistics, argparse, math
from pathlib import Path
from collections import defaultdict, Counter

def norm(s):return re.sub('[^a-z0-9]','',s.lower().replace('μ','u').replace('µ','u'))
def num(s):
    try:
        x=float(str(s).strip().strip('%').replace(',',''))
        if math.isfinite(x):return x
    except ValueError:pass
def field(r,*keys):
    for k,v in r.items():
        if k and norm(k) in keys and v and v.strip() not in ('N/A','--'):return v.strip()
    return ''
def metric(r,keys,kind):
    normed=[(norm(k),k,v) for k,v in r.items() if k and v is not None]
    for base in keys:
        for a,k,v in normed:
            if not a.startswith(base):continue
            u=a[len(base):]
            x=num(v)
            if x is None:continue
            if kind=='time':
                if u not in ('','us','ns','ms','s'):continue
                return x*{'ns':.001,'ms':1000,'s':1e6}.get(u,1)
            if kind=='ratio':return x/100 if '%' in k+str(v) or x>1 or 'percent' in u else x
            if kind=='bw':return x*{'mbs':.001,'kbs':.000001,'bs':1e-9,'tbs':1000}.get(u,1)
            return x
def readcsv(p,op):
    text=p.read_bytes()
    try:s=text.decode('utf-8-sig')
    except UnicodeDecodeError:s=text.decode('gb18030','replace')
    lines=s.splitlines()
    pos=next((i for i,l in enumerate(lines) if 'taskduration' in norm(l) or 'opname' in norm(l)),0)
    if not lines:return
    delimiter=max(',;\t',key=lines[pos].count)
    wanted={'2323':'confusiontransposed','2326':'layernormv3','2327':'multilabelmarginloss'}[op]
    for r in csv.DictReader(lines[pos:],delimiter=delimiter):
        opn=field(r,'opname','operatorname','optype','operatortype')
        kn=field(r,'kernelname','kernelsymbol','taskname','functionname')
        names=norm(opn+kn+field(r,'optype','operatortype'))
        if wanted not in names or re.search('memcpy|memset|initializ|datacopy|copykernel|initkernel',names):continue
        if re.search(r'memcpy|memset|init|copy',field(r,'tasktype')+' '+kn,re.I):continue
        us=metric(r,['taskduration','kernelduration','duration'],'time')
        if not us or us<=0:continue
        d=dict(us=us,kernel=kn or opn,block=num(field(r,'blockdim','blocknum','blockdimension','blockdims','blockdimnum')),
               key=field(r,'tilingkey','tilingid','schmode'),icache=metric(r,['aivicachemissrate','icachemissrate','aivicachemissratio'],'ratio'))
        for pipe in ('scalar','vec','mte2','mte3','sync'):
            names=[pipe]+(['vector'] if pipe=='vec' else [])
            prefixes=[a+b for a in ('aiv','') for b in names]
            t=metric(r,[x+'time' for x in prefixes],'time')
            v=metric(r,[x+'ratio' for x in prefixes],'ratio')
            d[pipe+'_us']=t
            d[pipe]=v if v is not None else t/us if t is not None else None
        for side in ('read','write'):
            d['ub_'+side+'_GBs']=metric(r,[x+'ub'+side+y for x in ('aiv','') for y in ('bw','bandwidth')],'bw')
        yield d
def profile(path,op):
    groups=defaultdict(list)
    for p in sorted(path.rglob('*.csv')):
        if not norm(p.name).startswith('opsummary'):continue
        for d in readcsv(p,op):groups[(d['kernel'],d['key'])].append(d)
    res=[]
    for (symbol,key),rows in groups.items():
        valid=rows[-15:]
        row=dict(kernel=symbol,key=key,samples=len(valid),raw_samples=len(rows))
        for k in valid[0]:
            vs=[d[k] for d in valid if isinstance(d[k],(int,float))]
            if vs:row[k]=statistics.median(vs)
        res.append(row)
    return sorted(res,key=lambda x:(x['samples'],x['us']),reverse=True)
def label(r,floor=None):
    if not r:return 'NO-PROFILE'
    if floor and r['us']<=1.15*floor:return 'LAUNCH-FLOOR'
    pipes=['scalar','vec','mte2','mte3','sync']
    p=max(pipes,key=lambda v:r.get(v,-1))
    return p.upper()+'-BOUND' if r.get(p,0)>=.3 else 'UNRESOLVED'
def log(p):
    if not p.exists():return {}
    for l in reversed(p.read_text(errors='replace').splitlines()):
        if 'XRAY tag=' in l:
            return {k:num(v) if num(v)!=None else v for k,v in re.findall(r'(\w+)=([^\s]+)',l)}
    return {}
def fmt(v):
    if v is None or v=='':return '—'
    if isinstance(v,float):return '%.5g'%v
    return str(v).replace('|','/').replace('\n',' ')
def line(seq):return '| '+' | '.join(map(fmt,seq))+' |'
def table(s):return [line(s.split()),line(['---']*len(s.split()))]
def report(root,out):
    out.mkdir(exist_ok=True,parents=True)
    data=dict(run=root.name,errors={},cases=[],elf={})
    floors={}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name[:4] not in ('2323','2326','2327'):continue
        for p in d.glob('*.error'):data['errors'][str(p.relative_to(root))]=p.read_text(errors='replace')
        elf=d/'elf_audit.json'
        if elf.exists():data['elf'][d.name]=json.loads(elf.read_text())
        for p in sorted(d.glob('*/status.json')):
            b=p.parent
            status=json.loads(p.read_text())
            rec=dict(variant=d.name,tag=b.name,bucket=status['bucket'],status=status,bench=log(b/'bench.log'),official=log(b/'official.log'))
            for metric in ('PipeUtilization','MemoryUB'):
                rec[metric]=profile(b/metric,d.name[:4]) if not status.get(metric) else []
            m=rec['PipeUtilization']
            primary=m[0].copy() if m else {}
            for r in rec['MemoryUB']:
                if not m or (primary['kernel'],primary['key'])==(r['kernel'],r['key']):
                    for k,v in r.items():primary.setdefault(k,v)
                    break
            if primary and rec['bench'].get('roof_us'):primary['gap']=primary['us']/rec['bench']['roof_us']
            rec['median']=primary
            if d.name.endswith('probe') and primary and not status['bench']:floors[b.name]=primary['us']
            for tool in ['racecheck','memcheck']:
                if tool in status:
                    txt='\n'.join(x.read_text(errors='ignore') for x in b.glob(tool+'*') if x.is_file())
                    status[tool+'_result']='CHECK' if status[tool] or re.search(r'\b[1-9]\d* errors?|\[error\]|data race|invalid read|invalid write',txt,re.I) else '0 errors' if re.search(r'\b0 errors?',txt,re.I) else 'review log'
            data['cases'].append(rec)
    lines=['# 910B3 阶段 1 · 三题硬件体检','',root.name,'',
          '时间单位 µs。设备列取同 kernel 和 key 最后最多 15 次的中位数，多个符号按样本数、时长选择主项，全部分组见 JSON。Host 包含准备、发射与同步。官方列仅列成功的同输入调用。探针只做 DMA 与标量置零。未观测填 —。','',
          '流水线为比例，可重叠。最大占比 ≥30% 才标主瓶颈，SYNC 需要显式计数。与同形状探针相差 ≤15% 或更快时标发射下限附近。Gap 用设备时间除以读写总量对应的带宽时间，默认用 16 MiB D2D 实测读写率，可设置 HBM_GBPS。','']
    lines+=['- '+k+' '+v for k,v in data['errors'].items()]
    groups=defaultdict(list)
    details=table('版本 用例 桶 校验 设备 host 官方 D2D sync 64B发射代理 roof Gap block key scalar vec mte2 mte3 I$miss UB读GB/s UB写GB/s 推断 kernel 状态')
    for x in data['cases']:
        v,t,r,s,h=x['variant'],x['tag'],x['median'],x['status'],x['bench']
        x['diagnosis']='DMA-PROBE' if v.endswith('probe') else label(r,floors.get(t) if v.startswith('2327') else None)
        good=not s['bench'] and h.get('verify')=='PASS'
        if good and r:groups[(v,x['bucket'])].append(r['us'])
        issues=[k+'='+str(val) for k,val in s.items() if k!='bucket' and val]
        for k in ('PipeUtilization','MemoryUB'):
            if k in s and not x[k]:issues.append(k+'无匹配')
        details.append(line([v,t,x['bucket'],('DMA' if v.endswith('probe') else 'PASS') if good else 'FAIL',r.get('us'),h.get('host_us'),
              x['official'].get('host_us') if s.get('official')==0 else None]+[h.get(k) for k in ['d2d_us','sync_us','launch_proxy_us','roof_us']]+[r.get(k) for k in ['gap','block','key','scalar','vec','mte2','mte3','icache','ub_read_GBs','ub_write_GBs']]+[x['diagnosis'],r.get('kernel'),','.join(issues)]))
    lines+=['','## 分桶结果','仅统计校验通过且有硬件时间的用例，各桶单列。']+table('版本 桶 例数 设备中位数')
    for (v,g),vs in sorted(groups.items()):lines.append(line([v,g,len(vs),statistics.median(vs)]))
    lines+=['','## 逐例观测','']+details+['','## ELF 与显式栈分配','栈列为反汇编可见分配量之和。分支可能重复计入，不能证明 GM 溢出。无符号大小时列地址跨度估算。完整文件与符号见 JSON。']
    for v,files in data['elf'].items():
        lines+=['','### '+v,'扫描 %d 个文件，%d 个无反汇编。'%(len(files),sum(not p['functions'] for p in files))]
        lines+=table('文件 符号 key线索 text_B span_B 指令 栈_B 栈访问 set wait barrier sync ffts atomic')
        for item in files:
            for r in item['functions']:
                if not re.search('confusion|layer_?norm|multilabel|packedhist|smalltiny|tilingkey|kernel',r['symbol'],re.I) and not r['key_hint'] and not r['frame_bytes']:continue
                lines.append(line([item['file']]+[r.get(k) for k in 'symbol key_hint text_bytes span_bytes instructions frame_bytes stack_rw set_flag wait_flag pipe_barrier sync_all ffts atomic'.split()]))
    for d in set([root,out]):
        (d/'XRAY_REPORT_910B3.md').write_bytes(('\n'.join(lines)+'\n').encode())
        (d/'XRAY_SUMMARY_910B3.json').write_bytes(json.dumps(data,ensure_ascii=False,indent=1).encode())
    print(out,'cases',len(data['cases']),'profiled',sum(bool(x['median']) for x in data['cases']),'errors',len(data['errors']))
    return data
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    report(a.root,a.out or a.root)
