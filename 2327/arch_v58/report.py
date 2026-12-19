from build import *
import csv,collections
rows=list(csv.DictReader(open('metrics.csv')))
out=['# 2327 v58 成品 CPU 对照','', '每格依次为 v47.0 / v58_01 / v58_02。workers 为 Host 核数，workspace 为算子字节，sync 是单核最大次数，UB 是单核峰值或裸地址上界。其余按所有核合计。vec 为模拟器计数的向量调用，未含单列的 Sort32 和部分硬件原语。getset 只计 LocalTensor 访问，裸指针与局部数组访问另有成本。','']
fields='workers workspace syncMax pipe init vec getset dma bar peakUB'.split()
out+=['|样本|'+'|'.join(fields)+'|','|---|'+'---:|'*len(fields)]
for i in range(0,len(rows),3):
 q=rows[i:i+3]
 assert [x['version'] for x in q]==list('012')
 out.append('|'+q[0]['name']+'|'+'|'.join('/'.join(x[k] for x in q) for k in fields)+'|')
out+=['','## 归档与源码','']
for v in ['PB','A','B']:
 f=pb if v=='PB' else path(v)
 d=read(f)
 out.append(f'- {f.name} · {f.stat().st_size} B · {hashlib.sha256(f.read_bytes()).hexdigest()} · 设备头文件 {len(d[H].splitlines())} 行，{len(d[H])} B，入口 {len(d[K].splitlines())} 行，Host {len(d[T].splitlines())} 行')
 if v!='PB':
  assert d==build(v)
  assert all((D/v/n).read_bytes()==b for n,b in d.items())
  assert len(d)==38 and not any(b'\r' in x for x in d.values())
  assert all(n.startswith('code/') and not n.endswith(('.orig','.rej')) for n in d)
  print(v,'matched ZIP and extracted tree',len(d),'CRC PASS')
out+=['','## 复跑','', '在 arch_v58 下运行。build.py 不加发布参数会比对现有包。run.py 重建模拟器并编译成品内核，需 MSYS2 g++。','', '```powershell','python -X utf8 build.py','python -X utf8 run.py','python -X utf8 ub.py','python -X utf8 report.py','```','',Path('results.txt').read_text().strip(),'', '用例对应 cases.inc。T1–T5 以及 B1–B3 采用每行两个标签，其他样本按历史名称指定密度。测试另含乱序、重复、越界、负标签截断、非有限值和早退。CPU 模型采用同步 DMA、线程屏障及软件排序，不能代替 CANN 编译、硬件时序、栈溢出检查和实机精度。']
out.append(str(collections.Counter(l.split()[1] for l in Path('diff.log').read_text().splitlines() if l.startswith('ULP '))))
(D/'RESULTS.md').write_bytes(('\n'.join(out)+'\n').encode())
print('\n'.join(out[18:23]))
