"""Materialize a 2323 work queue and matched, synthetic F controls."""
from pathlib import Path
import csv
from math import prod
from sweep import PROFILES
D=Path(__file__).resolve().parent
def table(n,cols,rows):
 with (D/n).open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(cols);w.writerows(rows)
table('PROFILES.csv',['profile','cores','ub','x','y'],[[i,*t.values()] for i,t in enumerate(PROFILES)])
large=[]
def emit(name,dt,x,order,attr,tf,xb,yb,c):
 a=x if tf else attr
 assert prod(x)==prod(attr) and sorted(order)==list(range(len(a)))
 v=[name,dt,tf,xb,yb,c,196608]
 for dims in (x,order,attr):v.extend([len(dims),*dims])
 large.append(' '.join(map(str,v)))
for label,dt,x,p,attr,tf in [
 ('L11like',0,[8,128,64,64],[0,2,1,3],[8,64,128,64],1),
 ('L12like',0,[1024,2048],[1,0],[2048,1024],1),
 ('L13like',0,[16,512,512],[0,2,1],[16,512,512],1),
 ('L14like',0,[2048,1024],[0,2,1],[8,256,1024],0),
 ('thin3',1,[65537,3],[1,0],[3,65537],1),
 ('byte512',4,[512,512],[1,0],[512,512],1),
 ('i64grid',9,[512,512],[1,0],[512,512],1),
 ('batch7',9,[7,20,64],[0,2,1],[7,64,20],1),
 ('wide64',9,[8,16,64,64],[0,2,1,3],[8,64,16,64],1),
 ('odd2D',0,[257,131],[1,0],[131,257],1),
 ('rect20',0,[7,20,64],[0,2,1],[7,64,20],1),
 ('odd5D',9,[2,3,4,5,7],[4,2,0,3,1],[7,4,2,5,3],1)]:
 for xb,yb,c in [(0,0,40),(0,32,40),(32,511,48),(0,0,48)]:
  suffix=f'_{label}_c{c}_x{xb}_y{yb}'
  emit('P'+suffix,dt,x,p,attr,tf,xb,yb,c)
  emit('F'+suffix,dt,x,list(range(len(p))),attr,tf,xb,yb,c)
assert len(set(x.split()[0] for x in large))==len(large)==96
(D/'large_proxy.txt').write_bytes(('\n'.join(large)+'\n').encode())
rows=[]
def job(tag,group,topic,dep,out):
 rows.append([len(rows)+1,tag,group,topic,dep,out])
for i,t in enumerate(['重新生成模型参数与分层','双语义与步长链独立参考','执行计数及负控','成对连续拷贝与首尾偏移'],1):
 job(f'B{i:02}','baseline',t,'V7.16','data + test')
for t,u in zip('G05A G06D G08D G09B G09C G10D G18D G04A G12A G16A'.split(),
 ['字节尾','批量回退','多通道字节','行种子对齐','行尾递推','宽特征均衡','首读重叠','整数建表','向量种子1','向量种子2']):
 job(t,'replay',u,'B01-B04','patch + direct hit + neighbor')
for t,s in [('T01','G05A G06D G08D'),('T03','G05A G08D G09B'),('T02','G05A G06D G09B')]:
 job(t,'factorial','逐项开关与交叉',s,'8 subsets + conflict record')
for line in (D/'ROOFLINE.md').read_text(encoding='utf8').splitlines() if (D/'ROOFLINE.md').is_file() else []:
 if line.startswith('| H') and line[3:5].isdigit():
  fam,topic,*variants=[s.strip() for s in line.strip('|').split('|')]
  assert len(variants)==4
  for v,t in zip('ABCD',variants):
   job(fam+v,'roofline',topic+' / '+t,'B01-B04','single delta + proof + measurements')
for l in (D/'ALGORITHMS.md').read_text(encoding='utf8').splitlines():
 if l.startswith('- R') and l[3:5].isdigit():job(l[2:6],'explore',l[7:],'B01-B04','prototype + counterexample + integration decision')
for i,pair in enumerate(['H02 H03','H03 H04','H04 H05','H05 H06','H06 H07','H04 H08','H05 H09','H10 H11','H11 H12','H12 H13','H14 H15','H15 H16'],1):
 job(f'X{i:02}','interaction','两族分别选最优合法实现',pair,'00/01/10/11 evidence')
for i,t in enumerate(['空闲核与尾波','异步写后读和事件失配','全 512 偏移与跨页','UB 生命周期与低容量','32 位溢出与极限 DMA','双语义与高维逆置换','冷启动与编译计划','独立复现与最终交接'],1):
 job(f'Q{i:02}','review',t,'shortlist','counterexample + audit')
assert len(set(r[1] for r in rows))==len(rows)
table('TASKS.csv',['order','id','stage','scope','inputs','deliverable'],rows)
print(len(rows),'tasks;',len(large),'proxy/control cases')
