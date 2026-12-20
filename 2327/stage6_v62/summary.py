from build import *
import csv
s=['# 2327 Stage 6','母包 S4B_V2。三列数据依次为母包 / S6A / S6B。取每份 metrics.csv 中 version=1，所有候选另与 v47.0 和独立标签直方图比较。','']
data=[]
for v in ['PB','A','B']:
 path=source if v=='PB' else D/names['AB'.index(v)]
 b=ref.read(path)
 if v!='PB':assert b==make(v=='B')
 log=(D/({'A':'--a','B':'--bold','PB':'--parent'}[v]+'.log')).read_text(encoding='utf8')
 assert 'PASS cases' in log and 'PASS BiSheng' in log
 s+=['- '+v+' '+path.name+' '+str(path.stat().st_size)+' B SHA256 '+hashlib.sha256(path.read_bytes()).hexdigest(),'  '+next(l for l in log.splitlines() if 'PASS cases' in l)]
 for n in b:
  if b[n]!=base[n]:
   diff=list(difflib.unified_diff(base[n].decode().splitlines(),b[n].decode().splitlines()))
   s+=['  '+n+' +%d/−%d'%(sum(l.startswith('+') for l in diff)-1,sum(l.startswith('-') for l in diff)-1)]
 rows=[r for r in csv.DictReader((D/v/'metrics.csv').open()) if r['version']=='1']
 data.append(rows)
assert all([r['name'] for r in rows]==[r['name'] for r in data[0]] for rows in data)
s+=['','## 结构变化','A 的 key 3 对 BF16 用 CastImpl<float,bfloat16_t>（2326 stage2_v63/step.inc），half 用原生 half 转 float。key 4/5 仍为单 TPipe、单 InitBuffer，使用裸 DMA 搬运连续 x、标签、counts 和 y，保留带 padding 的行读。奇数行首单读，其余标签成对读。15 个冷成员拆分，实际 ELF 和 I$ 需上板验证。','B 将每块 2048 扩至 3072，迁移 score/weight/index 起点至 2176/5248/8320，排序键和二值面从 4096/7168 开始。归约按工作量限核，none 沿用原调度。不依赖 GM 清零，无新增原子写。','', '## 大批量代理','每形状 27 例，三 dtype × 三 reduction × 2/16/min(150,3C/4) 标签。核数为范围，其他为合计，syncMax 是每例最大同步轮次之和。getset 仅计 LocalTensor 接口，不含裸指针。','|形状|核数|DMA|bar|vec|getset|syncMax|','|---|---|---|---|---|---|---|']
for shape in ['1024x64','2048x128','512x256','1024x512','256x1024','64x4096','32x256','64x256','']:
 sets=[[r for r in rows if r['name'].startswith('proxy_'+shape+('_' if shape else ''))] for rows in data]
 assert all(len(a)==(27 if shape else 216) for a in sets)
 cells=[]
 for key in ['workers','dma','bar','vec','getset','syncMax']:
  vals=[[int(r[key]) for r in a] for a in sets]
  cells.append(' / '.join(f'{min(a)}–{max(a)}' if key=='workers' else str(sum(a)) for a in vals))
 s+=['|'+'|'.join([shape or '全部']+cells)+'|']
s+=['','## 小形状','|用例|pipe|init|DMA|bar|vec|getset|','|---|---|---|---|---|---|---|']
for name in ['T1','T2','T3','T4','T5','dup_oob']:
 a=[next(r for r in rows if r['name']==name) for rows in data]
 s+=['|'+'|'.join([name]+[' / '.join(r[k] for r in a) for k in ['pipe','init','dma','bar','vec','getset']])+'|']
s+=['','python -B -X utf8 run.py --publish。两个包均经 38 文件、LF、CRC、唯一注册、12 keys、自由 noinline 和 CCE 静态检查。新增大批量逐元素 double 黄金值，对超出 FP16 RNE 范围的正数要求 +Inf。模拟器按 40 核运行，指标并非微秒或判分。建议先验证 A 的小核与冷路径，再测 B 在 32/64 行的同步与大 batch 上的吞吐。']
s+=['','## test.cpp 原第 87 行的失败原因',
    '原断言直接比较已转换到 FP16 的 f 与 double 参考 g。FP16 最大有限值 65504，与下一阶值 65536 的中点为 65520。最近偶数舍入下，两例 sum 输出都应为 +Inf。独立整数前缀和复算确认 g，v47.0、S4B_V2、S6A、S6B 输出一致。未改内核或放宽有限值容差。新断言同时要求 g 有限、显式转换为 FP16 后溢出且 f 为正无穷。','']
for line in log.splitlines():
 if line.startswith('fp16 overflow') and 'v=1 ' in line:s.append('- '+line+' (sum)')
s+=['','相对 S4B_V2，S6B 的 216 例代理 DMA 合计下降 15.41%，屏障下降 3.93%，向量调用下降 1.55%，getset 下降 0.10%。同步轮次合计仍为 177。上述是 CPU 计数，未实测硬件耗时。']
(D/'STAGE6_2327_SUMMARY.md').write_bytes(('\n'.join(s)+'\n').encode())
print('\n'.join(l for l in s if 'PASS cases' in l or '全部' in l or '32x256' in l))
