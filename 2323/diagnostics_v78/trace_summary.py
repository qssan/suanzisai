from pathlib import Path
import re,csv,collections,json,shutil
w=Path('/workspace/ctd_v78_hw/disasm78');summary={}
for label,folder in [('flat5d','sim5d'),('grid512','sim-grid512'),('batch20','sim-batch20')]:
 root=w/folder;p=next(root.rglob('core0.veccore0_instr_exe.csv'));rows=list(csv.DictReader(p.open()));counts=collections.Counter()
 for r in rows:counts[r['instr']]+=int(r['call_count'])
 trace=next(root.rglob('core0.veccore0.instr_log.dump'));lines=trace.read_text().splitlines();pcs={}
 for line in lines:
  m=re.search(r'PC: (0x[0-9a-f]+).*?\(Binary: (0x[0-9a-f]+)\)\s*(.*)',line)
  if m:pcs.setdefault(int(m[1],16),(m[2],m[3]))
 (w/f'v78-{label}-executed.asm').write_text('\n'.join(f'{pc:#x}: {code} {text}' for pc,(code,text) in sorted(pcs.items()))+'\n')
 shutil.copy2(p,w/f'v78-{label}-instr_exe.csv')
 summary[label]={'executed_instructions':sum(counts.values()),'unique_pcs':len(pcs),'counts':dict(counts),'division_cycles':sum(int(r['cycles']) for r in rows if r['instr']=='DIV'),'top_instructions':rows[:10],'dma':[r for r in rows if r['pipe'] in ['MTE2','MTE3']]}
(w/'instructions.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:{f:v[f] for f in ['executed_instructions','unique_pcs','division_cycles','counts']} for k,v in summary.items()},indent=1))
