import tempfile,shutil
from pathlib import Path
import sys,concurrent.futures,collections
root=Path.cwd()
sys.path.insert(0,str(root/'2323/stage5_v773'))
from build import *
src=inc('verify_off32_ownership.py')
exec(src[:src.index('def work(')])
g=(root/'2323/gemini_g1/verify_g1.py').read_text(encoding='utf8')
exec(g[g.index('original=matrix'):g.index('def model')])
originc=inc
def inc(n):return (S/n).read_text(encoding='utf8')
D=root/'verify_local_tmp'
s=src[src.index('def work('):src.index('def main()')].replace("D/names['ABC'.index(v)]","D/(v+'.zip')").replace("'-O2'","'-O1'")
s=s.replace('        for tag,dt,x,p,o,tf,cores in matrix(half):',g.split("in matrix(half):', '''")[1].split("''').replace")[0])
s=s.replace('bias+=32','bias+=(tag[0]==97?2:(tag[0]==112&&tag[1]==101?512:32))')
exec(s.replace('__aicore__ inline void RawSeedGeneral','static __aicore__ __attribute__((noinline)) void RawSeedGeneral'))
def go(vh):
 v,h=vh
 try:
  lines=work(v,h)
  (D/f'{v}_{h}.csv').write_text('\n'.join(lines),encoding='utf8')
  print(v,h,len(lines),max(int(x.split(',')[6]) for x in lines),flush=True)
 except Exception as e:print(v,h,e,flush=True)
with concurrent.futures.ThreadPoolExecutor(5) as ex:list(ex.map(go,[(v,h) for v in sys.argv[1:] for h in [0,1]]))

