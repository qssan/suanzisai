from pathlib import Path
s=Path('verify_local_tmp/three.py').read_text().split("with concurrent.futures.ThreadPoolExecutor")[0]
exec(s)
def matrix(half):
 a=[]
 for dt in ([1,27] if half else [0,4]):
  for m,n in [(48,512),(96,512),(160,768),(192,512),(320,320),(384,256),(256,272),(512,528),(768,256),(1024,512),(513,97),(256,2048)]:
   a.append((f'x{dt}_{m}_{n}',dt,[m,n],[1,0],[n,m],1,6))
  for k in [17,29,41,63]:
   a.append((f'p{dt}_4d{k}',dt,[4,5,k,31],[3,1,0,2],[31,5,4,k],1,12))
 return a
s=s[:s.index('        for dt in ([1,27]')] +s[s.index('        for tag,dt,x,p,o,tf,cores in matrix(half):'):]
s=s.replace("if not half:r+='assert(raw_model::runs && raw_model::seedRuns);\\n'",'').replace('bias<512','bias<65')
s=s.replace("        parts=",'''        k=k.replace("const uint32_t pitch = g.width * run, block", "seenW=g.width;seenS=g.span;band=shifted;const uint32_t pitch = g.width * run, block")
        (w/K).write_bytes(("static int seenW,seenS,band;\\n"+k).encode())
        parts=''').replace('uint64_t key=0;', 'seenW=seenS=band=0;uint64_t key=0;').replace('<<stats.gatherOps<<','<<stats.gatherOps<<","<<seenW<<","<<seenS<<","<<band<<')
exec(s.replace("-O1","-O0").replace('__aicore__ inline void RawSeedGeneral','static __aicore__ __attribute__((noinline)) void RawSeedGeneral'))
def extra(v):
 try:
  rows=work(v,1)+work(v,0)
  (D/(v+'.focus')).write_text('\n'.join(rows))
  print(v,len(rows),max(int(l.split(',')[9]) for l in rows),sorted(set(int(l.split(',')[10]) for l in rows)),sum(l.endswith(',1') for l in rows),flush=True)
 except Exception as e:print(v,e,flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as ex:list(ex.map(extra,sys.argv[1:]))

