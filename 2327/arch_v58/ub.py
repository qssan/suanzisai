from originals import *
def up(x,b=32):return (x+b-1)//b*b
peak={}
def check(kind,parts):
 assert all(i%32==0 for i in parts)
 total=sum(parts)
 assert total<=180*1024
 if total>peak.get(kind,(0,))[0]:peak[kind]=(total,n,c,s,k)
for s in [2,4]:
 for n in range(1,2049):
  k=2048//n
  for c in range(1,2048//n+1):
   common=[up(n*c*4),up(n*k*4),up(n*s)]
   if c<16:check('TinyA',common+[up(n*c*s)])
   if 16<=c<=256 and n<=64:
    p=up(c,32//s if c<=64 else 64)
    size=n*p
    check('TinyB',common+[size*s,size*4 if s==2 else 0,16*size+8*up(n*max(1,p//64),64),up(n,8)*576 if n>1 and p<=64 else 0])
   if c>=16 and n<=255:
    size=n*up(c,32//s)
    check('direct',common+[size*s,size*4 if s==2 else 0,16*up(size,32),9088*4,up(n,8)*64,6144])
# independent maxima of terms (conservative, some cannot coincide)
for kind,b,l,w,o,br,sc in [('batch',2048,2048,9088,512,8192,6144),('tinyBatch',2048,2048,1792,1024,0,0),('row/multi',4096,1024,1792,512,0,12288)]:
 n,c,s,k=0,b,2,l
 check(kind,[b*4,b*2,b*4,l*4,b*16+64,w*4,o,br,sc])
print(peak)
for v in ['A','B']:
 s=(D/v/H).read_text(encoding='utf8')
 for i,line in enumerate(s.splitlines(),1):
  if 'SetFlag<' in line:assert 'SetFlag<e>(id); WaitFlag<e>(id);' in ' '.join((line+' '+s.splitlines()[i]).split())
 print(v,'paired sites',s.count('SetFlag<'),s.count('WaitFlag<'))

from build import path,k736
import re,collections
for v in 'AB':
 src=read(path(v)) if path(v).exists() else {n:(D/v/n).read_bytes() for n in [H,K,T]}
 h=src[H].decode()
 assert 'RangeLoss' not in h and 'NonTargetMax' in h
 assert h.count('#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1') and src[K].count(b'#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1')==3
 flags=re.findall(r'(set_flag|wait_flag)\((.*?)\);',h)
 assert len(flags)==10
 for (a1,b1),(a2,b2) in zip(flags[::2],flags[1::2]):
  assert a1=='set_flag' and a2=='wait_flag' and b1==b2
  for op in [a1,a2]:assert (op+'('+b1+');').replace(' ','') in k736.replace(' ','')
 for op in ['copy_ubuf_to_gm_align_b8','copy_gm_to_ubuf_align_b8']:
  calls=re.findall(op+r'\((.*?)\);',h)
  assert len(calls)==2 and all(len(c.split(','))==9 for c in calls) and op in k736
 assert not re.search(r'\[\s*[=&]?\s*\]\s*\(|\b(sqrtf|fabsf|Rsqrt|Reciprocal)\s*\(',h)
 raw=0
 for r in range(1,17):
  for c in range(1,33 if v=='A' else 129):
   if r*c>(256 if v=='A' else 512):continue
   for size in [2,4]:
    for start,n,end in [(256,r*c*size,2304),(2304,(512//r)*r*4,4352),(4352,r*c*4,6400),(6400,r*size,6464)]:
     assert start%32==0 and 0<n<=2048 and start+up(n)<=end<=184320
    raw+=1
 dense=0
 for c in range(128,513,2):
  width=up(c,64)
  for size in [2,4]:
   stride=up(c,32//size)
   for r in range(1,2048//width+1):
    n=width*r
    blocks=n//64
    assert n<=2048 and n<=2*r*stride and blocks<=32 and 8576+8*up(blocks,8)<=9088
    assert all(i%8==0 for i in (0,2048,4096,6144,8192,8256,8320,8576))
    dense+=1
 print(v,'raw combos',raw,'dense layouts',dense,'paired raw events=5, DMA=4, raw UB<=6464')
