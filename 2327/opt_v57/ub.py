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

