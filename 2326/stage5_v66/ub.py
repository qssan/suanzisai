# Conservative per-slab upper envelopes, including padding and mixed weights
from build import *
peaks={}
def add(name,b,w):
 assert b%32==0 and b<=180*1024,(name,w,b)
 if peaks.get(name,(0,0))[0]<b:peaks[name]=(b,w)
def up(x,a=32):return (x+a-1)//a*a
for w in range(1,65537):
 for size,bf in [(4,False),(2,False),(2,True)]:
  s=up(w,32//size)
  if w<=512:
   r=min(255,(8192 if size==4 else 6144)//s)
   p=up(r,8)
   sw=max(p*up(w,64)//64,r*up(w,64)//8)
   add('Tiny',up(sw*4)+48*p+2*up(p*2)+r*s*(8 if size==4 else 10)+12*s,w)
  if w<=2048:
   cap=17408 if size==4 else (12288 if w<=1024 else 9216) if bf else 13824
   r=min(64 if bf else 255,cap//s)
   p=up(r,8)
   add('Batches',4096+48*p+2*up(2*p)+r*s*(8 if size==4 else 12 if bf else 10)+16*s,w)
   r=min(32 if bf else 64,(8192 if size==4 else 2048 if bf else 6144)//s)
   add('RowVarying',4096+48*up(r,8)+4*up(r,8)+32+r*s*(16 if size==4 else 24 if bf else 22),w)
  else:
   if not bf and w<=8192:
    # Host checks required + 20480 <= 196608; 12288 slack in required covers single-row vectors
    add('wideRow',196608-20480,w)
   if size==4:b=max(153600,4256+16*8192)
   elif bf:b=4256+22*4096+2*(s if w<=24576 else 4096)
   else:b=4256+16*(8192 if w<=8192 or w>32768 else 4096)+2*(s if w<=32768 else 8192)+64
   add('Wide',b,w)
   if not bf:add('Split',4928+(16*10240 if size==4 else 22*7680),w)
for name in names:
 with zipfile.ZipFile(D/name) as z:
  h=z.read(H).decode()
  for c in ['batchCapFp32 = 17408','batchCap16 = 13824','batchCapBf16 = 9216','wideTile = 4096','10240U : 7680U']:assert c in h
print('widths=65536 envelopes (bytes, first width)',peaks)
