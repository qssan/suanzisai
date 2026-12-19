"""Arithmetic UB checks for 910B3. V61A line numbers refer to layer_norm_v3.h."""
from collections import Counter
import re
def up(x,n=32):return (x+n-1)//n*n
def scan(a):
    h=a['code/op_kernel/layer_norm_v3.h'].decode()
    assert h.count('REGISTER_TILING_DEFAULT')==0
    assert a['code/op_kernel/layer_norm_v3.cpp'].count(b'REGISTER_TILING_DEFAULT(')==1
    assert Counter(re.findall(r'\bset_flag\((.*?)\)',h))==Counter(re.findall(r'\bwait_flag\((.*?)\)',h))
    assert h.count('SetFlag<event>(id);')==h.count('WaitFlag<event>(id);')>=2
    peaks={}
    def put(k,u):
        assert u%32==0,(k,u)
        peaks[k]=max(peaks.get(k,0),u)
    for r in range(1,17):
        for w in range(16,65,16):
            n=w*r
            for s in (2,4):
                for length in (n*s,w*s,s,r*s):
                    assert 1<=length<=4096 and up(length)<=4096
            # Every 5HD source/destination block, including initialized dummy rows.
            src=set();dst=set()
            for rep in range(w//16):
                for i in range(16):
                    x=i*w*2+rep*32;y=i*32+rep*512
                    assert x%32==y%32==0 and max(x,y)+32<=32*w
                    src.add(x);dst.add(y)
            assert len(src)==len(dst)==w
            parts=[64]*4+[512,32*w,4*n,4*n,2*w,2*w,4*w,4*w,32,32,64*w,32*w]
            assert all(p%32==0 for p in parts)
            put('BF5HD',sum(parts))
            pad=up(r,8)
            put('F16DMA',48*pad+10*n+12*w+64)
            put('F32DMA',(48+4*(w==48))*pad+8*n+8*w)
    for w in range(1,65537):
        for s,bf in ((4,False),(2,False),(2,True)):
            stride=up(w,32//s)
            if w<=(64 if bf else 512):
                r=min(64 if bf else 255,(2048 if bf else 6144 if s==2 else 8192)//stride)
                pad=up(r,8);n=r*stride
                if bf:put('tinyBF',48*pad+10*n+12*stride+2*up(pad*2)+8*pad*w)
                else:
                    sw=pad if w<=64 else r*(w//8) if w>=192 and w%64==0 else ((w+63)//64)*pad
                    put('tinyFP',4*sw+48*pad+(8*n+8*stride if s==4 else 10*n+12*stride+2*up(pad*2)))
            if w<=2048:
                # Batches 1837-1888. Bound both expanded parameters by their largest non-dense size.
                cap=19456 if s==4 else 14848 if not bf else 10240 if w<=1024 else 9216
                r=min(64 if bf else 255,cap//stride);pad=up(r,8)
                col=256 if pad<=8 else max(64,2048//pad)
                work=4*((pad if w<=64 else 1024)+12*pad)
                params=2*(up(w*2)+up(w*4))
                trans=max(8*q*min(w,256 if q<=8 else max(64,2048//q)) for q in range(8,pad+1,8)) if bf else 0
                put('batch',work+(8 if s==4 else 12 if bf else 10)*r*stride+params+trans+(2*up(r*s) if s==2 else 0))
                r=min(32 if bf else 64,(8192 if s==4 else 2048 if bf else 6144)//stride)
                pad=up(r,8)
                put('vary',4096+48*pad+(16 if s==4 else 24 if bf else 22)*r*stride+(up(4*pad) if s==2 else 0)+(8*pad*min(w,512) if bf else 0))
            elif w<=8192 and not bf:
                # Host wideRow requires conservative allocation + 20 KiB <= 192 KiB.
                put('wideRowBound',172*1024)
            if w>2048:
                # 1498-1537. Envelope includes full parameter vectors (scalars no larger).
                if s==4:put('WT32',153600)
                else:
                    cache=w<=(24576 if bf else 32768)
                    tile=4096 if bf or (cache and w>8192) else 8192
                    put('WT16',4256+(up(w*2) if cache else 2*tile)+(22 if bf else 16)*tile)
            if not bf and w>=3072:
                put('split',4928+(16*10240 if s==4 else 22*7680))
    for r in range(1,17):
        pad=up(r,8);tile=512 if r<=8 else 256
        put('WTBF',80*pad+2*up(2*pad)+12*r*tile+8*pad*tile+12*tile)
    assert max(peaks.values())<=180*1024,peaks
    print('PASS 1..65536 budgets (bounds)',peaks)
if __name__=='__main__':
    import build
    scan(build.generate('B'))
