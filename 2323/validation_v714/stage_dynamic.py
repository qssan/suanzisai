from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;src=R/'work/selected/code';dst=R/'work/dynamic/code';m=json.loads((R/'selected-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
p=dst/'op_kernel/confusion_transpose_d.cpp';s=p.read_text(encoding='utf-8')
s=s.replace('Reorder(b,a,table.Get<uint32_t>(),run,outBytes)','Reorder(b,a,table.Get<uint32_t>(),word,outBytes)')
s=s.replace('Reorder(b, a, table.Get<uint32_t>(), p.run, bytes)','Reorder(b, a, table.Get<uint32_t>(), word, bytes)')
at=s.index('__aicore__ inline void RawBatch(')
helper='''// Only large unaligned batches enter the established 512B-owner kernel.
// No raw UB writes or TPipe construction precede this mutually exclusive branch.
static __aicore__ __attribute__((noinline)) void RunBatchFallback(GM_ADDR x,GM_ADDR y,const CTDSmall& p)
{
    CTDCompact q{};
    q.totalBytes=uint32_t(p.ubStride)*p.total;q.runBytes=p.run;q.axisCount=3;
    q.blockCount=static_cast<uint32_t>(Minimum(p.ubStride,(q.totalBytes+8191U)/8192U));
    if(GetBlockIdx()>=q.blockCount)return;
    q.slots=4;q.tileBytes=static_cast<uint32_t>(Minimum(32768U,p.tile/q.slots/32U*32U));
    q.batchRuns=p.lines;
    q.extent[0]=p.ubStride;q.extent[1]=p.blocks;q.extent[2]=p.lines;
    q.srcStride[0]=p.total;q.srcStride[1]=p.run;q.srcStride[2]=uint32_t(p.blocks)*p.run;
    RunCompactFallback(x,y,q);
}
'''
s=s[:at]+helper+s[at:]
old='''    const bool aligned=(reinterpret_cast<uint64_t>(y)&511U)==0;
    if(!aligned&&id)return;'''
new='''    const bool aligned=(reinterpret_cast<uint64_t>(y)&511U)==0;
    if(!aligned&&uint64_t(batches)*p.total>81920U){RunBatchFallback(x,y,p);return;}
    if(!aligned&&id)return;'''
assert s.count(old)==1;s=s.replace(old,new);p.write_text(s,encoding='utf-8',newline='\n')
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'dynamic-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('DYNAMIC_STAGED',len(m))
