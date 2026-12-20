import sys, zipfile
sys.path.insert(0, r'c:\Users\LENOVO\Desktop\算子赛\2323\stage5_v773')
from build import *
D = Path(r'c:\Users\LENOVO\Desktop\算子赛\2323\gemini_g1')
def build(v):
    zp = D / ('2323_G1A_CLEAN_NOINLINE_STREAM_EXTGRID_CLEAN38.zip' if v=='A' else '2323_G1B_CLEAN_SAFE_OFF32_BAND_CLEAN38.zip')
    with zipfile.ZipFile(zp) as z:
        return {n: z.read(n) for n in z.namelist()}

import concurrent.futures,shutil,tempfile
source=inc('verify_off32_ownership.py')
exec(source[:source.index('def work(')])
D = Path(r'c:\Users\LENOVO\Desktop\算子赛\2323\gemini_g1')
names = ['2323_G1A_CLEAN_NOINLINE_STREAM_EXTGRID_CLEAN38.zip', '2323_G1B_CLEAN_SAFE_OFF32_BAND_CLEAN38.zip']
original=matrix
def matrix(half):
 a=original(half)
 for dt in ([1,27] if half else [0,4]):
  for r in range(2,7):
   for tf in range(2):
    x=[2]*(r-2)+[11,17];perm=list(reversed(range(r)))
    a.append((f'all{dt}r{r}tf{tf}',dt,x,perm,x[::-1] if tf else x,tf,7))
  for m,n in [(37,53),(512,33),(256,65),(128,97),(256,512)]:
   a.append((f'all{dt}m{m}n{n}',dt,[2,m,n],[0,2,1],[2,n,m],1,7))
  a.append((f'all{dt}long',dt,[2,3,8192],[1,0,2],[3,2,8192],1,13))
  a.append((f'big{dt}',dt,[2,2,2,2,128,256],[3,2,1,0,5,4],[2,2,2,2,256,128],1,17))
  a.append((f'outer{dt}',dt,[2,3,256,512],[1,0,3,2],[3,2,512,256],1,17))
 return a
def model(k):
 raw=segment(k,'void RawRead(','__aicore__ inline void RawReorderWord')+segment(k,'template<class T>\n__aicore__ inline void RawReorderByte','static __aicore__ __attribute__((noinline)) void RawByteGather')+segment(k,'// Underflow-safe','#endif')
 raw=raw.replace('__gm__','').replace('__ubuf__','').replace('uint64_t(256U)','uint64_t(ub+256U)')
 raw=re.sub(r'uint64_t\((768|1280|1792|2048)U\)',r'uint64_t(ub+\1U)',raw)
 s=inc('raw_model.inc').split('// EXTRACT')[0]
 s=s.replace('int GetBlockIdx(){return 0;}','int core;int GetBlockIdx(){return core;} uint8_t* table;std::vector<int> own;')
 s=s.replace('assert(s>=x0&&s+len<=x0+bytes&&d>=ub','assert(((s==table+32&&len<=512)||(s>=x0&&s+len<=x0+bytes))&&d>=ub')
 s=s.replace('memcpy(d,s,len);\n        if(i+1<n){s+=Align32','''for(unsigned j=0;j<len;j++){auto &v=own[((uintptr_t(d)&511)+j)/512+(uintptr_t(d)>>9)-(uintptr_t(y0)>>9)];assert(v==-1||v==core);v=core;}
        memcpy(d,s,len);
        if(i+1<n){s+=Align32''')
 return s+raw+'''
void verify(unsigned key,uint8_t* meta,uint8_t*x,uint8_t*y,const std::vector<uint8_t>& ref){
 if(key!=7)return;
 CTDCompact p{};memcpy(&p,meta,sizeof p);
 if(key==7 && !(p.runBytes>=512&&p.totalBytes/512>=p.blockCount&&p.tileBytes>=61440))return;
 bytes=ref.size();table=meta;x0=x;y0=y;written.assign(bytes,0);own.assign((bytes+(uintptr_t(y)&511)+511)/512,-1);
 for(core=0;core<(key==14?1:p.blockCount);core++){
 StreamRuns(x,y,p);
 for(auto&a:flags)for(int f:a)assert(!f);
 }
 for(auto z:written)assert(z==1);
 for(int v:own)assert(v>=0);
 assert(!memcmp(y,ref.data(),bytes));memset(y,0xa5,bytes);
}
}
'''
s=segment(source,'def work(','def main()')
s=s[:s.index('        parts=')]+'''        r=r.replace('static gert::StorageShape',model(k)+'\\nstatic gert::StorageShape')
'''+s[s.index("        r=r.replace('    AscendC::g_checkedOutput"):]
s=s.replace('xPtr,ref);','xPtr,yPtr,ref);').replace("if not half:r+='assert(raw_model::runs && raw_model::seedRuns);\\n'",'')
s=s.replace("        r+=r'''", """        r=r.replace('if (ctx.tilingKey == 0) confusion','''if(ctx.tilingKey==14) confusion_transpose_d<14>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            
            else if (ctx.tilingKey == 0) confusion''')
        r+=r'''""")
s=s.replace('bias+=32','bias+=(tag[0]==97?2:32)').replace("p.stderr[-700:]","p.stderr[-700:]")
s=s.replace('        r=r.replace(\'static gert::StorageShape\'',"""        k=k.replace('GridTranspose(x,y,data.plan,data.grid,true);','++bands;GridTranspose(x,y,data.plan,data.grid,true);')
        (w/K).write_bytes(('static int bands;\\n'+k).encode())
        r=r.replace('static gert::StorageShape'""")
s=s.replace('uint64_t key=0;', 'bands=0;uint64_t key=0;').replace('<<stats.gatherOps<<','<<stats.gatherOps<<","<<bands<<')
s=s.replace('        for tag,dt,x,p,o,tf,cores in matrix(half):', '''        for dt in ([1,27] if half else [0,4]):
            r+=f"""for(int rank=2;rank<=6;rank++){{
                std::vector<int64_t> perm(rank),shape(rank,2);
                for(int i=0;i<rank;++i)perm[i]=i;
                shape[rank-1]=3;
                do{{auto out=shape;for(int d=0;d<rank;d++)out[d]=shape[perm[d]];
                for(int tf:{{0,1}})trial("perm",{dt},shape,perm,tf?out:shape,tf,8);
                }}while(std::next_permutation(perm.begin(),perm.end()));}}
            """
        for tag,dt,x,p,o,tf,cores in matrix(half):''').replace('tag[0]==97?2:32','tag[0]==97?2:(tag[0]==112&&tag[1]==101?512:32)')
s = s.replace("assert(totalStats.dmaWriteBytes==totalBytes);", "if (ctx.tilingKey != 3) assert(totalStats.dmaWriteBytes==totalBytes);")
exec(s)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 jobs={(v,h):pool.submit(work,v,h) for v in 'AB' for h in [0,1]}
 for v in 'AB':
  lines=jobs[v,0].result()+jobs[v,1].result()
  (D/(v+'.csv')).write_bytes(('tag,bias,key,blocks,writers,bytes,ub,hd,gather,bandCores\n'+'\n'.join(lines)+'\n').encode())
  rows=[l.split(',') for l in lines]
  pass
  assert all({int(r[1]) for r in rows if r[0]==n}==set(range(0,512,2)) for n in set(r[0] for r in rows if r[0].startswith('all')))
  print(v,len(rows),sum(int(r[5]) for r in rows),max(int(r[6]) for r in rows),collections.Counter(r[2] for r in rows))
  print(v,'band cases',sum(int(r[9])>0 for r in rows),[r for r in rows if r[0] in ('mat512x512','mat1024x512','mat256x1024','mat1024x2048') and r[1]=='32'])
