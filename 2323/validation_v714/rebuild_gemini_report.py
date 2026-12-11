"""Independent reconstructions from report.md; NOT the unavailable original patches."""
from pathlib import Path
import zipfile,json,hashlib,difflib
R=Path(__file__).resolve().parent;archive=R.parent/'ConfusionTransposeD_2323_v7.13.zip'
if archive.exists():
 with zipfile.ZipFile(archive) as z:baseline={n[5:]:z.read(n) for n in z.namelist()}
else:
 names=json.loads((R/'baseline-manifest.json').read_text())
 baseline={n:(R/'work/baseline/code'/n).read_bytes() for n in names}
def stage(tag,filename,edit):
 root=R/'work'/tag/'code'
 for n,b in baseline.items():p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 p=root/filename;p.write_text(edit(p.read_text(encoding='utf-8')),encoding='utf-8',newline='\n')
 m={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in baseline}
 (R/(tag+'-source-manifest.json')).write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
 patch=''.join(difflib.unified_diff(baseline[filename].decode().splitlines(True),p.read_text(encoding='utf-8').splitlines(True),fromfile='v7.13/'+filename,tofile=tag+'/'+filename))
 (R/(tag+'.patch')).write_text(patch,encoding='utf-8',newline='\n')
def key1(s):
 a=s.index('__aicore__ inline void DispatchStrided(');b=s.index('__aicore__ inline void FlatRowOffsets(',a)
 return s[:a]+'''static __aicore__ __attribute__((noinline)) void RunStridedGrid(
    GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p,const Grid& g)
{
    GridTranspose(x,y,p,g);
}
static __aicore__ __attribute__((noinline)) void RunStridedFallback(
    GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p)
{
    ConfusionTransposeD<CTD_STRIDED,ConfusionTransposeDTilingData> op;
    op.Init(x,y,&p);op.Process();
}
__aicore__ inline void DispatchStrided(GM_ADDR x,GM_ADDR y,const ConfusionTransposeDTilingData& p)
{
    Grid g{};
    if(SelectGrid(p,y,g))RunStridedGrid(x,y,p,g);
    else RunStridedFallback(x,y,p);
}

'''+s[b:]
def key2(s):
 a=s.index('template<uint32_t schMode, class Plan = ConfusionTransposeDTilingData>')
 decl='''template<uint32_t Mode,class Plan>class ConfusionTransposeD;
template<class Plan>static __aicore__ __attribute__((noinline)) void RunCompactRect(ConfusionTransposeD<CTD_COMPACT,Plan>* op);
template<class Plan>static __aicore__ __attribute__((noinline)) void RunCompactCopyRange(ConfusionTransposeD<CTD_COMPACT,Plan>* op,uint64_t first,uint64_t stop);
template<class T,class Plan>static __aicore__ __attribute__((noinline)) void RunCompactRectTail(ConfusionTransposeD<CTD_COMPACT,Plan>* op,uint64_t first,uint64_t bytes);

'''
 s=s[:a]+decl+s[a:]
 s=s.replace('if (cols_) { RectRange(); return; }','if (cols_) { if constexpr(schMode==CTD_COMPACT)RunCompactRect(this);else RectRange();return; }')
 s=s.replace('        CopyRange(begin_, end_);','        if constexpr(schMode==CTD_COMPACT)RunCompactCopyRange(this,begin_,end_);else CopyRange(begin_,end_);',1)
 s=s.replace('                    CopyRange(pos, pos + n);','                    if constexpr(schMode==CTD_COMPACT)RunCompactCopyRange(this,pos,pos+n);else CopyRange(pos,pos+n);')
 s=s.replace('private:\n','''    __aicore__ inline void ExecRectRange(){RectRange();}
    __aicore__ inline void ExecCopyRange(uint64_t pos,uint64_t stop){CopyRange(pos,stop);}
    template<class T>__aicore__ inline void ExecRectTail(uint64_t pos,uint64_t bytes){RectTail<T>(pos,bytes);}
private:
''',1)
 s=s.replace('if constexpr (kPayloadBytes >= 4) RectTail<uint32_t>(pos, n);','if constexpr (kPayloadBytes >= 4) {if constexpr(schMode==CTD_COMPACT)RunCompactRectTail<uint32_t>(this,pos,n);else RectTail<uint32_t>(pos,n);}')
 s=s.replace('else if (run == 2) RectTail<uint16_t>(pos, n);','else if (run == 2) {if constexpr(schMode==CTD_COMPACT)RunCompactRectTail<uint16_t>(this,pos,n);else RectTail<uint16_t>(pos,n);}')
 s=s.replace('else RectTail<uint32_t>(pos, n);','else {if constexpr(schMode==CTD_COMPACT)RunCompactRectTail<uint32_t>(this,pos,n);else RectTail<uint32_t>(pos,n);}')
 at=s.rindex('}  // namespace NsConfusionTransposeD')
 defs='''template<class Plan>static __aicore__ __attribute__((noinline)) void RunCompactRect(ConfusionTransposeD<CTD_COMPACT,Plan>* op){op->ExecRectRange();}
template<class Plan>static __aicore__ __attribute__((noinline)) void RunCompactCopyRange(ConfusionTransposeD<CTD_COMPACT,Plan>* op,uint64_t first,uint64_t stop){op->ExecCopyRange(first,stop);}
template<class T,class Plan>static __aicore__ __attribute__((noinline)) void RunCompactRectTail(ConfusionTransposeD<CTD_COMPACT,Plan>* op,uint64_t first,uint64_t bytes){op->template ExecRectTail<T>(first,bytes);}
'''
 return s[:at]+defs+s[at:]
stage('r01_key1','op_kernel/confusion_transpose_d.cpp',key1)
stage('r02_key2','op_kernel/confusion_transpose_d.h',key2)
stage('r03_flat','op_host/confusion_transpose_d_tiling.cpp',lambda s:s.replace('if (p.runBytes >= 128) return false;','if (p.runBytes >= 128 || (p.runBytes >= 64 && p.totalBytes >= 32768)) return false;'))
stage('r04_row','op_host/confusion_transpose_d_tiling.cpp',lambda s:s.replace('const bool cheapRow = row >= 32 || (words <= 256 && row >= 16 && p.totalBytes / row <= 16);','const bool cheapRow = row >= 32 && out <= p.totalBytes + p.totalBytes / 4;'))
def batch(s):
 s=s.replace('p.totalBytes > 131072 || p.extent[0]','p.totalBytes > 81920 || p.extent[0]',1)
 at=s.index('    const uint32_t last = p.axisCount - 1;',s.index('bool FlatPlan('))
 guard='''    if(p.totalBytes>81920&&p.axisCount==3&&p.extent[2]>=16&&p.extent[2]<32&&p.extent[1]>=32&&p.extent[1]<=256&&
       p.srcStride[0]==p.extent[1]*p.extent[2]*p.runBytes&&p.srcStride[1]==p.runBytes&&p.srcStride[2]==p.extent[1]*p.runBytes)return false;
'''
 return s[:at]+guard+s[at:]
stage('r05_batch','op_host/confusion_transpose_d_tiling.cpp',batch)
print('REBUILT_FROM_REPORT_NOT_ORIGINAL_GEMINI_PATCHES',5)
