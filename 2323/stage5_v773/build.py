from pathlib import Path
import zipfile,sys,subprocess,hashlib,io,re,csv,collections,difflib
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
S=D.parent/'stage2_v770'
K='code/op_kernel/confusion_transpose_d.cpp'
T='code/op_host/confusion_transpose_d_tiling.cpp'
U=K.replace('.cpp','_tiling_data.h')
L=U.replace('_data','_key')
names=['2323_S5A_TINY_NOINLINE_AND_FALLBACK_FIX_CLEAN38.zip','2323_S5B_SAFE_OFF32_BAND_CLEAN38.zip']
def inc(n):return (D/n if (D/n).exists() else S/n).read_text(encoding='utf8')
def segment(s,a,b):
 i=s.index(a);return s[i:s.index(b,i+len(a))]
with zipfile.ZipFile(D.parent/'stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip') as z:
 parent={n:z.read(n) for n in z.namelist()}
def build(v):
 f=parent.copy()
 k,t,u,l=[f[n].decode() for n in (K,T,U,L)]
 u=u.replace('struct CTDGrid {','''struct CTDTinyMap { uint32_t bytes, word, reserved[6], offsets[128]; };
struct CTDExtGrid { ConfusionTransposeDTilingData plan; CTDGridMeta grid; };
struct CTDGrid {''')
 l=l.replace('#define CTD_SPANS','#define CTD_TINY 14\n#define CTD_EXTGRID 15\n#define CTD_SPANS').replace('CTD_MERGED_ROWS))','CTD_MERGED_ROWS, CTD_TINY, CTD_EXTGRID))')
 assert l.count('CTD_TINY')==3
 t=t.replace('bool SelectGridHost(const CTDCompact& p, CTDGridMeta& g)','template<class Plan>\nbool SelectGridHost(const Plan& p, CTDGridMeta& g, uint32_t budget)').replace('    const uint32_t budget = p.tileBytes * p.slots;','').replace('SelectGridHost(t, grid)','SelectGridHost(t, grid, t.tileBytes*t.slots)')
 t=t.replace('    CTDSmall small{};',inc('host.inc')+'\n    CTDSmall small{};')
 k=k.replace('\n#endif\n\n__aicore__ inline void BatchGather','\n'+inc('raw.inc')+'\n#endif\n\n__aicore__ inline void BatchGather')
 assert 'void TinyMap(' in k
 k=k.replace('    if constexpr (schMode == CTD_SMALL) {','''    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 14", CTDTinyMap);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 15", CTDExtGrid);
    if constexpr (schMode == CTD_TINY) {
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        GET_TILING_DATA_WITH_STRUCT(CTDTinyMap, m, tiling);
        for (uint32_t i=0; i<m.bytes; ++i)
            y[i] = x[m.offsets[i/m.word] / (m.word==1U ? 2U : 1U) + i%m.word];
#else
        TinyMap(x,y,tiling);
#endif
    } else if constexpr (schMode == CTD_EXTGRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDExtGrid, data, tiling);
        if (data.plan.blockCount > 1U && (reinterpret_cast<uint64_t>(y)&511ULL)) {
            DispatchStrided(x,y,data.plan);
        } else GridTranspose(x,y,data.plan,data.grid);
    } else if constexpr (schMode == CTD_SMALL) {''')
 k=k.replace('        ConfusionTransposeD<schMode, CTDCompact> op;', '''#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
        if constexpr (schMode == CTD_NLAST) {
            if (data.runBytes >= 512U && data.totalBytes / 512U >= data.blockCount && data.tileBytes >= 61440U) {
                StreamRuns(x,y,data);
                return;
            }
        }
#endif
        ConfusionTransposeD<schMode, CTDCompact> op;''')
 for name in ['GridTranspose','ByteGrid','HalfGrid','DispatchStrided','ByteGather','RawSeedGeneral','RawRows','RawFlat','RawByteGather','BatchGather']:
  k=k.replace('__aicore__ inline void '+name+'(', 'static __aicore__ __attribute__((noinline)) void '+name+'(')
 # Admit dense rank-4 permuted outer batches only with two complete matrix strides.
 k=k.replace('(p.axisCount == 2U || p.axisCount == 3U)', '(p.axisCount >= 2U && p.axisCount <= 4U)').replace('(p.axisCount == 2U || (p.srcStride[0]', '''(p.axisCount == 2U ||
         (p.axisCount == 4U && p.extent[2] == g.rows && 2ULL*p.extent[3] == g.step &&
          ((p.srcStride[1] == uint64_t(g.rows)*g.step && p.srcStride[0] == p.extent[1]*uint64_t(p.srcStride[1])) ||
           (p.srcStride[0] == uint64_t(g.rows)*g.step && p.srcStride[1] == p.extent[0]*uint64_t(p.srcStride[0])))) ||
         (p.axisCount == 3U && p.srcStride[0]''')
 if v in 'AB':
  k=k.replace('template<class Plan>\nstatic __aicore__ __attribute__((noinline)) void GridTranspose',inc('band.inc')+'\ntemplate<class Plan>\nstatic __aicore__ __attribute__((noinline)) void GridTranspose')
  k=k.replace('const Plan& p, const Grid& g)','const Plan& p, const Grid& g, bool shifted = false)')
  k=k.replace('    if (id >= g.jobs) return;', '''    if (id >= p.blockCount || (!shifted && id >= g.jobs)) return;
    const uint32_t total = static_cast<uint32_t>(p.totalBytes);
    const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);
    const uint64_t lines = (uint64_t(total) + bias + 511ULL) >> 9;
    const uint32_t lo = shifted && id ? static_cast<uint32_t>((lines*id/p.blockCount)*512ULL-bias) : 0U;
    const uint32_t hi = shifted && id+1U<p.blockCount ? static_cast<uint32_t>((lines*(id+1U)/p.blockCount)*512ULL-bias) : total;
    if (lo>=hi) return;''')
  k=k.replace('    for (uint64_t j = id; j < g.jobs; j += p.blockCount) {','''    const uint32_t firstRow = lo / g.step, lastRow = (hi-1U) / g.step;
    const uint32_t firstPlane = firstRow/g.rows*g.planes + (firstRow%g.rows)/g.width;
    const uint32_t lastPlane = lastRow/g.rows*g.planes + (lastRow%g.rows)/g.width;
    const uint64_t stop = shifted ? uint64_t(lastPlane+1U)*groupsBelow : g.jobs;
    for (uint64_t j = shifted ? uint64_t(firstPlane)*groupsBelow : id; j < stop; j += shifted ? 1U : p.blockCount) {''')
  k=k.replace('            DataCopyPad(dst[dstAt], b, write);','''            if (shifted) ClipBand(dst,b,dstAt,block,g.step,active,lo,hi);
            else DataCopyPad(dst[dstAt], b, write);''')
  k=k.replace('        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {','''        const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y)&511ULL);
        // BAND_GATE
        const bool band = data.plan.blockCount > 1U && data.plan.totalBytes<=0x7FFFFFFFU &&
            data.plan.totalBytes/512U>=data.plan.blockCount && data.grid.step>=512U &&
            data.grid.step<=65535U && !(data.grid.step%512U) && data.grid.pack &&
            !(data.grid.step % (uint64_t(data.grid.pack)*data.grid.span*data.plan.runBytes)) &&
            data.grid.inner==data.grid.span && data.plan.runBytes<=4U &&
            data.grid.width && data.grid.rows && data.grid.span &&
            data.plan.totalBytes%(uint64_t(data.grid.rows)*data.grid.step)==0U;
        if (band && bias && !(bias&31U)) {
            GridTranspose(x,y,data.plan,data.grid,true);
        } else if (data.plan.blockCount > 1 && bias) {''')
  k=k.replace('const uint32_t dstAt = base + part * block;', '''const uint32_t dstAt = base + part * block;
            if (shifted && (dstAt >= hi || dstAt + (active-1U)*g.step + block <= lo)) continue;''')
  k=k.replace('data.grid.pack &&','data.grid.pack && data.grid.span && data.plan.runBytes &&')
  if v=='A':k=k.replace('data.grid.step>=512U','data.grid.step==512U && data.plan.runBytes==2U && data.plan.axisCount==2U')
  assert 'void ClipBand' in k and 'firstPlane' in k
 for n,x in zip((K,T,U,L),(k,t,u,l)):f[n]=x.encode()
 return f
def package(v,publish):
 f=build(v);p=D/names['AB'.index(v)]
 b=io.BytesIO()
 with zipfile.ZipFile(b,'w') as z:
  for n,x in sorted(f.items()):z.writestr(zipfile.ZipInfo(n),x,zipfile.ZIP_DEFLATED,compresslevel=9)
 with zipfile.ZipFile(b) as z:
  assert len(z.infolist())==len(f)==38 and not z.testzip()
  for n in z.namelist():
   assert n.startswith('code/') and not n.endswith(('/','.rej','.orig')) and b'\r' not in z.read(n) and z.read(n)==f[n]
   for line in f[n].splitlines():
    if b'__attribute__((noinline))' in line:assert line.strip().startswith(b'static __aicore__'),line
  assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in f.values())==1
  z.extractall(D/v)
 subprocess.run([sys.executable,'-X','utf8',P/'validation_v722_gemini/check_bisheng_cce.py',D/v/'code'],check=True)
 if publish and not p.exists():p.open('xb').write(b.getvalue())
 if p.exists():assert p.read_bytes()==b.getvalue()
 print(v,len(b.getvalue()),hashlib.sha256(b.getvalue()).hexdigest())
if __name__=='__main__':
 for v in 'AB':package(v,'--publish' in sys.argv)
