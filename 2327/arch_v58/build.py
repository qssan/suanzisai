from old import *
import re,sys,subprocess
def inp(n):return (D/n).read_text(encoding='utf-8-sig')
def chunk(s,l,r):return ''.join(s.splitlines(True)[l-1:r])
def one(s,x,y):
 assert s.count(x)==1,(x,s.count(x))
 return s.replace(x,y)
def build(v):
 ultra=v=='B'
 b={n:d.replace(b'\r',b'').rstrip(b'\n')+b'\n' for n,d in a.items()}
 h=a[H].decode()
 t=a[T].decode()
 k=a[K].decode()
 # apply verified deltas only
 s=src('51')[H].decode();s56=src('56')[H].decode()
 for i,j,u,z in [(552,552,552,552),(1533,1533,1533,1533),(3153,3153,3153,3156),(3165,3167,3168,3170)]:
  h=one(h,chunk(a[H].decode(),i,j),chunk(s,u,z))
 for i,j,z in [(2559,2559,2561),(2666,2668,2670)]:h=one(h,chunk(a[H].decode(),i,i),chunk(s56,j,z))
 assert h[:h.index('// Ultra-lean')]==s56[:s56.index('// Ultra-lean')]
 tiny=read(next(P.glob('*v57_02_*CLEAN38.zip')))[H].decode()
 h=h[:h.index('// Ultra-lean')]+tiny[tiny.index('// Ultra-lean'):]
 raw=inp('raw.inc').replace('@MAXC@','128' if ultra else '32').replace('@MAXN@','512' if ultra else '256')
 for q in re.findall(r'(?:set_flag|wait_flag)\([^;]+\);',raw):assert q.replace(' ','') in k736.replace(' ','')
 h=one(h,'template<class T, uint32_t kPath = 0U>',raw+'\ntemplate<class T, uint32_t kPath = 0U>')
 k=one(k,'    AscendC::TPipe pipe;\n','')
 for ty in ['float','half','uint16_t']:
  x='        NsMultilabelMarginLoss::SmallTinyLoss<'+ty+'> op;'
  k=one(k,x,'''#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        if (NsMultilabelMarginLoss::RawSmallTiny<'''+ty+'''>(x, target, y, is_target, p)) return;
#endif
        AscendC::TPipe pipe;
'''+x)
 k=k.replace('        NsMultilabelMarginLoss::MultilabelMarginLoss<','        AscendC::TPipe pipe;\n        NsMultilabelMarginLoss::MultilabelMarginLoss<')
 h=one(h,'TPipe* pipeIn = nullptr) {\n        TPipe fallbackPipe;\n        pipe = pipeIn ? pipeIn : &fallbackPipe;', 'TPipe* pipeIn) {\n        pipe = pipeIn;')
 # grouped row ownership, 32-byte compact reduction records
 t=one(t,'(un * uc > 2048ULL ||','((un >= 8ULL && uc >= 32ULL && un * uc >= 512ULL) || un * uc > 2048ULL ||')
 t=one(t,'if (un < cores && uc >= 512ULL && effRowUnit == 1ULL)', 'if (un < cores && (uc > 4096ULL || (un == 1ULL && uc >= 512ULL)) && effRowUnit == 1ULL)')
 t=one(t,'        if (workers > 1ULL) {','''        if (mode != 0 && un >= 8ULL && uc >= 32ULL && uc <= 512ULL && !(uc % 4ULL)) {
            effRowUnit = rawCountRowUnit;
            const uint64_t workCores = std::max<uint64_t>(2ULL, (un * uc) / @G@ULL);
            workers = std::min<uint64_t>({static_cast<uint64_t>(cores),rawGroups,workCores});
        }
        if (workers > 1ULL) {'''.replace('@G@','64' if ultra else '64'))
 t=one(t,'            if (hostDirectY) {','''            if (mode != 0 && !intraRow && uc >= 32ULL && uc <= 4096ULL &&
                (!(uc % 8ULL) || (un >= 8ULL && uc <= 512ULL && !(uc % 4ULL)))) {
                wsSize = workers * 32ULL;
            } else if (hostDirectY) {''')
 h=one(h,'    bool stageCounts;', '    uint32_t slotWords = 128U;\n    bool stageCounts;')
 h=h.replace('    static constexpr uint32_t kFastSlotWords = 128U;','').replace('kFastSlotWords','slotWords').replace('constexpr uint32_t gapBytes = (slotWords','const uint32_t gapBytes = (slotWords')
 h=one(h,'        const bool ypUnaligned =','''        const bool compact = workers > 1U && workers <= p->rows && p->reduction &&
            p->classes >= 32ULL && p->classes <= 4096ULL && (!(p->classes % 8ULL) ||
            (p->rows >= 8ULL && p->classes <= 512ULL && !(p->classes % 4ULL)));
        if (compact) {
            slotWords = 8U;
            if (cpUnaligned || wp == nullptr) {
                if (id != 0U) return;
                workers = 1U;
            }
        }
        const bool ypUnaligned =''')
 h=one(h,'const bool rawLimitsParallel = (rawCountRowUnit','const bool rawLimitsParallel = !compact && (rawCountRowUnit')
 h=one(h,'                yWsBytes = uint64_t(workers) * 512ULL;', '                yWsBytes = uint64_t(workers) * slotWords * 4ULL;')
 h=one(h,'                if (needSlottedStage) {','                if (compact) countsStageBytes = 0ULL;\n                if (needSlottedStage) {')
 h=one(h,'        FloatWord fw; fw.f = sumVal;', '''        auto words64 = buf.template ReinterpretCast<uint64_t>();
        words64.SetValue(1, 0ULL);
        words64.SetValue(2, 0ULL);
        words64.SetValue(3, 0ULL);
        FloatWord fw; fw.f = sumVal;''')
 h=one(h,'    __aicore__ inline void Histogram(',inp('range.inc')+'\n    __aicore__ inline void Histogram(')
 h=h.replace('VecMax1D(shifted, swork, size)','NonTargetMax(shifted, cnt, mask, work, swork, size)')
 # dual path at negMinX uses mask later, keep its original extremum!
 h=h.replace('negMinX = NonTargetMax(shifted, cnt, mask, work, swork, size)','negMinX = VecMax1D(shifted, swork, size)')
 # cache a complete first label chunk across tiles and histogram replay
 h=one(h,'        uint32_t totalMyTargets = 0;', '        bool labelsResident = false;\n        uint32_t totalMyTargets = 0;')
 h=one(h,'                        Read(lbuf, labels[row * p->labels + pos], n);\n                        bool hitNeg', '''                        if (!labelsResident) Read(lbuf, labels[row * p->labels + pos], n);
                        bool hitNeg''')
 h=one(h,'                    if (targetBatchBase == 0U && doEmitTile) {','''                    labelsResident = (!boundaryStage || !doEmitTile) && (end < kLabelChunk || p->labels <= kLabelChunk);
                    if (targetBatchBase == 0U && doEmitTile) {''')
 h=one(h,'uint32_t size, uint32_t& end) {\n        auto cnt','uint32_t size, uint32_t& end, bool resident = false) {\n        auto cnt')
 h=one(h,'            Read(buf, labels[row * p->labels + pos], n);\n            for (uint32_t i = 0; i < n; ++i) {\n                const int32_t k = buf.GetValue(i);','            if (!resident) Read(buf, labels[row * p->labels + pos], n);\n            for (uint32_t i = 0; i < n; ++i) {\n                const int32_t k = buf.GetValue(i);')
 h=one(h,'                    Histogram(row, start, size, tmpEnd);','                    Histogram(row, start, size, tmpEnd, labelsResident);')
 # Two-tile dispatch now shares the existing MultiTile implementation.
 h=one(h,chunk(a[H].decode(),3508,3863),'')
 h=one(h,chunk(a[H].decode(),3869,3871),'')
 h=h.replace('p->classes <= 8192ULL && p->labels >= 1024ULL','p->classes <= 4096ULL && p->labels >= 1024ULL')
 t=t.replace('uc <= 8192ULL && uk >= 1024ULL','uc <= 4096ULL && uk >= 1024ULL')
 from engine import optimize
 h,t=optimize(h,t,ultra)
 for i,j in [(28,37),(1325,1332),(2028,2055)]:h=one(h,chunk(a[H].decode(),i,j),'')
 # keep a short dispatch header, isolate cold code in the existing translation unit
 h='\n'.join(l.rstrip() for l in h.splitlines() if l.strip() and not l.strip().startswith('//'))+'\n'
 b[H]=h.encode();b[T]=t.encode();b[K]=k.encode()
 return b
def path(v):return P/('MultilabelMarginLoss_2327_v58_'+('01_ARCH_REBUILD' if v=='A' else '02_ULTRA_BOLD')+'_CODEX_CLEAN38.zip')
def pack(v):
 b=build(v)
 stream=io.BytesIO()
 with zipfile.ZipFile(stream,'w') as z:
  for n,x in sorted(b.items()):z.writestr(zipfile.ZipInfo(n,(2026,12,19,0,0,0)),x,compress_type=8,compresslevel=9)
 data=stream.getvalue()
 if '--publish' in sys.argv and not path(v).exists():
  with path(v).open('xb') as f:f.write(data)
 if path(v).exists():assert path(v).read_bytes()==data
 with zipfile.ZipFile(path(v) if path(v).exists() else io.BytesIO(data)) as z:
  assert len(set(z.namelist()))==len(z.namelist())==38 and not z.testzip()
  assert all(n.startswith('code/') and not n.endswith(('.rej','.orig','/')) and b'\r' not in z.read(n) and z.read(n)==b[n] for n in z.namelist())
  assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in b.values())==1
  z.extractall(D/v)
 (D/('47-'+v+'.diff')).write_bytes(diff(a,b).encode())
 subprocess.run([sys.executable,R/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',D/v/'code'],check=True)
 print(v,len(data),hashlib.sha256(data).hexdigest(),len(b[H].splitlines()),len(b[H]))
if __name__=='__main__':
 for v in 'AB':pack(v)


