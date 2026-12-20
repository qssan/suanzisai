from pathlib import Path
import difflib, hashlib, subprocess, sys, tempfile, zipfile
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
K='code/op_kernel/confusion_transpose_d.cpp'
T='code/op_host/confusion_transpose_d_tiling.cpp'
H='code/op_kernel/confusion_transpose_d_tiling_data.h'
def source(v):
    name=next(P.glob(f'*2323_V{v}_*'+('CLEAN38' if v in (765,766) else '')+'.zip'))
    with zipfile.ZipFile(name) as z:
        return {n:z.read(n) for n in z.namelist() if not n.endswith('/')}
def lines(s,a,b):
    return ''.join(s.splitlines(True)[a-1:b])
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def make(v):
    a=source(736)
    t=a[T].decode()
    t=t.replace('184U * 1024U','180U * 1024U').replace('188U * 1024U','180U * 1024U - 256U')
    t=change(t,'(ub - reserve) / slots','std::min<uint64_t>(ub - reserve, 180U * 1024U - 256U) / slots')
    t=change(t,'pitch > ub - reserve','pitch > std::min<uint64_t>(ub - reserve, 180U * 1024U - 256U)')
    t=t.replace('ub <= 8192','ub <= 8448').replace('ub > 8192','ub > 8448')
    t=change(t,'p.totalBytes > 131072','p.totalBytes > 65535')
    t=t.replace('static_cast<float>(divisor)','static_cast<float>(static_cast<int32_t>(divisor))')
    a[T]=t.encode()
    if v==767:
        k=a[K].decode()
        old=source(765)[K].decode()
        k=change(k,'template<class Plan>\n__aicore__ inline void GridTranspose',lines(old,152,172)+'\ntemplate<class Plan>\n__aicore__ inline void GridTranspose')
        guard="""    // Only full 16-bit matrix tiles. Other plans keep the original Gather and LUT.
    const bool useHalf5HD = kPayloadBytes == 2U && run == 2U && p.axisCount == 2U &&
        g.span >= 16U && g.span <= 512U && !(g.span % 16U) && g.inner == g.span &&
        g.width >= 16U && g.width <= 128U && !(g.width % 16U) && !(g.rows % g.width) &&
        g.depth >= 1U && g.depth <= 2U && 2ULL * g.depth * size <= 172ULL * 1024ULL &&
        p.srcStride[0] == 2U && p.srcStride[1] == 2ULL * g.rows && p.srcStride[1] <= 65535U &&
        g.step >= block && g.step <= 65535U && !(reinterpret_cast<uint64_t>(y) & 511ULL) &&
        !(reinterpret_cast<uint64_t>(x) & 31ULL);
"""
        k=change(k,'    const uint32_t id = GetBlockIdx();\n    if (id >= g.jobs)',guard+'    const uint32_t id = GetBlockIdx();\n    if (id >= g.jobs)')
        k=change(k,'if (!IsByteRun(run)) {\n        pipe.InitBuffer(lut','if (!IsByteRun(run) && !useHalf5HD) {\n        pipe.InitBuffer(lut')
        k=change(k,'                ByteGrid(b, a, g.span, pitch, active);','                ByteGrid(b, a, g.span, pitch, active);\n            } else if (useHalf5HD) {\n                HalfGrid(b, a, g.span, pitch, active);')
        # Seed path only. Remove the quotient path, tail handling and its scratch allocations.
        raw=lines(old,1037,1062)+lines(old,1063,1097)+ '    }\n'+lines(old,1150,1158)
        raw=raw.replace('    const uint32_t c4 = Align32(total * 4U);\n','')
        k=change(k,'#endif\n\n__aicore__ inline void BatchGather',raw+'#endif\n\n__aicore__ inline void BatchGather')
        k=change(k,'            ByteGather(x, y, data);',"""#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)
            // Full 128-lane repeats, contiguous 8-byte seed, complete 2-D permutation.
            if (kPayloadBytes == 1U && data.kind == 2U && data.rank == 2U && data.runBytes == 1U &&
                data.seedWords == 8U && data.seedGroup == 8U && data.seedAxis == 1U &&
                data.totalBytes >= 128U && data.totalBytes <= 16384U && data.totalBytes % 128U == 0U &&
                data.extent[0] >= 2U && data.extent[1] >= 8U && data.extent[1] % 8U == 0U &&
                uint64_t(data.extent[0]) * data.extent[1] == data.totalBytes &&
                data.srcStride[0] == 1U && data.srcStride[1] == data.extent[0] &&
                ((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL) {
                RawByteGather(x, y, data);
                return;
            }
#endif
            ByteGather(x, y, data);""")
        a[K]=k.encode()
    return a
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].decode().splitlines(True),b[n].decode().splitlines(True), 'a/'+n,'b/'+n)) for n in sorted(a) if a[n]!=b[n])
def main():
    for v in (765,766):
        a,b=source(736),source(v)
        assert a.keys()==b.keys() and [n for n in a if a[n]!=b[n]]==[K]
        (D/f'736-{v}.diff').write_bytes(diff(a,b).encode())
    assert lines(source(765)[K].decode(),1,1158)==lines(source(766)[K].decode(),1,1158)
    for v,label in [(767,'RE_GUARDED_COMBO'),(768,'SAFE_BASE')]:
        a=make(v)
        (D/f'736-{v}.diff').write_bytes(diff(source(736),a).encode())
        out=P/f'ConfusionTransposeD_2323_V{v}_{label}_CODEX_CLEAN38.zip'
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/out.name
            with zipfile.ZipFile(f,'x') as z:
                for n in sorted(a):
                    z.writestr(zipfile.ZipInfo(n),a[n],zipfile.ZIP_DEFLATED,compresslevel=9)
            if out.exists():
                assert out.read_bytes()==f.read_bytes(),'existing ZIP differs'
            else:
                assert '--build' in sys.argv
            with zipfile.ZipFile(out if out.exists() else f) as z:
                assert z.testzip() is None and len(z.infolist())==len(a)==38
                for n in z.namelist():
                    assert n.startswith('code/') and not n.endswith(('.orig','.rej','/')) and '..' not in n
                    assert b'\r' not in z.read(n) and z.read(n)==a[n] and (not a[n] or a[n].endswith(b'\n')),n
                z.extractall(tmp)
            assert a[K].count(b'REGISTER_TILING_DEFAULT(')==1
            subprocess.run([sys.executable,P/'validation_v722_gemini/check_bisheng_cce.py',Path(tmp)/'code'],check=True)
            subprocess.run([sys.executable,D/'bounds.py',Path(tmp)/'code',str(v)],check=True)
            if not out.exists():
                with out.open('xb') as dest: dest.write(f.read_bytes())
            assert out.read_bytes()==f.read_bytes()
            print(out.name,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest(),'38 code/ CR=0 orig/rej=0')
if __name__=='__main__': main()
