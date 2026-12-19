from pathlib import Path
import sys,hashlib,zipfile,difflib,tempfile,subprocess,re
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
Z=P/'LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip'
H='code/op_kernel/layer_norm_v3.h'
K='code/op_kernel/layer_norm_v3.cpp'
T='code/op_host/layer_norm_v3_tiling.cpp'
F='code/op_kernel/layer_norm_v3_tiling_data.h'
names=['2326_S2A_MIXED_AND_WIDE_VEC_CLEAN38.zip','2326_S2B_RAW_CCE_BF16_CLEAN38.zip','2326_S2C_SLIM_ZERO_TPIPE_TINY_CLEAN38.zip']
with zipfile.ZipFile(Z) as z:
    base={n:z.read(n) for n in z.namelist()}
assert len(base)==38
def inc(n):return (D/n).read_text(encoding='utf8')
def L(a,b):return ''.join(base[H].decode().splitlines(True)[a-1:b])
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def between(s,a,b):
    i=s.index(a)
    return s[i:s.index(b,i+len(a))]
def build(v):
    files=base.copy()
    t=base[T].decode()
    t=sub(t,'(p.expanded != 0U) || (p.rowBroadcastParams == 1U)','p.expanded || p.rowBroadcastParams == 1U || (!simpleParams && !denseRowVarying)')
    t=sub(t,'const bool tinyFast = fastSimple','const bool tinyFast = simpleParams')
    t=sub(t,'const bool tinyBf16 = fastSimple','const bool tinyBf16 = simpleParams')
    t=sub(t,'} else if (fastSimple) {','} else if (tinyFast || tinyBf16 || fastSimple) {')
    k=base[K].decode().replace('LoadFastTiling64(p, tiling);','LoadFastTilingHeader(p, tiling);')
    k=sub(k,'p.expanded || p.rowBroadcastParams == 1U','p.expanded || p.rowBroadcastParams == 1U || !p.gammaPeriod || !p.betaPeriod')
    # Fully match the host cold metadata transfer, including dense short periods.
    k=sub(k,'p.expanded || p.rowBroadcastParams == 1U || !p.gammaPeriod || !p.betaPeriod',
          'p.expanded || p.rowBroadcastParams == 1U || (p.rowBroadcastParams == 0U && (!p.width || (p.gammaPeriod != 1ULL && p.gammaPeriod != p.width) || (p.betaPeriod != 1ULL && p.betaPeriod != p.width)))')
    tiny=L(30,622)
    head=L(1,29)
    body=L(623,9999)
    for typ in ('T','uint16_t'):
        decl='    GlobalTensor<'+typ+'> x, gamma, beta, y, mean, rstd;'
        tiny=sub(tiny,decl,decl+'''
    GlobalTensor<float> fg, fb;
    __aicore__ inline void Weight(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
        const DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }''')
    tiny=tiny.replace('        const bool wantM =','''        const bool mixed = p->floatParams != 0U;
        if (mixed) {
            fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaAddr));
            fb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaAddr));
        }
        const bool wantM =''')
    tiny=sub(tiny,L(179,182),'''        if (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
'''+L(179,182)+'        }\n')
    tiny=tiny.replace('g0 = Number<T>::Read(scales.GetValue(0))','g0 = mixed ? fg.GetValue(0) : Number<T>::Read(scales.GetValue(0))').replace('b0 = Number<T>::Read(biases.GetValue(0))','b0 = mixed ? fb.GetValue(0) : Number<T>::Read(biases.GetValue(0))')
    tiny=tiny.replace('if (!gScalar) Cast(g32','if (!mixed && !gScalar) Cast(g32').replace('if (!bScalar) Cast(b32','if (!mixed && !bScalar) Cast(b32')
    a=between(tiny,'        if (!gScalar) {\n            if (gAl)', '        if (xAl)')
    tiny=sub(tiny,a,'''        
        if (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
'''+a+'        }\n')
    tiny=tiny.replace('gScalar ? Number<uint16_t>::Read(gamma.GetValue(0))','gScalar ? (mixed ? fg.GetValue(0) : Number<uint16_t>::Read(gamma.GetValue(0)))').replace('bScalar ? Number<uint16_t>::Read(beta.GetValue(0))','bScalar ? (mixed ? fb.GetValue(0) : Number<uint16_t>::Read(beta.GetValue(0)))')
    tiny=tiny.replace('ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);','ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, width);')
    # Single-row and multi-row workers run the same ordered vector loop.
    body=sub(body,between(body,'                uint64_t rsChk','            }\n        }\n        const uint64_t width'),'''                WideTiledBf16<P>(id, gGm, bGm);
                return;
''')
    body=sub(body,between(body,'            if (plan->bf16) {\n                float totalSum','                // Shifted One-Pass'), '            {\n')
    body=body.replace('(myRows > 8ULL) ? 16U','(myRows > 16ULL) ? 16U')
    body=sub(body,'const uint32_t bf16CapDyn = (width <= 1024U) ? 10240U : batchCapBf16;', 'const uint32_t bf16CapDyn = (width <= 1024U) ? 12288U : batchCapBf16;')
    body=sub(body,'((2048U / rowsPadElems) >= 64U ? (2048U / rowsPadElems) : 64U)','(2048U / rowsPadElems)')
    body=sub(body,'        pipe.InitBuffer(root, 32);','        if (p->bf16) pipe.InitBuffer(sumWorkBuf, 18016U);\n        pipe.InitBuffer(root, 32);')
    body=sub(body,'    template<bool squares>\n    __aicore__ inline float Sum(',inc('cold.inc')+'    template<bool squares>\n    __aicore__ inline float Sum(')
    body=sub(body,'            for (uint64_t i = 0; i < n; ++i) total = Round(total + Term<squares>(offset + i, center));\n            return total;', '            return ColdFold<squares>(offset, n, center);')
    step=inc('step.inc')
    if v=='A':step=step.split('#if')[0]+step.split('#else\n')[1].replace('#endif\n','')
    if v=='C':
        tiny=slim(tiny)
    h=head+step+tiny+body
    pattern=r'Add\((mean32|rstd32), \1, transF32\[c \* (\w+)\], rows\);\s+PipeBarrier<PIPE_V>\(\);\s+Cast\((means16|invs16).template ReinterpretCast<bfloat16_t>\(\), \1, RoundMode::CAST_RINT, \w+\);\s+PipeBarrier<PIPE_V>\(\);\s+Cast\(\1, \3.template ReinterpretCast<bfloat16_t>\(\), RoundMode::CAST_NONE, \w+\);\s+PipeBarrier<PIPE_V>\(\);'
    h,n=re.subn(pattern,r'OrderedStep(\1, transF32[c * \2], \3.template ReinterpretCast<bfloat16_t>(), rows);',h)
    assert n==8,n
    for n,s in [(K,k),(T,t),(H,h)]:files[n]=s.encode()
    return files

def main():
    for v,n in zip('ABC',names):
        f=build(v)
        with tempfile.TemporaryDirectory(dir=D) as td:
            path=Path(td)/n
            with zipfile.ZipFile(path,'x') as z:
                for key in sorted(f):z.writestr(zipfile.ZipInfo(key),f[key],zipfile.ZIP_DEFLATED,compresslevel=9)
            if (D/n).exists():
                assert path.read_bytes()==(D/n).read_bytes()
                path=D/n
            with zipfile.ZipFile(path) as z:
                assert len(z.infolist())==38 and z.testzip() is None
                assert all(key.startswith('code/') and not key.endswith(('/','.orig','.rej')) and b'\r' not in z.read(key) and f[key]==z.read(key) for key in z.namelist())
                assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in f.values())==1
                z.extractall(td)
            subprocess.run([sys.executable,'-X','utf8',D.parents[1]/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',Path(td)/'code'],check=True)
            if '--publish' in sys.argv and path.parent!=D:
                with (D/n).open('xb') as out:out.write(path.read_bytes())
            (D/(v+'.diff')).write_bytes(''.join(''.join(difflib.unified_diff(base[k].decode().splitlines(True),f[k].decode().splitlines(True),'V57A/'+k,v+'/'+k)) for k in (H,K,T)).encode())
            print(n,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
def slim(tiny):
    sdk='#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n'
    tiny=tiny.replace('        const auto id = pipe.FetchEventID(event);',sdk+'        const auto id = EVENT_ID0;\n#else\n        const auto id = pipe.FetchEventID(event);\n#endif')
    old='        if (xAl) DataCopy(input, x[rowElemOff], elems);'
    for typ in ('T','uint16_t'):
        s='''        if (xAl) {
'''+sdk+'''            TinyRead((uint64_t)input.GetPhyAddr(), xAddr + rowElemOff * sizeof(TYPE), elems * sizeof(TYPE));
#else
            DataCopy(input, x[rowElemOff], elems);
#endif
        }'''
        tiny=tiny.replace(old,s.replace('TYPE',typ),1)
        oldY='        if (yAl) DataCopy(y[rowElemOff], output, elems);'
        s='''        if (yAl) {
'''+sdk+'''            TinyWrite(yAddr + rowElemOff * sizeof(TYPE), (uint64_t)output.GetPhyAddr(), elems * sizeof(TYPE));
#else
            DataCopy(y[rowElemOff], output, elems);
#endif
        }'''
        tiny=tiny.replace(oldY,s.replace('TYPE',typ),1)
    old='        const uint32_t rowsPad = (rows + 7U) / 8U * 8U;'
    j=tiny.rindex(old)
    tiny=tiny[:j]+'''        const bool hd = rows <= 16U && width == rowStride;
        const uint32_t rowsPad = hd ? 16U : (rows + 7U) / 8U * 8U;'''+tiny[j+len(old):]
    tiny=sub(tiny,'const uint32_t bData = elems * sizeof(uint16_t);','const uint32_t bData = (hd ? 16U * width : elems) * sizeof(uint16_t);')
    lut=between(tiny,'        for (uint32_t r = 0; r < rowsPad; ++r) {','        Sync<HardEvent::MTE2_V>();')
    tiny=sub(tiny,lut,'''        if (!hd) {
'''+lut+'''        } else if (rows < 16U) {
            auto tail = slab[oIn + elems * 2U].template ReinterpretCast<float>();
            Duplicate(tail, 0.0f, (16U - rows) * width / 2U);
        }
''')
    for buf in ('x32','y32'):
        old='        Gather(transU32, '+buf+'.template ReinterpretCast<uint32_t>(), idxU32, 0U, width * rowsPad);'
        tiny=sub(tiny,old,'''        if (hd) {
            TinyTranspose((uint64_t)idxU32.GetPhyAddr(), (uint64_t)input.GetPhyAddr(), width);
            Cast(transF32, idxU32.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, width * rowsPad);
        } else {
'''+old+'\n        }')
    helper=(D.parent/'opt_v62/build.py').read_text(encoding='utf-8-sig')
    dma=between(helper,'__aicore__ inline void TinyRead','__aicore__ inline bool TinyEligible')
    trans=between(helper,'__aicore__ inline void TinyTranspose','"""')
    return sdk+dma+'#endif\n'+trans+tiny
if __name__=='__main__':main()
