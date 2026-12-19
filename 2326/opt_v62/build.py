from pathlib import Path
import zipfile,subprocess,sys,tempfile,hashlib,difflib,re
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
H='code/op_kernel/layer_norm_v3.h'
K='code/op_kernel/layer_norm_v3.cpp'
def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(z.infolist())==38
        return {n:z.read(n) for n in z.namelist()}
base=read(next(P.glob('*V61A*CLEAN38.zip')))
def L(i,j):
    return ''.join(base[H].decode().splitlines(True)[i-1:j])
common=r"""
// Physical DMA on one registered slab. No queues, no manual LocalTensor ABI.
__aicore__ inline void TinyRead(uint64_t u, GM_ADDR g, uint32_t n) {
    auto dst = (__ubuf__ uint8_t*)u;
    copy_gm_to_ubuf_align_b8(dst, (__gm__ uint8_t*)g, 0, 1, n, 0, 0, 0, 0);
}
__aicore__ inline void TinyWrite(GM_ADDR g, uint64_t u, uint32_t n) {
    auto src = (__ubuf__ uint8_t*)u;
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)g, src, 0, 1, n, 0, 0, 0, 0);
}
__aicore__ inline bool TinyEligible(const LayerNormV3FastTilingData* p, GM_ADDR x, GM_ADDR g,
                                    GM_ADDR b, GM_ADDR y) {
    return x && y && g && b && p->cores == 1U && p->rows >= 1ULL && p->rows <= 16ULL &&
           p->width >= 16ULL && p->width <= 64ULL && !(p->width & 15ULL) &&
           (p->gammaPeriod == 1ULL || p->gammaPeriod == p->width) &&
           (p->betaPeriod == 1ULL || p->betaPeriod == p->width);
}
__aicore__ inline void TinyTranspose(uint64_t dst, uint64_t src, uint32_t width) {
    uint64_t from[16], to[16];
    TransDataTo5HDParams prm;
    prm.dstHighHalf = false;
    prm.srcHighHalf = false;
    prm.repeatTimes = static_cast<uint8_t>(width / 16U);
    prm.srcRepStride = width > 16U ? 1U : 0U;
    prm.dstRepStride = width > 16U ? 16U : 0U;
    for (uint32_t i = 0; i < 16U; ++i) {
        from[i] = src + i * width * 2U;
        to[i] = dst + i * 32U;
    }
    TransDataTo5HD<uint16_t>(to, from, prm);
    PipeBarrier<PIPE_V>();
}
"""
def routine(bf):
    sig=L(383,384) if bf else L(72,73)
    sig=sig.replace('RunTinyBf16','RawTinyBf16').replace('RunTiny(','RawTiny(')
    s=sig+"""        if (GetBlockIdx()) return;
        const uint32_t rows = static_cast<uint32_t>(p->rows);
        const uint32_t width = static_cast<uint32_t>(p->width);
        const uint32_t rowStride = width, elems = rows * width;
        constexpr uint32_t rowsPad = 16U;
        const bool gScalar = p->gammaPeriod == 1ULL, bScalar = p->betaPeriod == 1ULL;
        const bool wantM = meanAddr != nullptr, wantR = rstdAddr != nullptr;
"""
    if bf:
        s+=L(425,431).replace('elems * sizeof(uint16_t)','rowsPad * width * sizeof(uint16_t)')+L(434,448).replace('if (!gScalar) ','').replace('if (!bScalar) ','')
        s+='''        const uint32_t oTrans = off; off += rowsPad * width * 4U;
        const uint32_t oPacked = off; off += rowsPad * width * 2U;
'''+L(452,466)+'''        auto packed = slab[oPacked].template ReinterpretCast<bfloat16_t>();
        auto scales = slab[oG].template ReinterpretCast<uint16_t>();
        auto biases = slab[oB].template ReinterpretCast<uint16_t>();
        auto g32 = slab[oG32].template ReinterpretCast<float>();
        auto b32 = slab[oB32].template ReinterpretCast<float>();
        constexpr uint32_t bytes = 2U;
'''
    else:
        s+='''        constexpr uint32_t bytes = sizeof(T);
        const bool pow2W = (width & (width - 1U)) == 0U;
        const uint32_t swElems = rowsPad;
'''+L(121,177)
    s+='''        const uint64_t base = (uint64_t)slab.GetPhyAddr();
        TinyRead(base + oIn, xAddr, elems * bytes);
        TinyRead(base + oG, gammaAddr, gScalar ? bytes : width * bytes);
        TinyRead(base + oB, betaAddr, bScalar ? bytes : width * bytes);
'''
    if bf:
        s+='''        Duplicate(ones, 1.0f, rows);
        // Complete the physical 16-row tile without loading past x.
        if (rows < rowsPad) {
            auto tail = slab[oIn + elems * 2U].template ReinterpretCast<float>();
            Duplicate(tail, 0.0f, (rowsPad - rows) * width / 2U);
        }
'''
    else:s+=L(186,189)
    s+=L(190,196).replace('Number<T>','Number<uint16_t>' if bf else 'Number<T>')
    if bf:
        s+=L(506,509)+'''        TinyTranspose(base + oPacked, base + oIn, width);
        Cast(transF32, packed, RoundMode::CAST_NONE, width * rowsPad);
        PipeBarrier<PIPE_V>();
'''+L(513,558)+'''        // Squared residual is already rounded to BF16 in the aliased input buffer.
        TinyTranspose(base + oPacked, base + oIn, width);
        Cast(transF32, packed, RoundMode::CAST_NONE, width * rowsPad);
        PipeBarrier<PIPE_V>();
'''+L(564,616)
        s=s.replace('Add(mean32, transF32, transF32[rowsPad], rows);','Add(mean32, transF32, transF32[rowsPad], rowsPad);').replace('Add(rstd32, transF32, transF32[rowsPad], rows);','Add(rstd32, transF32, transF32[rowsPad], rowsPad);')
    else:
        s+=L(198,209)+L(211,211)+L(239,250)+L(252,252)+L(257,259)+L(261,261)+L(289,291).replace('else if (width <= 64U)','else')+L(292,292)+'        }\n'+L(297,308)+L(310,310)+L(315,318).replace('else if (width <= 64U)','else')+L(319,319)+'        }\n'+L(324,328)
    s+='''        TinyWrite(yAddr, base + OUTADDR, elems * bytes);
        if (wantM) TinyWrite(meanAddr, base + MEANADDR, rows * bytes);
        if (wantR) TinyWrite(rstdAddr, base + RSTDADDR, rows * bytes);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
'''.replace('OUTADDR','oIn' if bf else 'oOut').replace('MEANADDR','oM16' if bf else '(sizeof(T) == 4 ? oMean : oM16)').replace('RSTDADDR','oR16' if bf else '(sizeof(T) == 4 ? oRstd : oR16)')
    if not bf:
        s=s.replace('            WholeReduceSum(', '        WholeReduceSum(').replace('            Sub(x32,', '        Sub(x32,').replace('            Mul(y32, x32, brc,', '        Mul(y32, x32, brc,')
        s=s.replace('constexpr uint32_t rowsPad = 16U;', 'const uint32_t rowsPad = (rows + 7U) / 8U * 8U;')
        s=s.replace('        Duplicate(ones, p->sqrtWidth, rows);','''        Duplicate(ones, p->sqrtWidth, rows);
        if (rows < rowsPad) {
            Duplicate(mean32, 0.0f, rowsPad);
            Duplicate(rstd32, 0.0f, rowsPad);
            PipeBarrier<PIPE_V>();
        }''')
    else:
        s=s.replace('Duplicate(ones, 1.0f, rows);','Duplicate(ones, 1.0f, rowsPad);')
        s=s.replace('Muls(sumWork, rstd32, g0, rows);','Muls(sumWork, rstd32, g0, rowsPad);')
    return s
def generate(v):
    a=base.copy()
    h=L(1,29)+common+L(30,71)+(routine(False) if v=='B' else '')+L(72,382)+routine(True)+L(383,99999)
    k=a[K].decode()
    for typ,name in [('Bf16','RunTinyBf16')]+([('<float>','RunTiny'),('<half>','RunTiny')] if v=='B' else []):
        key='NsLayerNormV3::LayerNormV3Tiny'+typ+' op;'
        assert k.count(key)==1
        k=k.replace(key,key+'''
        if (NsLayerNormV3::TinyEligible(&p, x, gamma, beta, y)) {
            op.'''+name.replace('Run','Raw')+'''(x, gamma, beta, y, mean, rstd, &p);
            return;
        }''')
    # Keep raw intrinsics out of the SDK CPU-debug build.
    for section in [common,routine(True)]+([routine(False)] if v=='B' else []):
        assert h.count(section)==1
        h=h.replace(section,"#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n"+section+"#endif\n")
    k=k.replace('        if (NsLayerNormV3::TinyEligible', '#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1\n        if (NsLayerNormV3::TinyEligible').replace('            return;\n        }\n        op.RunTiny','            return;\n        }\n#endif\n        op.RunTiny')
    assert k.count('#if')==k.count('#endif')
    a[H]=h.encode();a[K]=k.encode()
    for n in ('code/samples/case.json','code/samples/reference.py'):
        if not a[n].endswith(b'\n'):a[n]+=b'\n'
    return a
if __name__=='__main__':
    for v in 'AB':
        a=generate(v)
        (D/f'V62{v}.diff').write_bytes(''.join(''.join(difflib.unified_diff(base[n].decode().splitlines(True),a[n].decode().splitlines(True),'a/'+n,'b/'+n)) for n in (H,K)).encode())
        print(v,len(a[H]))
